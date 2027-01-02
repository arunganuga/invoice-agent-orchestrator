from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any
import uuid

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import MemorySaver

from evals.schemas import ClauseCatalog, EvalCase
from src.core.errors import ExtractionFailedError, UpstreamUnavailableError
from src.domain.enums import WorkflowStatus
from src.domain.ports import ContractAuditor, ContractSearch, InvoiceExtractor
from src.domain.schemas import PurchaseOrder
from src.tools import InProcessToolTransport, ToolGateway, build_default_tool_registry
from src.workflow.graph import GraphDeps, build_graph
from src.workflow.multi_agent_graph import build_multi_agent_graph
from src.workflow.state import new_invoice_state

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


class StubContractSearch:
    """Deterministic in-memory ContractSearch backed by ClauseCatalog for --pinecone stub."""

    def __init__(self, catalog: ClauseCatalog) -> None:
        self._catalog = catalog

    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]:
        candidates = self._catalog.for_vendor(vendor_id)
        if not candidates:
            return []
        query_tokens = _tokenize(query)

        def _score(clause_text: str, tags: list[str]) -> tuple[int, int]:
            text_tokens = _tokenize(clause_text) | _tokenize(" ".join(tags))
            overlap = len(query_tokens & text_tokens)
            return (overlap, -len(clause_text))

        ranked = sorted(
            candidates,
            key=lambda c: _score(c.text, c.tags),
            reverse=True,
        )
        return [c.text for c in ranked[:top_k]]


@dataclass(frozen=True)
class RetrievalCall:
    vendor_id: str
    query: str
    top_k: int
    clauses: list[str]
    clause_ids: list[str]


class RecordingContractSearch:
    """Wraps any ContractSearch to capture retrieved clauses & canonical clause IDs."""

    def __init__(self, inner: ContractSearch, catalog: ClauseCatalog) -> None:
        self._inner = inner
        self._text_to_id = catalog.text_to_id()
        self.calls: list[RetrievalCall] = []

    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]:
        clauses = self._inner.search(vendor_id, query, top_k)
        clause_ids = [
            cid
            for text in clauses
            if (cid := self._text_to_id.get(text.strip())) is not None
        ]
        self.calls.append(
            RetrievalCall(
                vendor_id=vendor_id,
                query=query,
                top_k=top_k,
                clauses=list(clauses),
                clause_ids=clause_ids,
            )
        )
        return clauses

    def unique_clauses(self) -> list[str]:
        seen: list[str] = []
        for call in self.calls:
            for text in call.clauses:
                if text not in seen:
                    seen.append(text)
        return seen

    def unique_clause_ids(self) -> list[str]:
        seen: list[str] = []
        for call in self.calls:
            for cid in call.clause_ids:
                if cid not in seen:
                    seen.append(cid)
        return seen


class InMemoryPORepo:
    """Per-case PO fixture repository for isolated offline eval runs."""

    def __init__(self, po_fixture: PurchaseOrder | None) -> None:
        self._po = po_fixture

    def get(self, po_number: str | None) -> PurchaseOrder | None:
        if not po_number or self._po is None:
            return None
        if self._po.po_number.strip().upper() == po_number.strip().upper():
            return self._po
        return None


class InMemoryPaymentLock:
    """Always-succeeding isolated payment lock so evals never touch Redis."""

    def __init__(self) -> None:
        self.acquired_keys: list[str] = []

    def acquire(self, idempotency_key: str) -> bool:
        if idempotency_key in self.acquired_keys:
            return False
        self.acquired_keys.append(idempotency_key)
        return True


class TokenUsageCallbackHandler(BaseCallbackHandler):
    """Lightweight LangChain callback that sums LLM input/output tokens across a trial."""

    def __init__(self) -> None:
        self.input_tokens: int = 0
        self.output_tokens: int = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for generation_list in getattr(response, "generations", None) or []:
            for gen in generation_list:
                message = getattr(gen, "message", None)
                usage = getattr(message, "usage_metadata", None) if message is not None else None
                if isinstance(usage, dict):
                    self.input_tokens += int(usage.get("input_tokens") or 0)
                    self.output_tokens += int(usage.get("output_tokens") or 0)


@dataclass
class EvalRunTrace:
    case_id: str
    trial_index: int
    executed_nodes: list[str] = field(default_factory=list)
    final_status: str = WorkflowStatus.FAILED.value
    retry_count: int = 0
    extracted_data: dict[str, Any] | None = None
    po_record: dict[str, Any] | None = None
    audit_result: dict[str, Any] | None = None
    validation_errors: list[str] = field(default_factory=list)
    retrieved_clauses: list[str] = field(default_factory=list)
    retrieved_clause_ids: list[str] = field(default_factory=list)
    parse_error: str | None = None
    latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


def run_case_with_recording(
    case: EvalCase,
    *,
    extractor: InvoiceExtractor,
    auditor: ContractAuditor,
    base_contract_search: ContractSearch,
    catalog: ClauseCatalog,
    trial_index: int = 0,
    contract_search_top_k: int = 2,
    max_extraction_retries: int = 2,
    auto_approve_max_risk_score: int = 20,
    auto_approve_max_total: float = 10000.0,
    orchestration_mode: str = "dag",
    callbacks: list[Any] | None = None,
) -> EvalRunTrace:
    """Executes one isolated trial of the LangGraph workflow and captures full telemetry."""
    recorder = RecordingContractSearch(base_contract_search, catalog)
    po_repo = InMemoryPORepo(case.po_fixture)
    payment_lock = InMemoryPaymentLock()
    deps = GraphDeps(
        extractor=extractor,
        auditor=auditor,
        po_repo=po_repo,
        contract_search=recorder,
        payment_lock=payment_lock,
        contract_search_top_k=contract_search_top_k,
        max_extraction_retries=max_extraction_retries,
        auto_approve_max_risk_score=auto_approve_max_risk_score,
        auto_approve_max_total=auto_approve_max_total,
    )
    checkpointer = MemorySaver()
    if orchestration_mode == "multi_agent":
        transport = InProcessToolTransport(
            {
                "lookup_purchase_order": lambda po_number: (
                    po.model_dump() if (po := po_repo.get(po_number)) else None
                ),
                "search_vendor_contracts": lambda vendor_id, query, top_k=2: (
                    recorder.search(vendor_id, query, top_k)
                ),
                "get_vendor_payment_history": lambda vendor_id, limit=10: [],
                "check_duplicate_invoice": lambda vendor_id, total, po_number=None, content_sha256=None: {
                    "is_duplicate": False,
                    "matching_thread_ids": [],
                    "reason": None,
                },
            }
        )
        gateway = ToolGateway(registry=build_default_tool_registry(), transport=transport)
        graph = build_multi_agent_graph(deps, tool_gateway=gateway, checkpointer=checkpointer)
    else:
        graph = build_graph(deps, checkpointer=checkpointer)

    thread_id = f"eval-{case.id}-t{trial_index}-{uuid.uuid4().hex[:8]}"
    token_tracker = TokenUsageCallbackHandler()
    all_callbacks = [token_tracker, *(callbacks or [])]
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "callbacks": all_callbacks,
    }

    initial_state = new_invoice_state(
        thread_id=thread_id,
        raw_invoice_text=case.raw_invoice_text,
    )

    executed_nodes: list[str] = []
    parse_error: str | None = None
    started = time.perf_counter()
    try:
        for event in graph.stream(initial_state, config=config):
            for node_name in event.keys():
                if not node_name.startswith("__"):
                    executed_nodes.append(node_name)
    except (ExtractionFailedError, UpstreamUnavailableError, ValueError, TypeError, KeyError) as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # pragma: no cover - defensive fallback
        parse_error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started

    snapshot = graph.get_state(config)
    values = snapshot.values or {}

    has_interrupt = bool(
        snapshot.tasks and any(getattr(task, "interrupts", None) for task in snapshot.tasks)
    )
    if parse_error is not None:
        final_status = WorkflowStatus.FAILED.value
    elif has_interrupt:
        final_status = WorkflowStatus.AWAITING_REVIEW.value
    else:
        final_status = str(values.get("status") or WorkflowStatus.FAILED.value)

    return EvalRunTrace(
        case_id=case.id,
        trial_index=trial_index,
        executed_nodes=executed_nodes,
        final_status=final_status,
        retry_count=int(values.get("retry_count", 0)),
        extracted_data=values.get("extracted_data"),
        po_record=values.get("po_record"),
        audit_result=values.get("audit_result"),
        validation_errors=list(values.get("validation_errors") or []),
        retrieved_clauses=recorder.unique_clauses(),
        retrieved_clause_ids=recorder.unique_clause_ids(),
        parse_error=parse_error,
        latency_seconds=round(elapsed, 4),
        input_tokens=token_tracker.input_tokens,
        output_tokens=token_tracker.output_tokens,
    )
