from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

from langgraph.graph import END, START, StateGraph

from src.domain.enums import WorkflowStatus
from src.domain.ports import (
    ContractAuditor,
    ContractSearch,
    InvoiceExtractor,
    PaymentLock,
    PurchaseOrderRepository,
)
from src.domain.rules import DEFAULT_RULES, Rule, ValidationContext
from src.workflow.nodes import (
    audit_node,
    escalate_node,
    extract_node,
    pay_node,
    risk_node,
    validate_node,
)
from src.workflow.state import InvoiceState


@dataclass(frozen=True)
class GraphDeps:
    extractor: InvoiceExtractor
    auditor: ContractAuditor
    po_repo: PurchaseOrderRepository
    contract_search: ContractSearch
    payment_lock: PaymentLock
    contract_search_top_k: int = 2
    max_extraction_retries: int = 2
    auto_approve_max_risk_score: int = 20
    auto_approve_max_total: float = 10000.0
    validation_rules: Sequence[Rule] = DEFAULT_RULES


def route_after_extract(state: InvoiceState, max_retries: int = 2) -> str | list[str]:
    po = (state.get("extracted_data") or {}).get("po_number")
    if po:
        return ["audit", "risk"]
    if state.get("retry_count", 0) < max_retries:
        return ["extract"]
    return "validate"


def route_after_validation(state: InvoiceState) -> str:
    """Deterministic router: decides which downstream node runs next."""
    if state["status"] == WorkflowStatus.APPROVED:
        return "pay"
    return "escalate"


def route_after_human_review(state: InvoiceState) -> str:
    if state["status"] == WorkflowStatus.HUMAN_APPROVED:
        return "pay"
    return "end"


def build_graph(deps: GraphDeps, checkpointer=None):
    builder = StateGraph(InvoiceState)
    builder.add_node("extract", partial(extract_node, extractor=deps.extractor))
    builder.add_node(
        "audit",
        partial(
            audit_node,
            po_repo=deps.po_repo,
            contract_search=deps.contract_search,
            auditor=deps.auditor,
            top_k=deps.contract_search_top_k,
        ),
    )
    builder.add_node("risk", risk_node)
    validation_ctx = ValidationContext(
        auto_approve_max_risk_score=deps.auto_approve_max_risk_score,
        auto_approve_max_total=deps.auto_approve_max_total,
    )
    builder.add_node(
        "validate",
        partial(
            validate_node,
            rules=deps.validation_rules,
            ctx=validation_ctx,
        ),
    )
    builder.add_node("pay", partial(pay_node, payment_lock=deps.payment_lock))
    builder.add_node("escalate", escalate_node)

    builder.add_edge(START, "extract")
    builder.add_conditional_edges(
        "extract",
        partial(route_after_extract, max_retries=deps.max_extraction_retries),
        {"extract": "extract", "audit": "audit", "risk": "risk", "validate": "validate"},
    )

    builder.add_edge("audit", "validate")
    builder.add_edge("risk", "validate")

    builder.add_conditional_edges(
        "validate",
        route_after_validation,
        {"pay": "pay", "escalate": "escalate"},
    )

    builder.add_conditional_edges(
        "escalate",
        route_after_human_review,
        {"pay": "pay", "end": END},
    )

    builder.add_edge("pay", END)

    return builder.compile(checkpointer=checkpointer)
