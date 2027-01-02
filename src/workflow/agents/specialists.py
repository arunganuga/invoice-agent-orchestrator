from __future__ import annotations

from hashlib import sha256
import logging
import time
from typing import Any, Literal

from langgraph.types import Command

from src.domain.enums import WorkflowStatus
from src.domain.ports import ContractAuditor
from src.tools.gateway import ToolGateway
from src.workflow.handoffs import ExecutionBudget, HandoffRecord, ToolTraceEntry
from src.workflow.state import InvoiceState

logger = logging.getLogger(__name__)

SupervisorTarget = Literal[
    "extract",
    "contract_investigator",
    "fraud_risk_agent",
    "validate",
    "escalate",
]


def _append_handoff(
    state: InvoiceState,
    *,
    from_agent: str,
    to_agent: str,
    reason: str,
    findings: list[str] | None = None,
) -> list[dict[str, Any]]:
    history = list(state.get("handoff_history") or [])
    history.append(
        HandoffRecord(
            from_agent=from_agent,
            to_agent=to_agent,
            reason=reason,
            findings=findings or [],
        ).model_dump()
    )
    return history


def _call_gateway_traced(
    gateway: ToolGateway,
    *,
    tool_name: str,
    arguments: dict[str, Any],
    agent_role: str,
    trace_entries: list[dict[str, Any]],
) -> Any:
    spec = gateway.registry.get(tool_name)
    version = spec.version if spec else "unknown"
    started = time.perf_counter()
    try:
        result = gateway.invoke(tool_name, arguments, agent_role=agent_role)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        summary = (
            f"returned {len(result)} item(s)"
            if isinstance(result, list)
            else ("found" if result else "none")
        )
        trace_entries.append(
            ToolTraceEntry(
                agent_role=agent_role,
                tool_name=tool_name,
                tool_version=version,
                arguments=dict(arguments),
                ok=True,
                summary=summary,
                latency_ms=elapsed_ms,
            ).model_dump()
        )
        return result
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        trace_entries.append(
            ToolTraceEntry(
                agent_role=agent_role,
                tool_name=tool_name,
                tool_version=version,
                arguments=dict(arguments),
                ok=False,
                summary=f"{type(exc).__name__}: {exc}",
                latency_ms=elapsed_ms,
            ).model_dump()
        )
        raise


def supervisor_agent_node(
    state: InvoiceState,
    *,
    budget: ExecutionBudget,
    max_extraction_retries: int = 2,
) -> Command[SupervisorTarget]:
    """Coordinates specialist agents via LangGraph Command handoffs with hard budget caps."""
    hop_count = int(state.get("hop_count", 0))
    tool_call_count = int(state.get("tool_call_count", 0))

    budget_error = budget.check(hop_count=hop_count, tool_call_count=tool_call_count)
    if budget_error is not None:
        logger.warning(
            "Supervisor escalating on budget exhaustion (run_id=%s, reason=%s)",
            state.get("run_id"),
            budget_error,
        )
        return Command(
            goto="escalate",
            update={
                "hop_count": hop_count + 1,
                "budget_exhausted": True,
                "status": WorkflowStatus.ESCALATE.value,
                "escalation_reason": budget_error,
                "validation_errors": [budget_error],
                "handoff_history": _append_handoff(
                    state,
                    from_agent="supervisor",
                    to_agent="escalate",
                    reason=budget_error,
                ),
            },
        )

    extracted = state.get("extracted_data") or {}
    po_number = extracted.get("po_number")
    retry_count = int(state.get("retry_count", 0))

    if not po_number and retry_count < max_extraction_retries:
        return Command(
            goto="extract",
            update={
                "hop_count": hop_count + 1,
                "handoff_history": _append_handoff(
                    state,
                    from_agent="supervisor",
                    to_agent="extract",
                    reason=f"PO number missing after attempt {retry_count}; retrying extraction",
                ),
            },
        )

    if not po_number:
        return Command(
            goto="validate",
            update={
                "hop_count": hop_count + 1,
                "handoff_history": _append_handoff(
                    state,
                    from_agent="supervisor",
                    to_agent="validate",
                    reason="PO number still missing after max retries; routing to deterministic gate",
                ),
            },
        )

    if state.get("audit_result") is None:
        return Command(
            goto="contract_investigator",
            update={
                "hop_count": hop_count + 1,
                "handoff_history": _append_handoff(
                    state,
                    from_agent="supervisor",
                    to_agent="contract_investigator",
                    reason=f"Investigate PO '{po_number}' and vendor contract clauses",
                ),
            },
        )

    if state.get("risk_result") is None:
        return Command(
            goto="fraud_risk_agent",
            update={
                "hop_count": hop_count + 1,
                "handoff_history": _append_handoff(
                    state,
                    from_agent="supervisor",
                    to_agent="fraud_risk_agent",
                    reason="Run duplicate-invoice and vendor payment history risk investigation",
                ),
            },
        )

    return Command(
        goto="validate",
        update={
            "hop_count": hop_count + 1,
            "handoff_history": _append_handoff(
                state,
                from_agent="supervisor",
                to_agent="validate",
                reason="Contract and fraud investigations complete; handing off to deterministic Policy Gate",
            ),
        },
    )


def contract_investigator_node(
    state: InvoiceState,
    *,
    gateway: ToolGateway,
    auditor: ContractAuditor,
    top_k: int,
    budget: ExecutionBudget,
) -> Command[Literal["supervisor"]]:
    """Specialist agent investigating ERP PO and vendor contract clauses via ToolGateway."""
    data = state["extracted_data"]
    vendor_id = data["vendor_id"]
    po_number = data.get("po_number")
    line_items = data.get("line_items") or []

    tool_trace = list(state.get("tool_trace") or [])
    tool_calls = int(state.get("tool_call_count", 0))

    po_record = None
    if po_number and tool_calls < budget.max_tool_calls:
        po_record = _call_gateway_traced(
            gateway,
            tool_name="lookup_purchase_order",
            arguments={"po_number": po_number},
            agent_role="contract_investigator",
            trace_entries=tool_trace,
        )
        tool_calls += 1

    retrieved_clauses: set[str] = set()
    queries = [item["description"] for item in line_items]
    raw_lower = (state.get("raw_invoice_text") or "").lower()
    if "net-" in raw_lower or "net " in raw_lower or "payment terms" in raw_lower:
        queries.append("standard payment terms Net-30")

    for query in queries:
        if tool_calls >= budget.max_tool_calls:
            break
        clauses = _call_gateway_traced(
            gateway,
            tool_name="search_vendor_contracts",
            arguments={"vendor_id": vendor_id, "query": query, "top_k": top_k},
            agent_role="contract_investigator",
            trace_entries=tool_trace,
        )
        tool_calls += 1
        retrieved_clauses.update(clauses or [])

    audit_result = auditor.audit(data, sorted(retrieved_clauses))
    dumped = audit_result.model_dump()

    findings = [
        f"PO '{po_number}': {'found (' + str(po_record.get('status')) + ')' if po_record else 'NOT FOUND'}",
        f"Retrieved {len(retrieved_clauses)} contract clause(s); compliant={dumped['contract_compliant']}",
    ]
    if dumped.get("discrepancies"):
        findings.extend(dumped["discrepancies"])

    return Command(
        goto="supervisor",
        update={
            "po_record": po_record,
            "audit_result": dumped,
            "tool_trace": tool_trace,
            "tool_call_count": tool_calls,
            "handoff_history": _append_handoff(
                state,
                from_agent="contract_investigator",
                to_agent="supervisor",
                reason="Contract & PO investigation complete",
                findings=findings,
            ),
        },
    )


def fraud_risk_agent_node(
    state: InvoiceState,
    *,
    gateway: ToolGateway,
    budget: ExecutionBudget,
) -> Command[Literal["supervisor"]]:
    """Specialist fraud/risk agent querying duplicate checks & vendor history via ToolGateway."""
    data = state["extracted_data"]
    vendor_id = data["vendor_id"]
    total = float(data.get("total") or 0.0)
    po_number = data.get("po_number")
    content_hash = sha256((state.get("raw_invoice_text") or "").encode("utf-8")).hexdigest()

    tool_trace = list(state.get("tool_trace") or [])
    tool_calls = int(state.get("tool_call_count", 0))

    risk_score = 10
    flags: list[str] = []

    if tool_calls < budget.max_tool_calls:
        dup = _call_gateway_traced(
            gateway,
            tool_name="check_duplicate_invoice",
            arguments={
                "vendor_id": vendor_id,
                "total": total,
                "po_number": po_number,
                "content_sha256": content_hash,
            },
            agent_role="fraud_risk_agent",
            trace_entries=tool_trace,
        )
        tool_calls += 1
        if isinstance(dup, dict) and dup.get("is_duplicate"):
            risk_score += 60
            flags.append(f"Potential duplicate invoice: {dup.get('reason') or dup.get('matching_thread_ids')}")

    if tool_calls < budget.max_tool_calls:
        history = _call_gateway_traced(
            gateway,
            tool_name="get_vendor_payment_history",
            arguments={"vendor_id": vendor_id, "limit": 10},
            agent_role="fraud_risk_agent",
            trace_entries=tool_trace,
        )
        tool_calls += 1
        if isinstance(history, list):
            prior_totals = [
                float(row["total"])
                for row in history
                if row.get("thread_id") != state.get("thread_id") and row.get("total") is not None
            ]
            if len(prior_totals) >= 2:
                avg_total = sum(prior_totals) / len(prior_totals)
                if avg_total > 0 and total >= 3.0 * avg_total:
                    risk_score += 25
                    flags.append(
                        f"Amount anomaly: ${total:,.2f} is >= 3x vendor historical average (${avg_total:,.2f})"
                    )
            if len(prior_totals) >= 5:
                risk_score += 10
                flags.append(f"Elevated vendor invoice frequency ({len(prior_totals)} recent invoices)")

    risk_score = min(100, risk_score)
    findings = [f"risk_score={risk_score}", *(flags or ["No fraud or duplicate signals detected"])]

    return Command(
        goto="supervisor",
        update={
            "risk_result": {
                "risk_score": risk_score,
                "flags": flags,
            },
            "tool_trace": tool_trace,
            "tool_call_count": tool_calls,
            "handoff_history": _append_handoff(
                state,
                from_agent="fraud_risk_agent",
                to_agent="supervisor",
                reason="Fraud & risk investigation complete",
                findings=findings,
            ),
        },
    )
