from functools import partial

from langgraph.graph import END, START, StateGraph

from src.domain import WorkflowStatus
from src.nodes import (
    audit_node,
    escalate_node,
    extract_node,
    pay_node,
    risk_node,
    validate_node,
)
from src.resources import AppResources
from src.state import InvoiceState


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


def build_graph(resources: AppResources, checkpointer=None):
    builder = StateGraph(InvoiceState)
    builder.add_node("extract", partial(extract_node, resources=resources))
    builder.add_node("audit", partial(audit_node, resources=resources))
    builder.add_node("risk", risk_node)
    builder.add_node("validate", partial(validate_node, resources=resources))
    builder.add_node("pay", partial(pay_node, resources=resources))
    builder.add_node("escalate", escalate_node)

    builder.add_edge(START, "extract")
    builder.add_conditional_edges(
        "extract",
        partial(route_after_extract, max_retries=resources.settings.max_extraction_retries),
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
