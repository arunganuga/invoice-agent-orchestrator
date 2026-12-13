from langgraph.graph import StateGraph, START, END 
from src.state import InvoiceState
from src.nodes import extract_node, audit_node, risk_node, validate_node, pay_node, escalate_node

def route_after_extract(state: InvoiceState) -> str:
    po = (state.get("extracted_data") or {}).get("po_number")
    if po:
        return ["audit", "risk"]
    if state.get("retry_count", 0) < 2:
        return ["extract"]
    return "validate"

def route_after_validation(state: InvoiceState) -> str:
    """Deterministic router: decides which downstream node runs next."""
    if state["status"] == "APPROVED":
        return "pay"
    return "escalate"

def route_after_human_review(state: InvoiceState) -> str:
    if state["status"] == "HUMAN_APPROVED":
        return "pay"
    return "end"

def build_graph(checkpointer=None):
    builder = StateGraph(InvoiceState)
    builder.add_node("extract", extract_node)
    builder.add_node("audit", audit_node)
    builder.add_node("risk", risk_node)
    builder.add_node("validate", validate_node)
    builder.add_node("pay", pay_node)
    builder.add_node("escalate", escalate_node)

    builder.add_edge(START, "extract")
    builder.add_conditional_edges(
        "extract",
        route_after_extract,
        {"extract": "extract", "audit": "audit", "risk": "risk", "validate": "validate"},
    )

    builder.add_edge("audit", "validate")
    builder.add_edge("risk", "validate")

    # Conditional edges after validation
    builder.add_conditional_edges(
        "validate",
        route_after_validation,
        {"pay": "pay", "escalate": "escalate"}
    )

    builder.add_conditional_edges(
        "escalate",
        route_after_human_review,
        {"pay": "pay", "end": END}
    )

    # Final terminal edges
    builder.add_edge("pay", END)

    graph = builder.compile(checkpointer=checkpointer)
    return graph