from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from src.domain.rules import ValidationContext
from src.tools.gateway import ToolGateway
from src.workflow.agents import (
    contract_investigator_node,
    fraud_risk_agent_node,
    supervisor_agent_node,
)
from src.workflow.graph import GraphDeps, route_after_human_review, route_after_validation
from src.workflow.handoffs import ExecutionBudget
from src.workflow.nodes import escalate_node, extract_node, pay_node, validate_node
from src.workflow.state import InvoiceState


def build_multi_agent_graph(
    deps: GraphDeps,
    *,
    tool_gateway: ToolGateway,
    budget: ExecutionBudget | None = None,
    checkpointer=None,
):
    """Builds the Supervisor + Specialist Multi-Agent StateGraph using Command(goto=...) handoffs."""
    exec_budget = budget or ExecutionBudget()
    builder = StateGraph(InvoiceState)

    builder.add_node("extract", partial(extract_node, extractor=deps.extractor))
    builder.add_node(
        "supervisor",
        partial(
            supervisor_agent_node,
            budget=exec_budget,
            max_extraction_retries=deps.max_extraction_retries,
        ),
    )
    builder.add_node(
        "contract_investigator",
        partial(
            contract_investigator_node,
            gateway=tool_gateway,
            auditor=deps.auditor,
            top_k=deps.contract_search_top_k,
            budget=exec_budget,
        ),
    )
    builder.add_node(
        "fraud_risk_agent",
        partial(
            fraud_risk_agent_node,
            gateway=tool_gateway,
            budget=exec_budget,
        ),
    )
    validation_ctx = ValidationContext(
        auto_approve_max_risk_score=deps.auto_approve_max_risk_score,
        auto_approve_max_total=deps.auto_approve_max_total,
    )
    builder.add_node(
        "validate",
        partial(validate_node, rules=deps.validation_rules, ctx=validation_ctx),
    )
    builder.add_node("pay", partial(pay_node, payment_lock=deps.payment_lock))
    builder.add_node("escalate", escalate_node)

    # Intake hands off to supervisor, which dynamically coordinates specialists via Command(goto=...)
    builder.add_edge(START, "extract")
    builder.add_edge("extract", "supervisor")

    # Deterministic Policy Gate & HITL settlement remain identical to the DAG graph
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
