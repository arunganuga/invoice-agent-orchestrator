from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from evals.recording import StubContractSearch, run_case_with_recording
from evals.schemas import load_and_validate_all_datasets
from src.domain.enums import WorkflowStatus
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem, PurchaseOrder
from src.tools import InProcessToolTransport, ToolGateway, build_default_tool_registry
from src.workflow.handoffs import ExecutionBudget
from src.workflow.multi_agent_graph import build_multi_agent_graph
from src.workflow.state import new_invoice_state
from tests.fakes import FakeAuditor, FakeExtractor, make_fake_graph_deps


def _make_gateway(
    *,
    po: PurchaseOrder | None = None,
    clauses: list[str] | None = None,
    duplicate_result: dict | None = None,
    history_result: list[dict] | None = None,
) -> ToolGateway:
    transport = InProcessToolTransport(
        {
            "lookup_purchase_order": lambda po_number: (
                po.model_dump() if (po and po.po_number == po_number) else None
            ),
            "search_vendor_contracts": lambda vendor_id, query, top_k=2: (
                (clauses or ["Standard pricing for Cloud Server Racks is $350.00 per unit."])[:top_k]
            ),
            "check_duplicate_invoice": lambda vendor_id, total, po_number=None, content_sha256=None: (
                duplicate_result
                or {"is_duplicate": False, "matching_thread_ids": [], "reason": None}
            ),
            "get_vendor_payment_history": lambda vendor_id, limit=10: (
                history_result if history_result is not None else []
            ),
        }
    )
    return ToolGateway(registry=build_default_tool_registry(), transport=transport)


def test_multi_agent_auto_approve_records_handoffs_and_tool_trace():
    po = PurchaseOrder(po_number="PO-9002", vendor_id="VEND-101", max_amount=8000.0, status="OPEN")
    deps, _ = make_fake_graph_deps(po=po)
    gateway = _make_gateway(po=po)
    cp = MemorySaver()
    graph = build_multi_agent_graph(deps, tool_gateway=gateway, checkpointer=cp)

    result = graph.invoke(
        new_invoice_state("thread-ma-1", "Clean invoice VEND-101 PO-9002 Net-30"),
        config={"configurable": {"thread_id": "thread-ma-1"}},
    )
    assert result["status"] == WorkflowStatus.PAID.value
    assert result["budget_exhausted"] is False
    assert result["risk_result"]["risk_score"] == 10

    handoff_pairs = [(h["from_agent"], h["to_agent"]) for h in result["handoff_history"]]
    assert ("supervisor", "contract_investigator") in handoff_pairs
    assert ("contract_investigator", "supervisor") in handoff_pairs
    assert ("supervisor", "fraud_risk_agent") in handoff_pairs
    assert ("fraud_risk_agent", "supervisor") in handoff_pairs
    assert ("supervisor", "validate") in handoff_pairs

    called_tools = {t["tool_name"] for t in result["tool_trace"]}
    assert called_tools == {
        "lookup_purchase_order",
        "search_vendor_contracts",
        "check_duplicate_invoice",
        "get_vendor_payment_history",
    }


def test_multi_agent_fraud_agent_escalates_on_duplicate_invoice_and_resumes():
    po = PurchaseOrder(po_number="PO-9002", vendor_id="VEND-101", max_amount=8000.0, status="OPEN")
    deps, _ = make_fake_graph_deps(po=po)
    gateway = _make_gateway(
        po=po,
        duplicate_result={
            "is_duplicate": True,
            "matching_thread_ids": ["thread-old-1"],
            "reason": "exact raw invoice hash match (thread-old-1)",
        },
    )
    cp = MemorySaver()
    graph = build_multi_agent_graph(deps, tool_gateway=gateway, checkpointer=cp)
    cfg = {"configurable": {"thread_id": "thread-ma-dup"}}

    graph.invoke(new_invoice_state("thread-ma-dup", "Duplicate invoice text"), config=cfg)
    snap = graph.get_state(cfg)
    assert snap.next == ("escalate",)
    assert snap.values["risk_result"]["risk_score"] == 70
    assert any("duplicate" in f.lower() for f in snap.values["risk_result"]["flags"])

    # Human rejects duplicate
    resumed = graph.invoke(Command(resume="reject"), config=cfg)
    assert resumed["status"] == WorkflowStatus.REJECTED.value


def test_multi_agent_budget_exhaustion_gracefully_escalates():
    po = PurchaseOrder(po_number="PO-9002", vendor_id="VEND-101", max_amount=8000.0, status="OPEN")
    deps, _ = make_fake_graph_deps(po=po)
    gateway = _make_gateway(po=po)
    cp = MemorySaver()
    # Tight max_hops=1 forces budget exhaustion before specialists finish
    graph = build_multi_agent_graph(
        deps,
        tool_gateway=gateway,
        budget=ExecutionBudget(max_hops=1, max_tool_calls=12),
        checkpointer=cp,
    )
    cfg = {"configurable": {"thread_id": "thread-ma-budget"}}

    graph.invoke(new_invoice_state("thread-ma-budget", "Invoice text"), config=cfg)
    snap = graph.get_state(cfg)
    assert snap.next == ("escalate",)
    assert snap.values["budget_exhausted"] is True
    assert "max_hops" in (snap.values["escalation_reason"] or "")


def test_eval_recording_supports_multi_agent_orchestration_mode():
    catalog, datasets = load_and_validate_all_datasets()
    clean_case = next(c for c in datasets["dev"].cases if c.id == "dev-clean-01")
    extractor = FakeExtractor(
        ExtractedInvoice(
            vendor_id="VEND-101",
            po_number="PO-9002",
            line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
            total=3500.0,
        )
    )
    trace = run_case_with_recording(
        clean_case,
        extractor=extractor,
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        base_contract_search=StubContractSearch(catalog),
        catalog=catalog,
        orchestration_mode="multi_agent",
    )
    assert trace.final_status == "PAID"
    assert "supervisor" in trace.executed_nodes
    assert "contract_investigator" in trace.executed_nodes
    assert "fraud_risk_agent" in trace.executed_nodes
