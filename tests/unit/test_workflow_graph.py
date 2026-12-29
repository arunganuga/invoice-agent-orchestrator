from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.domain.enums import Decision, WorkflowStatus
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem, PurchaseOrder
from src.workflow.graph import (
    build_graph,
    route_after_extract,
    route_after_human_review,
    route_after_validation,
)
from src.workflow.nodes import pay_node, validate_node
from src.workflow.prompts import EXTRACTION_RETRY_HINT, build_extraction_messages
from src.workflow.state import new_invoice_state
from tests.fakes import FakePaymentLock, make_fake_graph_deps, make_valid_state


def test_extraction_messages_add_retry_hint_only_after_first_attempt():
    first = build_extraction_messages("raw invoice", attempt=1)
    second = build_extraction_messages("raw invoice", attempt=2)
    assert EXTRACTION_RETRY_HINT not in first[0][1]
    assert EXTRACTION_RETRY_HINT in second[0][1]
    assert "<raw_invoice>" in first[1][1]


def test_routers():
    assert route_after_extract({"extracted_data": {"po_number": "PO-1"}, "retry_count": 1}) == [
        "audit",
        "risk",
    ]
    assert (
        route_after_extract({"extracted_data": {"po_number": None}, "retry_count": 1}, max_retries=2)
        == ["extract"]
    )
    assert (
        route_after_extract({"extracted_data": {"po_number": None}, "retry_count": 2}, max_retries=2)
        == "validate"
    )
    assert route_after_validation({"status": WorkflowStatus.APPROVED}) == "pay"
    assert route_after_validation({"status": WorkflowStatus.ESCALATE}) == "escalate"
    assert route_after_human_review({"status": WorkflowStatus.HUMAN_APPROVED}) == "pay"
    assert route_after_human_review({"status": WorkflowStatus.REJECTED}) == "end"


def test_validate_node_missing_extracted_data_and_valid():
    out_missing = validate_node({"run_id": "r1", "extracted_data": None, "audit_result": None})
    assert out_missing["status"] == WorkflowStatus.ESCALATE
    assert len(out_missing["validation_errors"]) == 1

    out_ok = validate_node(make_valid_state())
    assert out_ok["status"] == WorkflowStatus.APPROVED
    assert out_ok["validation_errors"] == []


def test_pay_node_blocks_duplicate():
    lock = FakePaymentLock(allow=False)
    state = {
        "thread_id": "t-dup",
        "run_id": "dup-1",
        "extracted_data": {"vendor_id": "VEND-101", "total": 100.0},
    }
    out = pay_node(state, payment_lock=lock)
    assert out["status"] == WorkflowStatus.DUPLICATE_BLOCKED


def test_graph_auto_approve_flow():
    deps, lock = make_fake_graph_deps()
    graph = build_graph(deps, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-auto"}}
    initial = new_invoice_state("t-auto", "Invoice for VEND-101 PO-9002 $3500")
    assert initial["thread_id"] == "t-auto"
    assert initial["run_id"] != initial["thread_id"]

    result = graph.invoke(initial, config=config)
    assert result["status"] == WorkflowStatus.PAID
    assert result["po_record"]["po_number"] == "PO-9002"
    assert "t-auto" in lock.locked_keys


def test_graph_retry_recovers_po_on_second_attempt():
    first_missing_po = ExtractedInvoice(
        vendor_id="VEND-101",
        po_number=None,
        line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
        total=3500.0,
    )
    second_with_po = ExtractedInvoice(
        vendor_id="VEND-101",
        po_number="PO-9002",
        line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
        total=3500.0,
    )
    deps, _ = make_fake_graph_deps(extracted=[first_missing_po, second_with_po])
    graph = build_graph(deps, checkpointer=MemorySaver())
    result = graph.invoke(
        new_invoice_state("t-retry-ok", "Invoice"),
        config={"configurable": {"thread_id": "t-retry-ok"}},
    )
    assert result["retry_count"] == 2
    assert result["status"] == WorkflowStatus.PAID
    assert len(deps.extractor.calls) == 2


def test_graph_exhausted_po_retries_escalates_without_audit():
    missing_po = ExtractedInvoice(
        vendor_id="VEND-101",
        po_number=None,
        line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
        total=3500.0,
    )
    deps, _ = make_fake_graph_deps(extracted=missing_po, max_extraction_retries=2)
    graph = build_graph(deps, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-no-po"}}
    graph.invoke(new_invoice_state("t-no-po", "Invoice without PO"), config=config)

    snap = graph.get_state(config)
    assert snap.next
    assert snap.values["retry_count"] == 2
    assert len(deps.auditor.calls) == 0
    assert "PO number missing" in snap.tasks[0].interrupts[0].value["discrepancies"][0]


def test_graph_escalates_on_deterministic_po_overrun_even_when_contract_compliant():
    deps, _ = make_fake_graph_deps(
        po=PurchaseOrder(po_number="PO-8841", vendor_id="VEND-101", max_amount=4000.0, status="OPEN"),
        extracted=ExtractedInvoice(
            vendor_id="VEND-101",
            po_number="PO-8841",
            line_items=[LineItem(description="Racks", quantity=10, unit_price=450.0)],
            total=4500.0,
        ),
        audit=AuditResult(contract_compliant=True, discrepancies=[]),
    )
    graph = build_graph(deps, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-overrun"}}
    graph.invoke(new_invoice_state("t-overrun", "Invoice exceeding PO max"), config=config)

    snap = graph.get_state(config)
    assert snap.next
    discrepancies = snap.tasks[0].interrupts[0].value["discrepancies"]
    assert len(discrepancies) == 1
    assert "exceeds PO 'PO-8841'" in discrepancies[0]


def test_graph_hitl_approve_and_reject_paths():
    # Approve path
    deps_approve, lock_approve = make_fake_graph_deps(
        audit=AuditResult(contract_compliant=False, discrepancies=["Rush surcharge exceeds $500 cap"])
    )
    graph_approve = build_graph(deps_approve, checkpointer=MemorySaver())
    cfg_approve = {"configurable": {"thread_id": "t-hitl-approve"}}
    graph_approve.invoke(new_invoice_state("t-hitl-approve", "rush"), config=cfg_approve)
    resumed = graph_approve.invoke(Command(resume=Decision.APPROVE.value), config=cfg_approve)
    assert resumed["status"] == WorkflowStatus.PAID
    assert "t-hitl-approve" in lock_approve.locked_keys

    # Reject path
    deps_reject, lock_reject = make_fake_graph_deps(
        audit=AuditResult(contract_compliant=False, discrepancies=["Rush surcharge exceeds $500 cap"])
    )
    graph_reject = build_graph(deps_reject, checkpointer=MemorySaver())
    cfg_reject = {"configurable": {"thread_id": "t-hitl-reject"}}
    graph_reject.invoke(new_invoice_state("t-hitl-reject", "rush"), config=cfg_reject)
    rejected = graph_reject.invoke(Command(resume=Decision.REJECT.value), config=cfg_reject)
    assert rejected["status"] == WorkflowStatus.REJECTED
    assert "t-hitl-reject" not in lock_reject.locked_keys
