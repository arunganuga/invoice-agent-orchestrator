import pytest

from src.domain.enums import WorkflowStatus
from src.domain.rules import (
    ContractCompliant,
    DEFAULT_RULES,
    LineItemsSumToTotal,
    PoExistsAndOpen,
    PoPresent,
    PoVendorMatchesInvoice,
    RiskBelowThreshold,
    RuleResult,
    TotalBelowAutoApproveLimit,
    TotalWithinPoMaxAmount,
    ValidationContext,
)
from src.workflow.nodes import validate_node
from src.workflow.state import InvoiceState
from tests.fakes import make_valid_state


@pytest.fixture
def ctx() -> ValidationContext:
    return ValidationContext(
        auto_approve_max_risk_score=20,
        auto_approve_max_total=10000.0,
        line_item_sum_tolerance=0.01,
    )


def test_po_present_passes_and_fails(ctx: ValidationContext):
    rule = PoPresent()
    assert rule.evaluate(make_valid_state(), ctx).passed

    missing = make_valid_state()
    missing["extracted_data"]["po_number"] = None
    res = rule.evaluate(missing, ctx)
    assert not res.passed
    assert "PO number missing" in res.reason

    no_data: InvoiceState = {"thread_id": "t", "run_id": "r", "raw_invoice_text": "x", "extracted_data": None}
    assert not rule.evaluate(no_data, ctx).passed


def test_po_exists_and_open_edge_cases(ctx: ValidationContext):
    rule = PoExistsAndOpen()
    assert rule.evaluate(make_valid_state(), ctx).passed

    # Skips cleanly when PO number itself is missing (handled by PoPresent)
    no_po_num = make_valid_state()
    no_po_num["extracted_data"]["po_number"] = None
    no_po_num["po_record"] = None
    assert rule.evaluate(no_po_num, ctx).passed

    # Missing PO record in ERP
    missing_erp = make_valid_state()
    missing_erp["po_record"] = None
    res_missing = rule.evaluate(missing_erp, ctx)
    assert not res_missing.passed
    assert "not found" in res_missing.reason

    # Closed PO status
    closed = make_valid_state()
    closed["po_record"]["status"] = "CLOSED"
    res_closed = rule.evaluate(closed, ctx)
    assert not res_closed.passed
    assert "not OPEN" in res_closed.reason

    # Case-insensitive OPEN with whitespace passes
    mixed_case = make_valid_state()
    mixed_case["po_record"]["status"] = " open "
    assert rule.evaluate(mixed_case, ctx).passed


def test_po_vendor_matches_invoice(ctx: ValidationContext):
    rule = PoVendorMatchesInvoice()
    assert rule.evaluate(make_valid_state(), ctx).passed

    # Case-insensitive match passes
    case_diff = make_valid_state()
    case_diff["extracted_data"]["vendor_id"] = " vend-101 "
    assert rule.evaluate(case_diff, ctx).passed

    # Skips when po_record is absent
    no_po = make_valid_state()
    no_po["po_record"] = None
    assert rule.evaluate(no_po, ctx).passed

    # Mismatch fails
    mismatch = make_valid_state()
    mismatch["extracted_data"]["vendor_id"] = "VEND-999"
    res = rule.evaluate(mismatch, ctx)
    assert not res.passed
    assert "Vendor mismatch" in res.reason


def test_total_within_po_max_amount(ctx: ValidationContext):
    rule = TotalWithinPoMaxAmount()
    assert rule.evaluate(make_valid_state(), ctx).passed

    # Exact PO max amount is allowed
    exact = make_valid_state()
    exact["extracted_data"]["total"] = 8000.0
    assert rule.evaluate(exact, ctx).passed

    # Exceeding PO max amount fails
    over = make_valid_state()
    over["extracted_data"]["total"] = 8000.01
    res = rule.evaluate(over, ctx)
    assert not res.passed
    assert "exceeds PO" in res.reason

    # Skips if po_record is absent
    no_po = make_valid_state()
    no_po["po_record"] = None
    assert rule.evaluate(no_po, ctx).passed


def test_line_items_sum_to_total(ctx: ValidationContext):
    rule = LineItemsSumToTotal()
    assert rule.evaluate(make_valid_state(), ctx).passed

    # Within $0.01 tolerance passes
    within = make_valid_state()
    within["extracted_data"]["total"] = 3500.005
    assert rule.evaluate(within, ctx).passed

    # Beyond tolerance fails
    mismatch = make_valid_state()
    mismatch["extracted_data"]["total"] = 3500.02
    res = rule.evaluate(mismatch, ctx)
    assert not res.passed
    assert "does not match invoice total" in res.reason

    # Skips when line_items key is omitted
    partial_state = make_valid_state()
    del partial_state["extracted_data"]["line_items"]
    assert rule.evaluate(partial_state, ctx).passed


def test_total_below_auto_approve_limit(ctx: ValidationContext):
    rule = TotalBelowAutoApproveLimit()
    assert rule.evaluate(make_valid_state(), ctx).passed

    # Exact threshold ($10,000) escalates (strictly < limit)
    at_limit = make_valid_state()
    at_limit["extracted_data"]["total"] = 10000.0
    res = rule.evaluate(at_limit, ctx)
    assert not res.passed
    assert "auto-approve limit" in res.reason

    # Skips when extracted_data missing
    empty: InvoiceState = {"thread_id": "t", "run_id": "r", "raw_invoice_text": "x", "extracted_data": None}
    assert rule.evaluate(empty, ctx).passed


def test_contract_compliant(ctx: ValidationContext):
    rule = ContractCompliant()
    assert rule.evaluate(make_valid_state(), ctx).passed

    # Non-compliant with discrepancies
    bad = make_valid_state()
    bad["audit_result"] = {"contract_compliant": False, "discrepancies": ["Cap exceeded", "Bad terms"]}
    res = rule.evaluate(bad, ctx)
    assert not res.passed
    assert res.reason == "Cap exceeded; Bad terms"

    # Non-compliant with empty discrepancy list falls back to generic reason
    bad_empty = make_valid_state()
    bad_empty["audit_result"] = {"contract_compliant": False, "discrepancies": []}
    res_empty = rule.evaluate(bad_empty, ctx)
    assert not res_empty.passed
    assert "contract compliance check" in res_empty.reason

    # Skips when PO missing (audit did not run)
    no_po = make_valid_state()
    no_po["extracted_data"]["po_number"] = None
    no_po["audit_result"] = None
    assert rule.evaluate(no_po, ctx).passed


def test_risk_below_threshold(ctx: ValidationContext):
    rule = RiskBelowThreshold()
    assert rule.evaluate(make_valid_state(), ctx).passed

    # Exact boundary (20 >= 20) escalates
    at_boundary = make_valid_state()
    at_boundary["risk_result"] = {"risk_score": 20, "flags": []}
    res = rule.evaluate(at_boundary, ctx)
    assert not res.passed
    assert "Risk score (20)" in res.reason

    # Missing risk_result defaults to 100 -> escalates
    missing_risk = make_valid_state()
    missing_risk["risk_result"] = None
    assert not rule.evaluate(missing_risk, ctx).passed

    # Skips when PO missing
    no_po = make_valid_state()
    no_po["extracted_data"]["po_number"] = None
    no_po["risk_result"] = None
    assert rule.evaluate(no_po, ctx).passed


def test_custom_rule_extensibility_and_multi_failure_aggregation(ctx: ValidationContext):
    class BlockedVendorRule:
        name = "blocked_vendor"

        def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
            if (state.get("extracted_data") or {}).get("vendor_id") == "VEND-101":
                return RuleResult(False, "Vendor VEND-101 is temporarily on hold")
            return RuleResult(True)

    out = validate_node(
        make_valid_state(),
        rules=(*DEFAULT_RULES, BlockedVendorRule()),
        ctx=ctx,
    )
    assert out["status"] == WorkflowStatus.ESCALATE
    assert out["validation_errors"] == ["Vendor VEND-101 is temporarily on hold"]

    # Multiple failures aggregated simultaneously
    multi = make_valid_state()
    multi["extracted_data"]["vendor_id"] = "VEND-OTHER"
    multi["extracted_data"]["total"] = 9000.0
    multi["audit_result"] = {"contract_compliant": False, "discrepancies": ["Unauthorized rush fee"]}
    multi_out = validate_node(multi, ctx=ctx)
    assert multi_out["status"] == WorkflowStatus.ESCALATE
    assert len(multi_out["validation_errors"]) == 4
