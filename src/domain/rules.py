from dataclasses import dataclass
from typing import Protocol

from src.workflow.state import InvoiceState


@dataclass(frozen=True)
class RuleResult:
    passed: bool
    reason: str | None = None


@dataclass(frozen=True)
class ValidationContext:
    auto_approve_max_risk_score: int = 20
    auto_approve_max_total: float = 10000.0
    line_item_sum_tolerance: float = 0.01


class Rule(Protocol):
    name: str

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult: ...


class PoPresent:
    name = "po_present"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        if not data.get("po_number"):
            return RuleResult(False, "PO number missing after maximum extraction retries")
        return RuleResult(True)


class PoExistsAndOpen:
    name = "po_exists_and_open"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        po_number = data.get("po_number")
        if not po_number:
            return RuleResult(True)

        po_record = state.get("po_record")
        if po_record is None:
            return RuleResult(False, f"Purchase Order '{po_number}' not found in ERP")

        status = str(po_record.get("status", "")).strip().upper()
        if status != "OPEN":
            return RuleResult(
                False,
                f"Purchase Order '{po_record['po_number']}' is not OPEN (status: {po_record.get('status')})",
            )
        return RuleResult(True)


class PoVendorMatchesInvoice:
    name = "po_vendor_matches_invoice"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        po_record = state.get("po_record")
        if not data or po_record is None:
            return RuleResult(True)

        inv_vendor = str(data.get("vendor_id", "")).strip()
        po_vendor = str(po_record.get("vendor_id", "")).strip()
        if inv_vendor.upper() != po_vendor.upper():
            return RuleResult(
                False,
                f"Vendor mismatch: invoice vendor '{inv_vendor}' does not match PO vendor '{po_vendor}'",
            )
        return RuleResult(True)


class TotalWithinPoMaxAmount:
    name = "total_within_po_max_amount"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        po_record = state.get("po_record")
        if not data or po_record is None:
            return RuleResult(True)

        total = float(data.get("total", 0.0))
        max_amount = float(po_record["max_amount"])
        if total > max_amount:
            return RuleResult(
                False,
                f"Invoice total ${total:,.2f} exceeds PO '{po_record['po_number']}' max amount ${max_amount:,.2f}",
            )
        return RuleResult(True)


class LineItemsSumToTotal:
    name = "line_items_sum_to_total"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        if "line_items" not in data or data["line_items"] is None:
            return RuleResult(True)

        items_sum = sum(
            item["quantity"] * item["unit_price"] for item in data["line_items"]
        )
        total = float(data.get("total", 0.0))
        if abs(items_sum - total) > ctx.line_item_sum_tolerance:
            return RuleResult(
                False,
                f"Line items sum (${items_sum:,.2f}) does not match invoice total (${total:,.2f})",
            )
        return RuleResult(True)


class TotalBelowAutoApproveLimit:
    name = "total_below_auto_approve_limit"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        if not data:
            return RuleResult(True)

        total = float(data.get("total", 0.0))
        if total >= ctx.auto_approve_max_total:
            return RuleResult(
                False,
                f"Invoice total ${total:,.2f} meets or exceeds auto-approve limit (${ctx.auto_approve_max_total:,.2f})",
            )
        return RuleResult(True)


class ContractCompliant:
    name = "contract_compliant"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        if not data.get("po_number"):
            return RuleResult(True)

        audit = state.get("audit_result") or {}
        if not audit.get("contract_compliant", False):
            discrepancies = audit.get("discrepancies") or []
            reason = (
                "; ".join(discrepancies)
                if discrepancies
                else "Invoice failed contract compliance check"
            )
            return RuleResult(False, reason)
        return RuleResult(True)


class RiskBelowThreshold:
    name = "risk_below_threshold"

    def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
        data = state.get("extracted_data") or {}
        if not data.get("po_number"):
            return RuleResult(True)

        risk = state.get("risk_result") or {}
        score = int(risk.get("risk_score", 100))
        if score >= ctx.auto_approve_max_risk_score:
            return RuleResult(
                False,
                f"Risk score ({score}) meets or exceeds auto-approve threshold ({ctx.auto_approve_max_risk_score})",
            )
        return RuleResult(True)


DEFAULT_RULES: tuple[Rule, ...] = (
    PoPresent(),
    PoExistsAndOpen(),
    PoVendorMatchesInvoice(),
    TotalWithinPoMaxAmount(),
    LineItemsSumToTotal(),
    TotalBelowAutoApproveLimit(),
    ContractCompliant(),
    RiskBelowThreshold(),
)
