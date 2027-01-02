from typing import Any, Required, TypedDict
import uuid

from src.domain.enums import WorkflowStatus


class LineItemDict(TypedDict):
    description: str
    quantity: int
    unit_price: float


class ExtractedInvoiceDict(TypedDict):
    vendor_id: str
    po_number: str | None
    line_items: list[LineItemDict]
    total: float


class PurchaseOrderDict(TypedDict):
    po_number: str
    vendor_id: str
    max_amount: float
    status: str


class AuditResultDict(TypedDict):
    contract_compliant: bool
    discrepancies: list[str]


class RiskResultDict(TypedDict):
    risk_score: int
    flags: list[str]


class InvoiceState(TypedDict, total=False):
    thread_id: Required[str]
    run_id: Required[str]
    raw_invoice_text: Required[str]
    extracted_data: ExtractedInvoiceDict | None
    po_record: PurchaseOrderDict | None
    audit_result: AuditResultDict | None
    risk_result: RiskResultDict | None
    status: WorkflowStatus | str
    escalation_reason: str | None
    validation_errors: list[str]
    retry_count: int
    handoff_history: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    hop_count: int
    tool_call_count: int
    budget_exhausted: bool


def new_invoice_state(
    thread_id: str,
    raw_invoice_text: str,
    *,
    run_id: str | None = None,
) -> InvoiceState:
    return {
        "thread_id": thread_id,
        "run_id": run_id or str(uuid.uuid4()),
        "raw_invoice_text": raw_invoice_text,
        "extracted_data": None,
        "po_record": None,
        "audit_result": None,
        "risk_result": None,
        "status": WorkflowStatus.NEW.value,
        "escalation_reason": None,
        "validation_errors": [],
        "retry_count": 0,
        "handoff_history": [],
        "tool_trace": [],
        "hop_count": 0,
        "tool_call_count": 0,
        "budget_exhausted": False,
    }
