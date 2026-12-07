from typing import TypedDict, Optional, Dict, Any

class InvoiceState(TypedDict):
    run_id: str
    raw_invoice_text: str
    extracted_data: Optional[Dict[str, Any]]
    audit_result: Optional[Dict[str, Any]]
    risk_result: Optional[Dict[str, Any]]
    status: str
    escalation_reason: Optional[str]
    retry_count: int