import json

from langchain_google_genai import ChatGoogleGenerativeAI

from src.prompts import AUDIT_SYSTEM_PROMPT, build_extraction_messages
from src.schemas import AuditResult, ExtractedInvoice, PurchaseOrder
from src.state import ExtractedInvoiceDict


class GeminiInvoiceExtractor:
    def __init__(self, llm: ChatGoogleGenerativeAI) -> None:
        self._structured_llm = llm.with_structured_output(ExtractedInvoice)

    def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice:
        messages = build_extraction_messages(raw_text, attempt)
        return self._structured_llm.invoke(messages)


class GeminiContractAuditor:
    def __init__(self, llm: ChatGoogleGenerativeAI) -> None:
        self._structured_llm = llm.with_structured_output(AuditResult)

    def audit(
        self,
        invoice: ExtractedInvoiceDict,
        po_record: PurchaseOrder | None,
        clauses: list[str],
    ) -> AuditResult:
        payload = {
            "invoice_total": invoice["total"],
            "invoice_line_items": invoice["line_items"],
            "sql_purchase_order_record": po_record.model_dump() if po_record else None,
            "vendor_contract_clauses": sorted(clauses),
        }
        messages = [
            ("system", AUDIT_SYSTEM_PROMPT),
            ("human", json.dumps(payload, indent=2)),
        ]
        return self._structured_llm.invoke(messages)
