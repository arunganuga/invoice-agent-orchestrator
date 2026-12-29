import json

from langchain_google_genai import ChatGoogleGenerativeAI

from src.core.errors import ExtractionFailedError, UpstreamUnavailableError
from src.core.metrics import LLM_ERRORS_TOTAL, UPSTREAM_ERRORS_TOTAL
from src.domain.schemas import AuditResult, ExtractedInvoice
from src.workflow.prompts import AUDIT_SYSTEM_PROMPT, build_extraction_messages
from src.workflow.state import ExtractedInvoiceDict


class GeminiInvoiceExtractor:
    def __init__(self, llm: ChatGoogleGenerativeAI) -> None:
        self._structured_llm = llm.with_structured_output(ExtractedInvoice)

    def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice:
        messages = build_extraction_messages(raw_text, attempt)
        try:
            return self._structured_llm.invoke(messages)
        except Exception as exc:
            LLM_ERRORS_TOTAL.labels(operation="extract").inc()
            raise ExtractionFailedError(f"Invoice extraction failed on attempt {attempt}: {exc}") from exc


class GeminiContractAuditor:
    def __init__(self, llm: ChatGoogleGenerativeAI) -> None:
        self._structured_llm = llm.with_structured_output(AuditResult)

    def audit(
        self,
        invoice: ExtractedInvoiceDict,
        clauses: list[str],
    ) -> AuditResult:
        payload = {
            "invoice_total": invoice["total"],
            "invoice_line_items": invoice["line_items"],
            "vendor_contract_clauses": sorted(clauses),
        }
        messages = [
            ("system", AUDIT_SYSTEM_PROMPT),
            ("human", json.dumps(payload, indent=2)),
        ]
        try:
            return self._structured_llm.invoke(messages)
        except Exception as exc:
            LLM_ERRORS_TOTAL.labels(operation="audit").inc()
            UPSTREAM_ERRORS_TOTAL.labels(service="gemini").inc()
            raise UpstreamUnavailableError("gemini", str(exc)) from exc
