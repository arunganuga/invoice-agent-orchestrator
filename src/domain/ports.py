from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from src.domain.enums import Decision, OverrideReasonCode
from src.domain.schemas import AuditResult, ExtractedInvoice, PurchaseOrder

if TYPE_CHECKING:
    from src.workflow.state import ExtractedInvoiceDict


class InvoiceExtractor(Protocol):
    def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice: ...


class ContractAuditor(Protocol):
    def audit(
        self,
        invoice: ExtractedInvoiceDict,
        clauses: list[str],
    ) -> AuditResult: ...


class PurchaseOrderRepository(Protocol):
    def get(self, po_number: str | None) -> PurchaseOrder | None: ...


class ContractSearch(Protocol):
    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]: ...


class PaymentLock(Protocol):
    def acquire(self, idempotency_key: str) -> bool: ...


class JobQueue(Protocol):
    async def enqueue_run(
        self,
        thread_id: str,
        raw_invoice_text: str,
        *,
        request_id: str | None = None,
    ) -> str: ...

    async def enqueue_resume(
        self,
        thread_id: str,
        decision: Decision,
        *,
        request_id: str | None = None,
    ) -> str: ...


class EvalFeedback(Protocol):
    def record_human_decision(
        self,
        *,
        thread_id: str,
        trace_id: str | None,
        decision: Decision,
        override_reason_code: OverrideReasonCode | None = None,
        reviewer: str | None = None,
        comment: str | None = None,
    ) -> None: ...

    def record_auto_pay_audit(
        self,
        *,
        thread_id: str,
        trace_id: str | None,
        valid: bool,
        reviewer: str | None = None,
        comment: str | None = None,
    ) -> None: ...
