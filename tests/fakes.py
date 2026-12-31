from collections.abc import Collection, Sequence
from datetime import datetime, timezone

from src.core.errors import InvalidTransitionError, ThreadNotFoundError
from src.domain.enums import Decision, OverrideReasonCode, WorkflowStatus
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem, PurchaseOrder
from src.repositories.decisions import DecisionRecord
from src.repositories.threads import ThreadRecord
from src.workflow.graph import GraphDeps
from src.workflow.state import ExtractedInvoiceDict, InvoiceState


class FakeExtractor:
    """Returns a single result or a sequence of results (one per attempt) or raises."""

    def __init__(
        self,
        result: ExtractedInvoice | Sequence[ExtractedInvoice] | None = None,
        *,
        fail_with: Exception | None = None,
    ) -> None:
        if isinstance(result, ExtractedInvoice):
            self._results: list[ExtractedInvoice] = [result]
        elif result is not None:
            self._results = list(result)
        else:
            self._results = []
        self.fail_with = fail_with
        self.calls: list[tuple[str, int]] = []

    def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice:
        self.calls.append((raw_text, attempt))
        if self.fail_with is not None:
            raise self.fail_with
        idx = min(attempt - 1, len(self._results) - 1)
        return self._results[idx]


class FakeAuditor:
    def __init__(
        self,
        result: AuditResult | None = None,
        *,
        fail_with: Exception | None = None,
    ) -> None:
        self.result = result or AuditResult(contract_compliant=True, discrepancies=[])
        self.fail_with = fail_with
        self.calls: list[tuple[ExtractedInvoiceDict, list[str]]] = []

    def audit(
        self,
        invoice: ExtractedInvoiceDict,
        clauses: list[str],
    ) -> AuditResult:
        self.calls.append((invoice, clauses))
        if self.fail_with is not None:
            raise self.fail_with
        return self.result


class FakePORepo:
    def __init__(self, records: dict[str, PurchaseOrder] | None = None) -> None:
        self._records = records or {}

    def get(self, po_number: str | None) -> PurchaseOrder | None:
        return self._records.get(po_number) if po_number else None


class FakeContractSearch:
    def __init__(self, clauses: list[str] | None = None) -> None:
        self._clauses = clauses or ["Standard pricing is $350.00/unit."]
        self.calls: list[tuple[str, str, int]] = []

    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]:
        self.calls.append((vendor_id, query, top_k))
        return self._clauses[:top_k]


class FakePaymentLock:
    def __init__(self, *, allow: bool = True) -> None:
        self._allow = allow
        self.locked_keys: set[str] = set()

    def acquire(self, idempotency_key: str) -> bool:
        if not self._allow or idempotency_key in self.locked_keys:
            return False
        self.locked_keys.add(idempotency_key)
        return True


class FakeJobQueue:
    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.enqueued: list[tuple[str, str, str, str | None]] = []
        self.fail_with = fail_with

    async def enqueue_run(
        self,
        thread_id: str,
        raw_invoice_text: str,
        *,
        request_id: str | None = None,
    ) -> str:
        if self.fail_with is not None:
            raise self.fail_with
        job_id = f"job-run-{len(self.enqueued) + 1}"
        self.enqueued.append(("run", thread_id, raw_invoice_text, request_id))
        return job_id

    async def enqueue_resume(
        self,
        thread_id: str,
        decision: Decision,
        *,
        request_id: str | None = None,
    ) -> str:
        if self.fail_with is not None:
            raise self.fail_with
        job_id = f"job-resume-{len(self.enqueued) + 1}"
        self.enqueued.append(("resume", thread_id, decision.value, request_id))
        return job_id


class FakeDecisionRepository:
    def __init__(self) -> None:
        self._records: list[DecisionRecord] = []

    def record(
        self,
        *,
        thread_id: str,
        decision: Decision,
        reviewer: str | None = None,
        comment: str | None = None,
        override_reason_code: OverrideReasonCode | None = None,
    ) -> DecisionRecord:
        rec = DecisionRecord(
            id=len(self._records) + 1,
            thread_id=thread_id,
            decision=decision.value,
            reviewer=reviewer,
            comment=comment,
            override_reason_code=override_reason_code.value if override_reason_code else None,
            decided_at=datetime.now(timezone.utc),
        )
        self._records.append(rec)
        return rec

    def list_for_thread(self, thread_id: str) -> list[DecisionRecord]:
        return [r for r in reversed(self._records) if r.thread_id == thread_id]


class FakeEvalFeedback:
    def __init__(self) -> None:
        self.human_decisions: list[dict] = []
        self.auto_pay_audits: list[dict] = []

    def record_human_decision(
        self,
        *,
        thread_id: str,
        trace_id: str | None,
        decision: Decision,
        override_reason_code: OverrideReasonCode | None = None,
        reviewer: str | None = None,
        comment: str | None = None,
    ) -> None:
        self.human_decisions.append(
            {
                "thread_id": thread_id,
                "trace_id": trace_id,
                "decision": decision,
                "override_reason_code": override_reason_code,
                "reviewer": reviewer,
                "comment": comment,
            }
        )

    def record_auto_pay_audit(
        self,
        *,
        thread_id: str,
        trace_id: str | None,
        valid: bool,
        reviewer: str | None = None,
        comment: str | None = None,
    ) -> None:
        self.auto_pay_audits.append(
            {
                "thread_id": thread_id,
                "trace_id": trace_id,
                "valid": valid,
                "reviewer": reviewer,
                "comment": comment,
            }
        )


class FakeThreadRepository:
    def __init__(self) -> None:
        self._threads: dict[str, ThreadRecord] = {}
        self.events: list[str] = []

    def create(
        self,
        thread_id: str,
        title: str,
        status: WorkflowStatus = WorkflowStatus.NEW,
    ) -> ThreadRecord:
        now = datetime.now(timezone.utc)
        rec = ThreadRecord(
            thread_id=thread_id,
            title=title,
            status=status.value,
            created_at=now,
            updated_at=now,
            error_message=None,
        )
        self._threads[thread_id] = rec
        return rec

    def get(self, thread_id: str) -> ThreadRecord | None:
        return self._threads.get(thread_id)

    def list_all(self) -> list[ThreadRecord]:
        return sorted(self._threads.values(), key=lambda r: r.created_at, reverse=True)

    def update_status(
        self,
        thread_id: str,
        status: str,
        *,
        error_message: str | None = None,
    ) -> None:
        rec = self._threads[thread_id]
        self._threads[thread_id] = ThreadRecord(
            thread_id=rec.thread_id,
            title=rec.title,
            status=str(status),
            created_at=rec.created_at,
            updated_at=datetime.now(timezone.utc),
            error_message=error_message,
            last_trace_id=rec.last_trace_id,
            audit_sampled=rec.audit_sampled,
            audit_review_valid=rec.audit_review_valid,
            audit_reviewed_at=rec.audit_reviewed_at,
        )

    def set_last_trace_id(self, thread_id: str, trace_id: str) -> None:
        rec = self._threads[thread_id]
        self._threads[thread_id] = ThreadRecord(
            thread_id=rec.thread_id,
            title=rec.title,
            status=rec.status,
            created_at=rec.created_at,
            updated_at=datetime.now(timezone.utc),
            error_message=rec.error_message,
            last_trace_id=trace_id,
            audit_sampled=rec.audit_sampled,
            audit_review_valid=rec.audit_review_valid,
            audit_reviewed_at=rec.audit_reviewed_at,
        )

    def mark_audit_sampled(self, thread_id: str) -> None:
        rec = self._threads[thread_id]
        self._threads[thread_id] = ThreadRecord(
            thread_id=rec.thread_id,
            title=rec.title,
            status=rec.status,
            created_at=rec.created_at,
            updated_at=datetime.now(timezone.utc),
            error_message=rec.error_message,
            last_trace_id=rec.last_trace_id,
            audit_sampled=True,
            audit_review_valid=rec.audit_review_valid,
            audit_reviewed_at=rec.audit_reviewed_at,
        )

    def record_audit_review(self, thread_id: str, *, valid: bool) -> ThreadRecord:
        rec = self._threads.get(thread_id)
        if rec is None:
            raise ThreadNotFoundError(thread_id)
        now = datetime.now(timezone.utc)
        updated = ThreadRecord(
            thread_id=rec.thread_id,
            title=rec.title,
            status=rec.status,
            created_at=rec.created_at,
            updated_at=now,
            error_message=rec.error_message,
            last_trace_id=rec.last_trace_id,
            audit_sampled=True,
            audit_review_valid=valid,
            audit_reviewed_at=now,
        )
        self._threads[thread_id] = updated
        return updated

    def delete(self, thread_id: str) -> bool:
        self.events.append(f"repo.delete:{thread_id}")
        return self._threads.pop(thread_id, None) is not None

    def lock_for_transition(
        self,
        thread_id: str,
        *,
        allowed_statuses: Collection[str],
        next_status: str,
    ) -> ThreadRecord:
        rec = self._threads.get(thread_id)
        if rec is None:
            raise ThreadNotFoundError(thread_id)
        if rec.status not in {str(s) for s in allowed_statuses}:
            raise InvalidTransitionError(
                f"Cannot transition thread '{thread_id}' from '{rec.status}' to '{next_status}'"
            )
        self.update_status(thread_id, next_status, error_message=None)
        return self._threads[thread_id]


def make_fake_graph_deps(
    *,
    po: PurchaseOrder | None = None,
    include_po: bool = True,
    allow_lock: bool = True,
    extracted: ExtractedInvoice | Sequence[ExtractedInvoice] | None = None,
    audit: AuditResult | None = None,
    extractor_fail: Exception | None = None,
    auditor_fail: Exception | None = None,
    max_extraction_retries: int = 2,
) -> tuple[GraphDeps, FakePaymentLock]:
    default_po = po or PurchaseOrder(
        po_number="PO-9002",
        vendor_id="VEND-101",
        max_amount=8000.0,
        status="OPEN",
    )
    po_records = {default_po.po_number: default_po} if include_po else {}
    lock = FakePaymentLock(allow=allow_lock)
    default_extracted = ExtractedInvoice(
        vendor_id="VEND-101",
        po_number="PO-9002",
        line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
        total=3500.0,
    )
    deps = GraphDeps(
        extractor=FakeExtractor(
            extracted if extracted is not None else default_extracted,
            fail_with=extractor_fail,
        ),
        auditor=FakeAuditor(audit, fail_with=auditor_fail),
        po_repo=FakePORepo(po_records),
        contract_search=FakeContractSearch(),
        payment_lock=lock,
        max_extraction_retries=max_extraction_retries,
    )
    return deps, lock


def make_valid_state() -> InvoiceState:
    return {
        "thread_id": "t-1",
        "run_id": "r-1",
        "raw_invoice_text": "sample",
        "extracted_data": {
            "vendor_id": "VEND-101",
            "po_number": "PO-9002",
            "line_items": [{"description": "Cloud Server Racks", "quantity": 10, "unit_price": 350.0}],
            "total": 3500.0,
        },
        "po_record": {
            "po_number": "PO-9002",
            "vendor_id": "VEND-101",
            "max_amount": 8000.0,
            "status": "OPEN",
        },
        "audit_result": {"contract_compliant": True, "discrepancies": []},
        "risk_result": {"risk_score": 12, "flags": []},
    }
