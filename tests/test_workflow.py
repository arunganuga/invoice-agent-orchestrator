from collections.abc import Collection
from datetime import datetime, timedelta, timezone
import logging
import os
import unittest
from unittest.mock import MagicMock, patch

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
os.environ.setdefault("DATABASE_URL", "postgresql://user:pass@localhost:5432/test")

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.api.app import app as api_app
from src.api.deps import get_container
from src.core.config import Settings, load_settings
from src.core.container import AppContainer
from src.core.errors import (
    ExtractionFailedError,
    InvalidTransitionError,
    ThreadNotFoundError,
    UpstreamUnavailableError,
)
from src.core.observability import RequestIdLogFilter, reset_request_id, set_request_id
from src.domain.enums import Decision, WorkflowStatus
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
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem, PurchaseOrder
from src.repositories.decisions import DecisionRecord
from src.repositories.threads import ThreadRecord
from src.services import WorkflowService
from src.workflow.graph import (
    GraphDeps,
    build_graph,
    route_after_extract,
    route_after_human_review,
    route_after_validation,
)
from src.workflow.nodes import pay_node, validate_node
from src.workflow.prompts import EXTRACTION_RETRY_HINT, build_extraction_messages
from src.workflow.state import ExtractedInvoiceDict, InvoiceState, new_invoice_state


class FakeExtractor:
    def __init__(self, result: ExtractedInvoice) -> None:
        self.result = result
        self.calls: list[tuple[str, int]] = []

    def extract(self, raw_text: str, attempt: int) -> ExtractedInvoice:
        self.calls.append((raw_text, attempt))
        return self.result


class FakeAuditor:
    def __init__(self, result: AuditResult) -> None:
        self.result = result
        self.calls: list[tuple[ExtractedInvoiceDict, list[str]]] = []

    def audit(
        self,
        invoice: ExtractedInvoiceDict,
        clauses: list[str],
    ) -> AuditResult:
        self.calls.append((invoice, clauses))
        return self.result


class FakePORepo:
    def __init__(self, records: dict[str, PurchaseOrder] | None = None) -> None:
        self._records = records or {}

    def get(self, po_number: str | None) -> PurchaseOrder | None:
        return self._records.get(po_number) if po_number else None


class FakeContractSearch:
    def __init__(self, clauses: list[str] | None = None) -> None:
        self._clauses = clauses or ["Standard pricing is $350.00/unit."]

    def search(self, vendor_id: str, query: str, top_k: int) -> list[str]:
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
    ) -> DecisionRecord:
        rec = DecisionRecord(
            id=len(self._records) + 1,
            thread_id=thread_id,
            decision=decision.value,
            reviewer=reviewer,
            comment=comment,
            decided_at=datetime.now(timezone.utc),
        )
        self._records.append(rec)
        return rec

    def list_for_thread(self, thread_id: str) -> list[DecisionRecord]:
        return [r for r in reversed(self._records) if r.thread_id == thread_id]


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
        )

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
    allow_lock: bool = True,
    extracted: ExtractedInvoice | None = None,
    audit: AuditResult | None = None,
) -> tuple[GraphDeps, FakePaymentLock]:
    default_po = po or PurchaseOrder(
        po_number="PO-9002",
        vendor_id="VEND-101",
        max_amount=8000.0,
        status="OPEN",
    )
    lock = FakePaymentLock(allow=allow_lock)
    deps = GraphDeps(
        extractor=FakeExtractor(
            extracted
            or ExtractedInvoice(
                vendor_id="VEND-101",
                po_number="PO-9002",
                line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
                total=3500.0,
            )
        ),
        auditor=FakeAuditor(audit or AuditResult(contract_compliant=True, discrepancies=[])),
        po_repo=FakePORepo({default_po.po_number: default_po}),
        contract_search=FakeContractSearch(),
        payment_lock=lock,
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


class TestRules(unittest.TestCase):
    def setUp(self):
        self.ctx = ValidationContext(
            auto_approve_max_risk_score=20,
            auto_approve_max_total=10000.0,
            line_item_sum_tolerance=0.01,
        )

    def test_po_present(self):
        rule = PoPresent()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)
        state = make_valid_state()
        state["extracted_data"]["po_number"] = None
        res = rule.evaluate(state, self.ctx)
        self.assertFalse(res.passed)
        self.assertIn("PO number missing", res.reason)

    def test_po_exists_and_open(self):
        rule = PoExistsAndOpen()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)

        missing = make_valid_state()
        missing["po_record"] = None
        res_missing = rule.evaluate(missing, self.ctx)
        self.assertFalse(res_missing.passed)
        self.assertIn("not found", res_missing.reason)

        closed = make_valid_state()
        closed["po_record"]["status"] = "CLOSED"
        res_closed = rule.evaluate(closed, self.ctx)
        self.assertFalse(res_closed.passed)
        self.assertIn("not OPEN", res_closed.reason)

    def test_po_vendor_matches_invoice(self):
        rule = PoVendorMatchesInvoice()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)

        mismatch = make_valid_state()
        mismatch["extracted_data"]["vendor_id"] = "VEND-999"
        res = rule.evaluate(mismatch, self.ctx)
        self.assertFalse(res.passed)
        self.assertIn("Vendor mismatch", res.reason)

    def test_total_within_po_max_amount(self):
        rule = TotalWithinPoMaxAmount()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)

        over = make_valid_state()
        over["extracted_data"]["total"] = 8500.0
        res = rule.evaluate(over, self.ctx)
        self.assertFalse(res.passed)
        self.assertIn("exceeds PO", res.reason)

    def test_line_items_sum_to_total(self):
        rule = LineItemsSumToTotal()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)

        within_tolerance = make_valid_state()
        within_tolerance["extracted_data"]["total"] = 3500.005
        self.assertTrue(rule.evaluate(within_tolerance, self.ctx).passed)

        mismatch = make_valid_state()
        mismatch["extracted_data"]["total"] = 4000.0
        res = rule.evaluate(mismatch, self.ctx)
        self.assertFalse(res.passed)
        self.assertIn("does not match invoice total", res.reason)

    def test_total_below_auto_approve_limit(self):
        rule = TotalBelowAutoApproveLimit()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)

        high = make_valid_state()
        high["extracted_data"]["total"] = 10000.0
        res = rule.evaluate(high, self.ctx)
        self.assertFalse(res.passed)
        self.assertIn("auto-approve limit", res.reason)

    def test_contract_compliant(self):
        rule = ContractCompliant()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)

        bad = make_valid_state()
        bad["audit_result"] = {"contract_compliant": False, "discrepancies": ["Cap exceeded"]}
        res = rule.evaluate(bad, self.ctx)
        self.assertFalse(res.passed)
        self.assertEqual(res.reason, "Cap exceeded")

    def test_risk_below_threshold(self):
        rule = RiskBelowThreshold()
        self.assertTrue(rule.evaluate(make_valid_state(), self.ctx).passed)

        risky = make_valid_state()
        risky["risk_result"] = {"risk_score": 25, "flags": ["high_velocity"]}
        res = rule.evaluate(risky, self.ctx)
        self.assertFalse(res.passed)
        self.assertIn("Risk score (25)", res.reason)

    def test_custom_rule_extensibility(self):
        class BlockedVendorRule:
            name = "blocked_vendor"

            def evaluate(self, state: InvoiceState, ctx: ValidationContext) -> RuleResult:
                if (state.get("extracted_data") or {}).get("vendor_id") == "VEND-101":
                    return RuleResult(False, "Vendor VEND-101 is temporarily on hold")
                return RuleResult(True)

        out = validate_node(
            make_valid_state(),
            rules=(*DEFAULT_RULES, BlockedVendorRule()),
            ctx=self.ctx,
        )
        self.assertEqual(out["status"], WorkflowStatus.ESCALATE)
        self.assertEqual(out["validation_errors"], ["Vendor VEND-101 is temporarily on hold"])


class TestPrompts(unittest.TestCase):
    def test_extraction_messages_add_retry_hint_only_after_first_attempt(self):
        first = build_extraction_messages("raw invoice", attempt=1)
        second = build_extraction_messages("raw invoice", attempt=2)
        self.assertNotIn(EXTRACTION_RETRY_HINT, first[0][1])
        self.assertIn(EXTRACTION_RETRY_HINT, second[0][1])
        self.assertIn("<raw_invoice>", first[1][1])


class TestRouters(unittest.TestCase):
    def test_route_after_extract(self):
        self.assertEqual(
            route_after_extract({"extracted_data": {"po_number": "PO-1"}, "retry_count": 1}),
            ["audit", "risk"],
        )
        self.assertEqual(
            route_after_extract({"extracted_data": {"po_number": None}, "retry_count": 1}, max_retries=2),
            ["extract"],
        )
        self.assertEqual(
            route_after_extract({"extracted_data": {"po_number": None}, "retry_count": 2}, max_retries=2),
            "validate",
        )

    def test_route_after_validation(self):
        self.assertEqual(route_after_validation({"status": WorkflowStatus.APPROVED}), "pay")
        self.assertEqual(route_after_validation({"status": WorkflowStatus.ESCALATE}), "escalate")

    def test_route_after_human_review(self):
        self.assertEqual(route_after_human_review({"status": WorkflowStatus.HUMAN_APPROVED}), "pay")
        self.assertEqual(route_after_human_review({"status": WorkflowStatus.REJECTED}), "end")


class TestNodesAndGraph(unittest.TestCase):
    def test_validate_node_handles_missing_extracted_data(self):
        out = validate_node(
            {"run_id": "r1", "extracted_data": None, "audit_result": None},
            ctx=ValidationContext(auto_approve_max_risk_score=20, auto_approve_max_total=10000.0),
        )
        self.assertEqual(out["status"], WorkflowStatus.ESCALATE)
        self.assertEqual(len(out["validation_errors"]), 1)

    def test_validate_node_approves_valid_invoice(self):
        out = validate_node(
            make_valid_state(),
            ctx=ValidationContext(auto_approve_max_risk_score=20, auto_approve_max_total=10000.0),
        )
        self.assertEqual(out["status"], WorkflowStatus.APPROVED)
        self.assertEqual(out["validation_errors"], [])

    def test_validate_node_collects_all_failure_reasons(self):
        state = make_valid_state()
        state["extracted_data"]["vendor_id"] = "VEND-OTHER"
        state["extracted_data"]["total"] = 9000.0  # exceeds PO max 8000 AND disagrees with line items 3500
        state["audit_result"] = {"contract_compliant": False, "discrepancies": ["Unauthorized rush fee"]}

        out = validate_node(state)
        self.assertEqual(out["status"], WorkflowStatus.ESCALATE)
        self.assertEqual(len(out["validation_errors"]), 4)
        self.assertIn("Vendor mismatch", out["escalation_reason"])
        self.assertIn("exceeds PO", out["escalation_reason"])
        self.assertIn("does not match invoice total", out["escalation_reason"])
        self.assertIn("Unauthorized rush fee", out["escalation_reason"])

    def test_pay_node_blocks_duplicate(self):
        lock = FakePaymentLock(allow=False)
        state = {
            "thread_id": "t-dup",
            "run_id": "dup-1",
            "extracted_data": {"vendor_id": "VEND-101", "total": 100.0},
        }
        out = pay_node(state, payment_lock=lock)
        self.assertEqual(out["status"], WorkflowStatus.DUPLICATE_BLOCKED)

    def test_graph_auto_approve_flow(self):
        deps, lock = make_fake_graph_deps()
        graph = build_graph(deps, checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "t-auto"}}
        initial = new_invoice_state("t-auto", "Invoice for VEND-101 PO-9002 $3500")
        self.assertEqual(initial["thread_id"], "t-auto")
        self.assertNotEqual(initial["run_id"], initial["thread_id"])
        result = graph.invoke(initial, config=config)
        self.assertEqual(result["status"], WorkflowStatus.PAID)
        self.assertEqual(result["po_record"]["po_number"], "PO-9002")
        self.assertIn("t-auto", lock.locked_keys)

    def test_graph_escalates_on_deterministic_po_overrun_even_when_contract_compliant(self):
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
        self.assertTrue(bool(snap.next))
        discrepancies = snap.tasks[0].interrupts[0].value["discrepancies"]
        self.assertEqual(len(discrepancies), 1)
        self.assertIn("exceeds PO 'PO-8841'", discrepancies[0])

    def test_graph_escalate_interrupt_and_resume(self):
        deps, lock = make_fake_graph_deps(
            audit=AuditResult(contract_compliant=False, discrepancies=["Rush surcharge exceeds $500 cap"])
        )
        graph = build_graph(deps, checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "t-hitl"}}
        graph.invoke(
            new_invoice_state("t-hitl", "Invoice with rush surcharge"),
            config=config,
        )
        snap = graph.get_state(config)
        self.assertTrue(bool(snap.next))
        self.assertEqual(snap.tasks[0].interrupts[0].value["discrepancies"], ["Rush surcharge exceeds $500 cap"])

        resumed = graph.invoke(Command(resume=Decision.APPROVE.value), config=config)
        self.assertEqual(resumed["status"], WorkflowStatus.PAID)
        self.assertIn("t-hitl", lock.locked_keys)


class TestApiEndpoints(unittest.TestCase):
    def _build_client(self, *, audit: AuditResult | None = None):
        self.settings = Settings(database_url="postgresql://user:pass@localhost:5432/test")
        deps, _ = make_fake_graph_deps(audit=audit)
        self.checkpointer = MemorySaver()
        self.graph_app = build_graph(deps, checkpointer=self.checkpointer)
        self.thread_repo = FakeThreadRepository()
        self.decision_repo = FakeDecisionRepository()
        self.job_queue = FakeJobQueue()
        self.service = WorkflowService(
            thread_repo=self.thread_repo,
            decision_repo=self.decision_repo,
            graph_app=self.graph_app,
            checkpointer=self.checkpointer,
            job_queue=self.job_queue,
            thread_id_bytes=self.settings.thread_id_bytes,
            max_invoice_chars=self.settings.max_invoice_chars,
            stuck_running_timeout_seconds=60,
        )

        cursor = MagicMock()
        cursor.fetchone.return_value = {"ok": 1}
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        db_pool = MagicMock()
        db_pool.connection.return_value.__enter__.return_value = conn

        redis_client = MagicMock()
        redis_client.ping.return_value = True

        self.container = AppContainer(
            settings=self.settings,
            db_pool=db_pool,
            redis=redis_client,
            checkpointer=self.checkpointer,
            graph_deps=deps,
            graph_app=self.graph_app,
            thread_repo=self.thread_repo,
            decision_repo=self.decision_repo,
            workflow_service=self.service,
        )
        api_app.dependency_overrides[get_container] = lambda: self.container
        return TestClient(api_app, raise_server_exceptions=False)

    def setUp(self):
        self.client = self._build_client()

    def tearDown(self):
        api_app.dependency_overrides.clear()

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})

    def test_ready_ok(self):
        r = self.client.get("/ready")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ready")

    def test_get_missing_thread_returns_404(self):
        r = self.client.get("/threads/does-not-exist")
        self.assertEqual(r.status_code, 404)

    def test_resume_invalid_decision_returns_422(self):
        r = self.client.post("/threads/t-1/resume", json={"decision": "maybe"})
        self.assertEqual(r.status_code, 422)

    def test_run_exceeding_max_invoice_chars_returns_422(self):
        self.service._max_invoice_chars = 10
        created = self.client.post("/threads", json={"title": "Test"}).json()
        r = self.client.post(f"/threads/{created['thread_id']}/run", json={"raw_invoice_text": "x" * 11})
        self.assertEqual(r.status_code, 422)

    def test_run_returns_202_enqueues_job_and_duplicate_returns_409(self):
        created = self.client.post("/threads", json={"title": "Auto Pay"}).json()
        tid = created["thread_id"]

        first = self.client.post(
            f"/threads/{tid}/run",
            json={"raw_invoice_text": "valid invoice"},
            headers={"X-Request-ID": "req-abc-123"},
        )
        self.assertEqual(first.status_code, 202)
        self.assertEqual(first.headers["x-request-id"], "req-abc-123")
        body = first.json()
        self.assertEqual(body["status"], WorkflowStatus.RUNNING)
        self.assertEqual(body["active_nodes"], ["extract"])
        self.assertEqual(self.job_queue.enqueued, [("run", tid, "valid invoice", "req-abc-123")])

        # Duplicate while RUNNING -> 409
        while_running = self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "valid invoice"})
        self.assertEqual(while_running.status_code, 409)

        # Simulate worker execution completing to PAID
        self.service.execute_run(tid, "valid invoice")
        snap = self.client.get(f"/threads/{tid}")
        self.assertEqual(snap.status_code, 200)
        self.assertEqual(snap.json()["status"], WorkflowStatus.PAID)

        # Duplicate after PAID -> 409
        after_paid = self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "valid invoice"})
        self.assertEqual(after_paid.status_code, 409)

    def test_async_escalate_and_resume_flow(self):
        client = self._build_client(
            audit=AuditResult(contract_compliant=False, discrepancies=["Rush cap exceeded"])
        )
        tid = client.post("/threads", json={"title": "HITL"}).json()["thread_id"]

        enqueued = client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "rush invoice"})
        self.assertEqual(enqueued.status_code, 202)

        # Worker pauses at interrupt -> AWAITING_REVIEW
        self.service.execute_run(tid, "rush invoice")
        waiting = client.get(f"/threads/{tid}").json()
        self.assertEqual(waiting["status"], WorkflowStatus.AWAITING_REVIEW)
        self.assertEqual(waiting["interrupt"]["discrepancies"], ["Rush cap exceeded"])

        # Enqueue resume with reviewer + comment audit trail -> 202
        resumed_resp = client.post(
            f"/threads/{tid}/resume",
            json={
                "decision": "approve",
                "reviewer": "alice@acme.com",
                "comment": "Pre-approved rush shipment via email",
            },
        )
        self.assertEqual(resumed_resp.status_code, 202)
        self.assertEqual(resumed_resp.json()["status"], WorkflowStatus.RUNNING)
        self.assertEqual(self.job_queue.enqueued[-1][:3], ("resume", tid, "approve"))

        # Worker finishes resume -> PAID & decision audit trail visible
        self.service.execute_resume(tid, Decision.APPROVE)
        done = client.get(f"/threads/{tid}").json()
        self.assertEqual(done["status"], WorkflowStatus.PAID)
        self.assertEqual(len(done["decisions"]), 1)
        self.assertEqual(done["decisions"][0]["decision"], "approve")
        self.assertEqual(done["decisions"][0]["reviewer"], "alice@acme.com")
        self.assertEqual(done["decisions"][0]["comment"], "Pre-approved rush shipment via email")

    def test_thread_id_is_128_bit_and_raw_invoice_text_omitted_by_default(self):
        created = self.client.post("/threads", json={"title": "Shaping"}).json()
        tid = created["thread_id"]
        # "thread-" (7) + 32 hex chars (16 bytes = 128 bits)
        self.assertEqual(len(tid), 39)

        self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "SECRET INVOICE TEXT"})
        self.service.execute_run(tid, "SECRET INVOICE TEXT")

        default_snap = self.client.get(f"/threads/{tid}").json()
        self.assertTrue(default_snap["has_invoice"])
        self.assertNotIn("raw_invoice_text", default_snap["state"])

        raw_snap = self.client.get(f"/threads/{tid}?include_raw=true").json()
        self.assertEqual(raw_snap["state"]["raw_invoice_text"], "SECRET INVOICE TEXT")

    def test_error_handlers_return_structured_payload_and_request_id(self):
        r404 = self.client.get("/threads/missing", headers={"X-Request-ID": "corr-404"})
        self.assertEqual(r404.status_code, 404)
        self.assertEqual(r404.headers["x-request-id"], "corr-404")
        self.assertEqual(r404.json()["error_code"], "THREAD_NOT_FOUND")
        self.assertEqual(r404.json()["request_id"], "corr-404")

        # 503 when job queue reports upstream unavailable
        tid = self.client.post("/threads", json={"title": "Queue Down"}).json()["thread_id"]
        self.job_queue.fail_with = UpstreamUnavailableError("arq_redis", "connection refused")
        r503 = self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "invoice"})
        self.assertEqual(r503.status_code, 503)
        self.assertEqual(r503.json()["error_code"], "UPSTREAM_UNAVAILABLE")

        # 502 on ExtractionFailedError
        self.job_queue.fail_with = ExtractionFailedError("Gemini malformed output")
        r502 = self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "invoice"})
        self.assertEqual(r502.status_code, 502)
        self.assertEqual(r502.json()["error_code"], "EXTRACTION_FAILED")

    def test_metrics_endpoint_exposes_prometheus_counters(self):
        r = self.client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/plain", r.headers["content-type"])
        self.assertIn("invoice_workflow_runs_total", r.text)
        self.assertIn("invoice_workflow_duration_seconds", r.text)
        self.assertIn("invoice_workflow_escalations_total", r.text)

    def test_request_id_log_filter_attaches_contextvar(self):
        log_filter = RequestIdLogFilter()
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        token = set_request_id("req-log-xyz")
        try:
            self.assertTrue(log_filter.filter(record))
            self.assertEqual(record.request_id, "req-log-xyz")
        finally:
            reset_request_id(token)

    def test_stuck_running_thread_is_marked_failed_on_poll(self):
        tid = self.client.post("/threads", json={"title": "Stuck"}).json()["thread_id"]
        self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "valid invoice"})
        stale = self.thread_repo.get(tid)
        self.thread_repo._threads[tid] = ThreadRecord(
            thread_id=stale.thread_id,
            title=stale.title,
            status=WorkflowStatus.RUNNING.value,
            created_at=stale.created_at,
            updated_at=datetime.now(timezone.utc) - timedelta(seconds=120),
        )

        snap = self.client.get(f"/threads/{tid}")
        self.assertEqual(snap.status_code, 200)
        self.assertEqual(snap.json()["status"], WorkflowStatus.FAILED)
        self.assertIn("timed out", snap.json()["error"])

        # Retry after FAILED is allowed -> 202
        retry = self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "retry invoice"})
        self.assertEqual(retry.status_code, 202)

    def test_resume_on_non_waiting_thread_returns_409(self):
        created = self.client.post("/threads", json={"title": "Fresh"}).json()
        r = self.client.post(f"/threads/{created['thread_id']}/resume", json={"decision": "approve"})
        self.assertEqual(r.status_code, 409)

    def test_delete_thread_deletes_checkpoint_before_row(self):
        created = self.client.post("/threads", json={"title": "To Delete"}).json()
        tid = created["thread_id"]
        orig_delete = self.checkpointer.delete_thread

        def tracked_delete(thread_id: str):
            self.thread_repo.events.append(f"checkpoint.delete:{thread_id}")
            orig_delete(thread_id)

        self.checkpointer.delete_thread = tracked_delete
        r = self.client.delete(f"/threads/{tid}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            self.thread_repo.events,
            [f"checkpoint.delete:{tid}", f"repo.delete:{tid}"],
        )

    def test_snapshot_reconciles_stale_db_status_from_checkpoint(self):
        created = self.client.post("/threads", json={"title": "Reconcile"}).json()
        tid = created["thread_id"]
        self.client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "valid invoice"})
        self.service.execute_run(tid, "valid invoice")
        # Simulate stale DB status after crash between checkpoint write and DB update
        self.thread_repo.update_status(tid, WorkflowStatus.NEW.value)

        snap = self.client.get(f"/threads/{tid}")
        self.assertEqual(snap.status_code, 200)
        self.assertEqual(snap.json()["status"], WorkflowStatus.PAID)
        self.assertEqual(self.thread_repo.get(tid).status, WorkflowStatus.PAID)


class TestSettings(unittest.TestCase):
    def test_parses_comma_separated_cors_and_env_types(self):
        env = {
            "DATABASE_URL": "postgresql://user:pass@localhost:5432/test",
            "CORS_ORIGINS": "http://localhost:5173, https://app.example.com",
            "LOG_LEVEL": "debug",
            "LLM_TIMEOUT_SECONDS": "30",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = load_settings()
        self.assertEqual(cfg.cors_origins, ["http://localhost:5173", "https://app.example.com"])
        self.assertEqual(cfg.log_level, "DEBUG")
        self.assertEqual(cfg.llm_timeout_seconds, 30)

    def test_invalid_int_env_raises_runtime_error(self):
        env = {
            "DATABASE_URL": "postgresql://user:pass@localhost:5432/test",
            "LLM_TIMEOUT_SECONDS": "not-a-number",
        }
        with patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                load_settings()


if __name__ == "__main__":
    unittest.main()
