from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
import pytest

from src.api.app import app as api_app
from src.api.deps import get_container
from src.core.config import Settings
from src.core.container import AppContainer
from src.core.errors import ExtractionFailedError, UpstreamUnavailableError
from src.domain.enums import Decision, WorkflowStatus
from src.domain.schemas import AuditResult
from src.repositories.threads import ThreadRecord
from src.services import WorkflowService
from src.workflow.graph import build_graph
from tests.fakes import (
    FakeDecisionRepository,
    FakeJobQueue,
    FakeThreadRepository,
    make_fake_graph_deps,
)


def _build_test_harness(*, audit: AuditResult | None = None, db_ok: bool = True, redis_ok: bool = True):
    settings = Settings(database_url="postgresql://user:pass@localhost:5432/test")
    deps, _ = make_fake_graph_deps(audit=audit)
    checkpointer = MemorySaver()
    graph_app = build_graph(deps, checkpointer=checkpointer)
    thread_repo = FakeThreadRepository()
    decision_repo = FakeDecisionRepository()
    job_queue = FakeJobQueue()
    service = WorkflowService(
        thread_repo=thread_repo,
        decision_repo=decision_repo,
        graph_app=graph_app,
        checkpointer=checkpointer,
        job_queue=job_queue,
        thread_id_bytes=settings.thread_id_bytes,
        max_invoice_chars=settings.max_invoice_chars,
        stuck_running_timeout_seconds=60,
    )

    cursor = MagicMock()
    if db_ok:
        cursor.fetchone.return_value = {"ok": 1}
    else:
        cursor.execute.side_effect = RuntimeError("pg unreachable")
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cursor
    db_pool = MagicMock()
    db_pool.connection.return_value.__enter__.return_value = conn

    redis_client = MagicMock()
    if redis_ok:
        redis_client.ping.return_value = True
    else:
        redis_client.ping.side_effect = RuntimeError("redis unreachable")

    container = AppContainer(
        settings=settings,
        db_pool=db_pool,
        redis=redis_client,
        checkpointer=checkpointer,
        graph_deps=deps,
        graph_app=graph_app,
        thread_repo=thread_repo,
        decision_repo=decision_repo,
        workflow_service=service,
    )
    api_app.dependency_overrides[get_container] = lambda: container
    client = TestClient(api_app, raise_server_exceptions=False)
    return client, service, thread_repo, decision_repo, job_queue, checkpointer


@pytest.fixture
def harness():
    h = _build_test_harness()
    yield h
    api_app.dependency_overrides.clear()


def test_health_and_request_id_generation(harness):
    client, *_ = harness
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    assert len(r.headers["x-request-id"]) == 32


def test_ready_ok_and_degraded_503():
    try:
        client, *_ = _build_test_harness(db_ok=True, redis_ok=True)
        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json() == {"status": "ready", "checks": {"postgres": True, "redis": True}}

        client_bad_db, *_ = _build_test_harness(db_ok=False, redis_ok=True)
        r_bad = client_bad_db.get("/ready")
        assert r_bad.status_code == 503
        assert r_bad.json()["detail"]["checks"] == {"postgres": False, "redis": True}

        client_bad_redis, *_ = _build_test_harness(db_ok=True, redis_ok=False)
        r_bad2 = client_bad_redis.get("/ready")
        assert r_bad2.status_code == 503
        assert r_bad2.json()["detail"]["checks"] == {"postgres": True, "redis": False}
    finally:
        api_app.dependency_overrides.clear()


def test_metrics_endpoint(harness):
    client, *_ = harness
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "text/plain" in r.headers["content-type"]
    assert "invoice_workflow_runs_total" in r.text
    assert "invoice_workflow_duration_seconds" in r.text
    assert "invoice_workflow_escalations_total" in r.text


def test_list_create_and_128_bit_thread_id(harness):
    client, *_ = harness
    created = client.post("/threads", json={"title": "Invoice A"}).json()
    tid = created["thread_id"]
    assert len(tid) == 39  # "thread-" + 32 hex chars

    listed = client.get("/threads")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["thread_id"] == tid


def test_run_returns_202_propagates_request_id_and_blocks_duplicates(harness):
    client, service, _, _, job_queue, _ = harness
    tid = client.post("/threads", json={"title": "Auto Pay"}).json()["thread_id"]

    first = client.post(
        f"/threads/{tid}/run",
        json={"raw_invoice_text": "SECRET INVOICE TEXT"},
        headers={"X-Request-ID": "req-abc-123"},
    )
    assert first.status_code == 202
    assert first.headers["x-request-id"] == "req-abc-123"
    assert first.json()["status"] == WorkflowStatus.RUNNING
    assert first.json()["active_nodes"] == ["extract"]
    assert job_queue.enqueued == [("run", tid, "SECRET INVOICE TEXT", "req-abc-123")]

    # Duplicate while RUNNING -> 409
    while_running = client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "dup"})
    assert while_running.status_code == 409
    assert while_running.json()["error_code"] == "INVALID_TRANSITION"

    # Worker finishes -> PAID; raw_invoice_text omitted by default, included on ?include_raw=true
    service.execute_run(tid, "SECRET INVOICE TEXT")
    default_snap = client.get(f"/threads/{tid}").json()
    assert default_snap["status"] == WorkflowStatus.PAID
    assert default_snap["has_invoice"] is True
    assert "raw_invoice_text" not in default_snap["state"]

    raw_snap = client.get(f"/threads/{tid}?include_raw=true").json()
    assert raw_snap["state"]["raw_invoice_text"] == "SECRET INVOICE TEXT"

    # Duplicate after PAID -> 409
    after_paid = client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "dup"})
    assert after_paid.status_code == 409


def test_async_hitl_resume_persists_decision_audit_trail():
    try:
        client, service, _, _, job_queue, _ = _build_test_harness(
            audit=AuditResult(contract_compliant=False, discrepancies=["Rush cap exceeded"])
        )
        tid = client.post("/threads", json={"title": "HITL"}).json()["thread_id"]
        assert client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "rush"}).status_code == 202
        service.execute_run(tid, "rush")

        waiting = client.get(f"/threads/{tid}").json()
        assert waiting["status"] == WorkflowStatus.AWAITING_REVIEW
        assert waiting["interrupt"]["discrepancies"] == ["Rush cap exceeded"]

        resumed = client.post(
            f"/threads/{tid}/resume",
            json={"decision": " APPROVE ", "reviewer": "  alice@acme.com  ", "comment": "   "},
        )
        assert resumed.status_code == 202
        assert job_queue.enqueued[-1][:3] == ("resume", tid, "approve")

        service.execute_resume(tid, Decision.APPROVE)
        done = client.get(f"/threads/{tid}").json()
        assert done["status"] == WorkflowStatus.PAID
        assert len(done["decisions"]) == 1
        assert done["decisions"][0]["reviewer"] == "alice@acme.com"
        assert done["decisions"][0]["comment"] is None
    finally:
        api_app.dependency_overrides.clear()


def test_validation_422_and_structured_error_handlers(harness):
    client, service, _, _, job_queue, _ = harness
    # Invalid decision -> 422
    assert client.post("/threads/t-1/resume", json={"decision": "maybe"}).status_code == 422

    # Missing thread -> 404
    r404 = client.get("/threads/missing", headers={"X-Request-ID": "corr-404"})
    assert r404.status_code == 404
    assert r404.json()["error_code"] == "THREAD_NOT_FOUND"
    assert r404.json()["request_id"] == "corr-404"

    # Invoice too large -> 422
    service._max_invoice_chars = 10
    tid = client.post("/threads", json={"title": "Test"}).json()["thread_id"]
    r422 = client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "x" * 11})
    assert r422.status_code == 422
    assert r422.json()["error_code"] == "VALIDATION_ERROR"
    service._max_invoice_chars = 50_000

    # Resume on non-waiting thread -> 409
    assert client.post(f"/threads/{tid}/resume", json={"decision": "approve"}).status_code == 409

    # Upstream unavailable -> 503
    job_queue.fail_with = UpstreamUnavailableError("arq_redis", "connection refused")
    r503 = client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "ok"})
    assert r503.status_code == 503
    assert r503.json()["error_code"] == "UPSTREAM_UNAVAILABLE"

    # Extraction failed -> 502
    job_queue.fail_with = ExtractionFailedError("Gemini malformed")
    r502 = client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "ok"})
    assert r502.status_code == 502
    assert r502.json()["error_code"] == "EXTRACTION_FAILED"

    # Unexpected exception -> 500 without leaking raw stack trace
    job_queue.fail_with = RuntimeError("secret db password")
    r500 = client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "ok"})
    assert r500.status_code == 500
    assert r500.json()["error_code"] == "INTERNAL_ERROR"
    assert "secret db password" not in r500.text


def test_delete_order_reconciliation_and_stuck_timeout(harness):
    client, service, thread_repo, _, _, checkpointer = harness
    tid = client.post("/threads", json={"title": "Lifecycle"}).json()["thread_id"]

    # Stuck RUNNING -> FAILED -> retryable
    client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "valid"})
    stale = thread_repo.get(tid)
    thread_repo._threads[tid] = ThreadRecord(
        thread_id=tid,
        title=stale.title,
        status=WorkflowStatus.RUNNING.value,
        created_at=stale.created_at,
        updated_at=datetime.now(timezone.utc) - timedelta(seconds=120),
    )
    assert client.get(f"/threads/{tid}").json()["status"] == WorkflowStatus.FAILED
    assert client.post(f"/threads/{tid}/run", json={"raw_invoice_text": "retry"}).status_code == 202
    service.execute_run(tid, "retry")

    # Reconcile stale DB status from checkpoint
    thread_repo.update_status(tid, WorkflowStatus.NEW.value)
    assert client.get(f"/threads/{tid}").json()["status"] == WorkflowStatus.PAID
    assert thread_repo.get(tid).status == WorkflowStatus.PAID

    # Delete removes checkpoint before DB row
    orig_delete = checkpointer.delete_thread

    def tracked_delete(thread_id: str):
        thread_repo.events.append(f"checkpoint.delete:{thread_id}")
        orig_delete(thread_id)

    checkpointer.delete_thread = tracked_delete
    assert client.delete(f"/threads/{tid}").status_code == 200
    assert thread_repo.events == [f"checkpoint.delete:{tid}", f"repo.delete:{tid}"]
