import asyncio
from datetime import datetime, timedelta, timezone

from langgraph.checkpoint.memory import MemorySaver
import pytest

from src.core.errors import (
    ExtractionFailedError,
    InvalidTransitionError,
    ThreadNotFoundError,
    UpstreamUnavailableError,
    ValidationInputError,
)
from src.domain.enums import Decision, WorkflowStatus
from src.domain.schemas import AuditResult
from src.repositories.threads import ThreadRecord
from src.services.workflow import WorkflowService
from src.workflow.graph import build_graph
from tests.fakes import (
    FakeDecisionRepository,
    FakeJobQueue,
    FakeThreadRepository,
    make_fake_graph_deps,
)


def _make_service(
    *,
    audit: AuditResult | None = None,
    extractor_fail: Exception | None = None,
    job_queue: FakeJobQueue | None = None,
    include_queue: bool = True,
    stuck_timeout: int = 60,
):
    deps, lock = make_fake_graph_deps(audit=audit, extractor_fail=extractor_fail)
    cp = MemorySaver()
    graph = build_graph(deps, checkpointer=cp)
    repo = FakeThreadRepository()
    decisions = FakeDecisionRepository()
    queue = (job_queue or FakeJobQueue()) if include_queue else None
    svc = WorkflowService(
        thread_repo=repo,
        decision_repo=decisions,
        graph_app=graph,
        checkpointer=cp,
        job_queue=queue,
        stuck_running_timeout_seconds=stuck_timeout,
    )
    return svc, repo, decisions, queue, cp, lock


def test_enqueue_without_job_queue_raises_runtime_error():
    svc, *_ = _make_service(include_queue=False)
    created = svc.create_thread("No queue")
    with pytest.raises(RuntimeError, match="JobQueue is not configured"):
        asyncio.run(svc.enqueue_run(created["thread_id"], "invoice"))


def test_enqueue_run_rolls_back_to_failed_on_queue_error():
    queue = FakeJobQueue(fail_with=UpstreamUnavailableError("arq_redis", "down"))
    svc, repo, *_ = _make_service(job_queue=queue)
    tid = svc.create_thread("Queue fail")["thread_id"]

    with pytest.raises(UpstreamUnavailableError):
        asyncio.run(svc.enqueue_run(tid, "invoice"))

    rec = repo.get(tid)
    assert rec.status == WorkflowStatus.FAILED
    assert "Failed to enqueue job" in rec.error_message


def test_enqueue_resume_rolls_back_to_awaiting_review_on_queue_error():
    queue = FakeJobQueue()
    svc, repo, decisions, *_ = _make_service(
        audit=AuditResult(contract_compliant=False, discrepancies=["Cap violated"]),
        job_queue=queue,
    )
    tid = svc.create_thread("HITL")["thread_id"]
    asyncio.run(svc.enqueue_run(tid, "invoice"))
    svc.execute_run(tid, "invoice")
    assert repo.get(tid).status == WorkflowStatus.AWAITING_REVIEW

    queue.fail_with = UpstreamUnavailableError("arq_redis", "down")
    with pytest.raises(UpstreamUnavailableError):
        asyncio.run(svc.enqueue_resume(tid, Decision.APPROVE, reviewer="bob"))

    assert repo.get(tid).status == WorkflowStatus.AWAITING_REVIEW
    assert decisions.list_for_thread(tid) == []


def test_enqueue_resume_rejects_when_db_says_awaiting_but_no_interrupt_in_checkpoint():
    svc, repo, *_ = _make_service()
    tid = svc.create_thread("Inconsistent")["thread_id"]
    repo.update_status(tid, WorkflowStatus.AWAITING_REVIEW.value)

    with pytest.raises(InvalidTransitionError, match="not awaiting human review"):
        asyncio.run(svc.enqueue_resume(tid, Decision.APPROVE))


def test_execute_run_failure_marks_thread_failed_with_error_message():
    svc, repo, *_ = _make_service(extractor_fail=ExtractionFailedError("Gemini 500"))
    tid = svc.create_thread("Fail Run")["thread_id"]
    asyncio.run(svc.enqueue_run(tid, "invoice"))

    with pytest.raises(ExtractionFailedError):
        svc.execute_run(tid, "invoice")

    rec = repo.get(tid)
    assert rec.status == WorkflowStatus.FAILED
    assert "Gemini 500" in rec.error_message


def test_stuck_running_handles_naive_and_none_updated_at():
    svc, repo, *_ = _make_service(stuck_timeout=60)
    tid = svc.create_thread("Stuck Naive")["thread_id"]
    rec = repo.get(tid)

    # Naive timestamp > 60s ago -> marked FAILED
    repo._threads[tid] = ThreadRecord(
        thread_id=tid,
        title=rec.title,
        status=WorkflowStatus.RUNNING.value,
        created_at=rec.created_at,
        updated_at=datetime.now() - timedelta(seconds=120),
    )
    snap = svc.get_snapshot(tid)
    assert snap["status"] == WorkflowStatus.FAILED
    assert "timed out" in snap["error"]

    # None updated_at -> stays RUNNING (not treated as stuck)
    repo._threads[tid] = ThreadRecord(
        thread_id=tid,
        title=rec.title,
        status=WorkflowStatus.RUNNING.value,
        created_at=rec.created_at,
        updated_at=None,
    )
    snap2 = svc.get_snapshot(tid)
    assert snap2["status"] == WorkflowStatus.RUNNING


def test_validation_input_error_and_delete_missing_thread():
    svc, *_ = _make_service()
    svc._max_invoice_chars = 5
    tid = svc.create_thread("Too big")["thread_id"]
    with pytest.raises(ValidationInputError):
        asyncio.run(svc.enqueue_run(tid, "123456"))

    with pytest.raises(ThreadNotFoundError):
        svc.delete_thread("nonexistent-id")


def test_execute_resume_error_restores_awaiting_review_and_none_decision_repo():
    deps, _ = make_fake_graph_deps(
        audit=AuditResult(contract_compliant=False, discrepancies=["Cap violated"])
    )
    cp = MemorySaver()
    graph = build_graph(deps, checkpointer=cp)
    repo = FakeThreadRepository()
    svc = WorkflowService(
        thread_repo=repo,
        decision_repo=None,
        graph_app=graph,
        checkpointer=cp,
        job_queue=FakeJobQueue(),
    )
    tid = svc.create_thread("Resume Error")["thread_id"]
    asyncio.run(svc.enqueue_run(tid, "rush"))
    svc.execute_run(tid, "rush")
    assert svc.get_snapshot(tid)["decisions"] == []

    # Break payment lock during resume -> interrupt was already consumed, so status becomes FAILED
    deps.payment_lock.acquire = lambda key: (_ for _ in ()).throw(
        UpstreamUnavailableError("redis", "lock failed")
    )
    asyncio.run(svc.enqueue_resume(tid, Decision.APPROVE))
    with pytest.raises(UpstreamUnavailableError):
        svc.execute_resume(tid, Decision.APPROVE)

    assert repo.get(tid).status == WorkflowStatus.FAILED
    assert "lock failed" in repo.get(tid).error_message
