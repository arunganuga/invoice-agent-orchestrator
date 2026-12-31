import asyncio
from concurrent.futures import ThreadPoolExecutor

from arq import create_pool
from arq.connections import RedisSettings
import pytest

from src.adapters.arq_queue import ArqJobQueue, RESUME_INVOICE_JOB, RUN_INVOICE_JOB
from src.adapters.postgres_po import PostgresPurchaseOrderRepository
from src.adapters.redis_lock import RedisPaymentLock
from src.core.errors import InvalidTransitionError, ThreadNotFoundError
from src.domain.enums import Decision, OverrideReasonCode, WorkflowStatus
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem
from src.repositories.decisions import PostgresDecisionRepository
from src.repositories.threads import PostgresThreadRepository
from src.services.workflow import WorkflowService
from src.workflow.graph import GraphDeps, build_graph
from src.workflow.nodes import pay_node
from tests.fakes import FakeAuditor, FakeContractSearch, FakeExtractor, FakeJobQueue

pytestmark = pytest.mark.integration


def _make_integration_service(
    *,
    db_pool,
    checkpointer,
    redis_client,
    extracted: ExtractedInvoice,
    audit: AuditResult,
    job_queue=None,
) -> WorkflowService:
    deps = GraphDeps(
        extractor=FakeExtractor(extracted),
        auditor=FakeAuditor(audit),
        po_repo=PostgresPurchaseOrderRepository(db_pool),
        contract_search=FakeContractSearch(["Rush delivery surcharges are capped at $500."]),
        payment_lock=RedisPaymentLock(redis_client, ttl_seconds=3600),
    )
    graph = build_graph(deps=deps, checkpointer=checkpointer)
    return WorkflowService(
        thread_repo=PostgresThreadRepository(db_pool),
        decision_repo=PostgresDecisionRepository(db_pool),
        graph_app=graph,
        checkpointer=checkpointer,
        job_queue=job_queue or FakeJobQueue(),
    )


def test_full_auto_approve_flow_with_real_postgres_and_redis(db_pool, checkpointer, redis_client):
    service = _make_integration_service(
        db_pool=db_pool,
        checkpointer=checkpointer,
        redis_client=redis_client,
        extracted=ExtractedInvoice(
            vendor_id="VEND-101",
            po_number="PO-9002",
            line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
            total=3500.0,
        ),
        audit=AuditResult(contract_compliant=True, discrepancies=[]),
    )
    tid = service.create_thread("Integration Auto Pay")["thread_id"]
    asyncio.run(service.enqueue_run(tid, "Invoice PO-9002 $3500"))
    result = service.execute_run(tid, "Invoice PO-9002 $3500")

    assert result["status"] == WorkflowStatus.PAID
    assert result["state"]["po_record"]["po_number"] == "PO-9002"
    assert redis_client.get(f"payment:idempotency:{tid}") == b"LOCKED"

    # Verify persisted status in Postgres
    with db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM workflow_threads WHERE thread_id = %s", (tid,))
            assert cur.fetchone()["status"] == WorkflowStatus.PAID


def test_hitl_interrupt_resume_audit_and_delete_cleanup(db_pool, checkpointer, redis_client):
    service = _make_integration_service(
        db_pool=db_pool,
        checkpointer=checkpointer,
        redis_client=redis_client,
        extracted=ExtractedInvoice(
            vendor_id="VEND-101",
            po_number="PO-8841",  # max_amount=4000 -> 4500 exceeds PO max!
            line_items=[
                LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0),
                LineItem(description="Rush Delivery Surcharge", quantity=1, unit_price=1000.0),
            ],
            total=4500.0,
        ),
        audit=AuditResult(contract_compliant=False, discrepancies=["Rush surcharge exceeds $500 cap"]),
    )
    tid = service.create_thread("Integration HITL")["thread_id"]
    asyncio.run(service.enqueue_run(tid, "Invoice PO-8841 $4500"))
    paused = service.execute_run(tid, "Invoice PO-8841 $4500")

    assert paused["status"] == WorkflowStatus.AWAITING_REVIEW
    assert len(paused["interrupt"]["discrepancies"]) == 2  # PO overrun + contract cap

    asyncio.run(
        service.enqueue_resume(
            tid,
            Decision.APPROVE,
            reviewer="cfo@acme.com",
            comment="Approved emergency rack delivery",
        )
    )
    final = service.execute_resume(tid, Decision.APPROVE)
    assert final["status"] == WorkflowStatus.PAID
    assert len(final["decisions"]) == 1
    assert final["decisions"][0]["reviewer"] == "cfo@acme.com"
    assert final["decisions"][0]["comment"] == "Approved emergency rack delivery"

    # Delete removes checkpoints, workflow_threads, and cascades workflow_decisions
    service.delete_thread(tid)
    with db_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM workflow_threads WHERE thread_id = %s", (tid,))
            assert cur.fetchone()["n"] == 0
            cur.execute("SELECT COUNT(*) AS n FROM workflow_decisions WHERE thread_id = %s", (tid,))
            assert cur.fetchone()["n"] == 0
            cur.execute("SELECT COUNT(*) AS n FROM checkpoints WHERE thread_id = %s", (tid,))
            assert cur.fetchone()["n"] == 0


def test_concurrent_transitions_are_serialized_by_postgres_for_update(db_pool):
    repo = PostgresThreadRepository(db_pool)
    tid = "thread-race-test-0001"
    repo.delete(tid)
    repo.create(tid, "Race Condition Test", WorkflowStatus.AWAITING_REVIEW)

    def try_lock() -> str:
        try:
            repo.lock_for_transition(
                tid,
                allowed_statuses=(WorkflowStatus.AWAITING_REVIEW.value,),
                next_status=WorkflowStatus.RUNNING.value,
            )
            return "WON"
        except InvalidTransitionError:
            return "CONFLICT"

    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(try_lock)
        f2 = executor.submit(try_lock)
        outcomes = sorted([f1.result(), f2.result()])

    assert outcomes == ["CONFLICT", "WON"]
    assert any(r.thread_id == tid for r in repo.list_all())
    with pytest.raises(ThreadNotFoundError):
        repo.lock_for_transition("missing-thread", allowed_statuses=("NEW",), next_status="RUNNING")
    repo.delete(tid)


def test_real_redis_idempotency_lock_blocks_duplicate_payment(redis_client):
    lock = RedisPaymentLock(redis_client, ttl_seconds=3600)
    state = {
        "thread_id": "thread-redis-lock-test",
        "run_id": "run-1",
        "extracted_data": {"vendor_id": "VEND-101", "total": 250.0},
    }
    first = pay_node(state, payment_lock=lock)
    second = pay_node(state, payment_lock=lock)
    assert first["status"] == WorkflowStatus.PAID
    assert second["status"] == WorkflowStatus.DUPLICATE_BLOCKED


def test_arq_job_queue_enqueues_into_real_redis(redis_url):
    async def _run():
        pool = await create_pool(RedisSettings.from_dsn(redis_url))
        try:
            queue = ArqJobQueue(pool)
            run_job_id = await queue.enqueue_run("t-arq-1", "raw invoice", request_id="req-int-1")
            res_job_id = await queue.enqueue_resume("t-arq-2", Decision.APPROVE, request_id="req-int-2")
            queued = await pool.queued_jobs()
            queued_entries = {(j.function, j.args) for j in queued}
            assert run_job_id
            assert res_job_id
            assert (RUN_INVOICE_JOB, ("t-arq-1", "raw invoice", "req-int-1")) in queued_entries
            assert (RESUME_INVOICE_JOB, ("t-arq-2", "approve", "req-int-2")) in queued_entries
        finally:
            await pool.aclose()

    asyncio.run(_run())


def test_migration_0004_eval_feedback_columns_and_override_exporter(
    postgres_url, db_pool, checkpointer, redis_client
):
    from evals.export_overrides import export_candidates_from_db
    from tests.fakes import FakeEvalFeedback

    feedback = FakeEvalFeedback()

    # 1. Sampled auto-pay flagged as False Auto-Pay via record_audit_review
    clean_extracted = ExtractedInvoice(
        vendor_id="VEND-101",
        po_number="PO-9002",
        line_items=[LineItem(description="Cloud Server Racks", quantity=10, unit_price=350.0)],
        total=3500.0,
    )
    clean_deps = GraphDeps(
        extractor=FakeExtractor(clean_extracted),
        auditor=FakeAuditor(AuditResult(contract_compliant=True, discrepancies=[])),
        po_repo=PostgresPurchaseOrderRepository(db_pool),
        contract_search=FakeContractSearch(["Standard pricing is $350.00."]),
        payment_lock=RedisPaymentLock(redis_client, ttl_seconds=3600),
    )
    clean_svc = WorkflowService(
        thread_repo=PostgresThreadRepository(db_pool),
        decision_repo=PostgresDecisionRepository(db_pool),
        graph_app=build_graph(deps=clean_deps, checkpointer=checkpointer),
        checkpointer=checkpointer,
        job_queue=FakeJobQueue(),
        eval_feedback=feedback,
        auto_pay_audit_sample_rate=1.0,
        rng=lambda: 0.0,
    )
    paid_tid = clean_svc.create_thread("Int Sampled AutoPay")["thread_id"]
    asyncio.run(clean_svc.enqueue_run(paid_tid, "From: ap@acme.com | VEND-101 PO-9002 $3,500"))
    paid_snap = clean_svc.execute_run(paid_tid, "From: ap@acme.com | VEND-101 PO-9002 $3,500")
    assert paid_snap["status"] == WorkflowStatus.PAID.value
    assert paid_snap["audit_sampled"] is True

    reviewed = clean_svc.record_audit_review(paid_tid, valid=False, reviewer="qa", comment="Missed violation")
    assert reviewed["audit_review_valid"] is False

    # 2. Escalated thread overridden with FALSE_POSITIVE_AUDIT reason code
    esc_deps = GraphDeps(
        extractor=FakeExtractor(clean_extracted),
        auditor=FakeAuditor(AuditResult(contract_compliant=False, discrepancies=["Too strict"])),
        po_repo=PostgresPurchaseOrderRepository(db_pool),
        contract_search=FakeContractSearch(["Standard pricing is $350.00."]),
        payment_lock=RedisPaymentLock(redis_client, ttl_seconds=3600),
    )
    esc_svc = WorkflowService(
        thread_repo=PostgresThreadRepository(db_pool),
        decision_repo=PostgresDecisionRepository(db_pool),
        graph_app=build_graph(deps=esc_deps, checkpointer=checkpointer),
        checkpointer=checkpointer,
        job_queue=FakeJobQueue(),
        eval_feedback=feedback,
    )
    esc_tid = esc_svc.create_thread("Int Override")["thread_id"]
    asyncio.run(esc_svc.enqueue_run(esc_tid, "Call 415-555-9999 | VEND-101 PO-9002 $3,500"))
    esc_svc.execute_run(esc_tid, "Call 415-555-9999 | VEND-101 PO-9002 $3,500")
    res = asyncio.run(
        esc_svc.enqueue_resume(
            esc_tid,
            Decision.APPROVE,
            reviewer="mgr",
            comment="Valid discount",
            override_reason_code=OverrideReasonCode.FALSE_POSITIVE_AUDIT,
        )
    )
    assert res["decisions"][0]["override_reason_code"] == "FALSE_POSITIVE_AUDIT"
    assert feedback.human_decisions[-1]["trace_id"] is not None
    assert feedback.auto_pay_audits[-1]["trace_id"] is not None

    # 3. Export redacted candidates directly from real Postgres
    candidates = export_candidates_from_db(database_url=postgres_url)
    by_id = {c["id"]: c for c in candidates}
    assert f"prod-{paid_tid[-8:]}" in by_id
    assert f"prod-{esc_tid[-8:]}" in by_id
    assert "[REDACTED_EMAIL]" in by_id[f"prod-{paid_tid[-8:]}"]["raw_invoice_text"]
    assert "[REDACTED_PHONE]" in by_id[f"prod-{esc_tid[-8:]}"]["raw_invoice_text"]

    clean_svc.delete_thread(paid_tid)
    esc_svc.delete_thread(esc_tid)
