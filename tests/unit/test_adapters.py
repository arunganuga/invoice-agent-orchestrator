import asyncio
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
import redis

from src.adapters.arq_queue import ArqJobQueue, RESUME_INVOICE_JOB, RUN_INVOICE_JOB
from src.adapters.gemini import GeminiContractAuditor, GeminiInvoiceExtractor
from src.adapters.pinecone_search import PineconeContractSearch, resolve_pinecone_index_host
from src.adapters.postgres_po import PostgresPurchaseOrderRepository
from src.adapters.redis_lock import RedisPaymentLock
from src.core.errors import ExtractionFailedError, UpstreamUnavailableError
from src.domain.enums import Decision
from src.domain.schemas import AuditResult, ExtractedInvoice, LineItem


def test_gemini_extractor_success_and_error_translation():
    llm = MagicMock()
    structured = MagicMock()
    expected = ExtractedInvoice(
        vendor_id="VEND-101",
        po_number="PO-1",
        line_items=[LineItem(description="Item", quantity=1, unit_price=10.0)],
        total=10.0,
    )
    structured.invoke.return_value = expected
    llm.with_structured_output.return_value = structured

    extractor = GeminiInvoiceExtractor(llm)
    assert extractor.extract("raw", attempt=1) == expected

    structured.invoke.side_effect = TimeoutError("gemini timeout")
    with pytest.raises(ExtractionFailedError, match="attempt 2"):
        extractor.extract("raw", attempt=2)


def test_gemini_auditor_success_and_error_translation():
    llm = MagicMock()
    structured = MagicMock()
    expected = AuditResult(contract_compliant=True, discrepancies=[])
    structured.invoke.return_value = expected
    llm.with_structured_output.return_value = structured

    auditor = GeminiContractAuditor(llm)
    invoice = {"vendor_id": "VEND-101", "po_number": "PO-1", "line_items": [], "total": 10.0}
    assert auditor.audit(invoice, ["clause B", "clause A"]) == expected

    structured.invoke.side_effect = RuntimeError("quota exceeded")
    with pytest.raises(UpstreamUnavailableError, match="gemini"):
        auditor.audit(invoice, ["clause A"])


def test_postgres_po_repo_success_none_and_error():
    cursor = MagicMock()
    cursor.fetchone.return_value = {
        "po_number": "PO-8841",
        "vendor_id": "VEND-101",
        "max_amount": 4000.0,
        "status": "OPEN",
    }
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cursor
    pool = MagicMock()
    pool.connection.return_value.__enter__.return_value = conn

    repo = PostgresPurchaseOrderRepository(pool)
    assert repo.get(None) is None
    po = repo.get("PO-8841")
    assert po is not None and po.max_amount == 4000.0

    cursor.fetchone.return_value = None
    assert repo.get("PO-MISSING") is None

    cursor.execute.side_effect = psycopg.OperationalError("db down")
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        repo.get("PO-8841")


def test_pinecone_host_resolution_and_search():
    pc = MagicMock()
    pc.describe_index.return_value = MagicMock(host="localhost:5081")
    assert resolve_pinecone_index_host(pc, "vendor-contracts", "http://localhost:5080") == "http://localhost:5081"
    assert resolve_pinecone_index_host(pc, "vendor-contracts", "https://api.pinecone.io") == "https://localhost:5081"

    pc.describe_index.return_value = MagicMock(host="https://already-schemed.pinecone.io")
    assert (
        resolve_pinecone_index_host(pc, "vendor-contracts", "http://localhost:5080")
        == "https://already-schemed.pinecone.io"
    )

    index = MagicMock()
    index.query.return_value = {"matches": [{"metadata": {"text": "Net-30 terms"}}]}
    embeddings = MagicMock()
    embeddings.embed_query.return_value = [0.1, 0.2]

    search = PineconeContractSearch(index, embeddings)
    assert search.search("VEND-101", "payment terms", top_k=2) == ["Net-30 terms"]

    index.query.side_effect = RuntimeError("pinecone down")
    with pytest.raises(UpstreamUnavailableError, match="pinecone"):
        search.search("VEND-101", "payment terms", top_k=2)


def test_redis_payment_lock_success_and_error():
    client = MagicMock()
    client.set.return_value = True
    lock = RedisPaymentLock(client, ttl_seconds=3600)
    assert lock.acquire("t-1") is True
    client.set.assert_called_with("payment:idempotency:t-1", "LOCKED", nx=True, ex=3600)

    client.set.return_value = None
    assert lock.acquire("t-1") is False

    client.set.side_effect = redis.ConnectionError("redis down")
    with pytest.raises(UpstreamUnavailableError, match="redis"):
        lock.acquire("t-1")


def test_arq_job_queue_enqueue_and_error_translation():
    pool = MagicMock()
    pool.enqueue_job = AsyncMock(return_value=MagicMock(job_id="j-1"))
    queue = ArqJobQueue(pool)

    job_id = asyncio.run(queue.enqueue_run("t-1", "raw text", request_id="req-1"))
    assert job_id == "j-1"
    pool.enqueue_job.assert_awaited_with(RUN_INVOICE_JOB, "t-1", "raw text", "req-1")

    job_id2 = asyncio.run(queue.enqueue_resume("t-1", Decision.APPROVE, request_id="req-2"))
    assert job_id2 == "j-1"
    pool.enqueue_job.assert_awaited_with(RESUME_INVOICE_JOB, "t-1", "approve", "req-2")

    # None job returned -> UpstreamUnavailableError
    pool.enqueue_job = AsyncMock(return_value=None)
    with pytest.raises(UpstreamUnavailableError, match="arq_redis"):
        asyncio.run(queue.enqueue_run("t-1", "raw"))
    with pytest.raises(UpstreamUnavailableError, match="arq_redis"):
        asyncio.run(queue.enqueue_resume("t-1", Decision.REJECT))

    # Exception raised -> UpstreamUnavailableError
    pool.enqueue_job = AsyncMock(side_effect=ConnectionError("redis lost"))
    with pytest.raises(UpstreamUnavailableError, match="arq_redis"):
        asyncio.run(queue.enqueue_run("t-1", "raw"))
    with pytest.raises(UpstreamUnavailableError, match="arq_redis"):
        asyncio.run(queue.enqueue_resume("t-1", Decision.APPROVE))


def test_postgres_repositories_translate_psycopg_errors():
    from src.repositories.decisions import PostgresDecisionRepository
    from src.repositories.threads import PostgresThreadRepository

    pool = MagicMock()
    pool.connection.side_effect = psycopg.OperationalError("connection refused")

    thread_repo = PostgresThreadRepository(pool)
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        thread_repo.create("t-1", "Title")
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        thread_repo.get("t-1")
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        thread_repo.list_all()
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        thread_repo.update_status("t-1", "FAILED")
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        thread_repo.delete("t-1")
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        thread_repo.lock_for_transition("t-1", allowed_statuses=("NEW",), next_status="RUNNING")

    decision_repo = PostgresDecisionRepository(pool)
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        decision_repo.record(thread_id="t-1", decision=Decision.APPROVE)
    with pytest.raises(UpstreamUnavailableError, match="postgres"):
        decision_repo.list_for_thread("t-1")
