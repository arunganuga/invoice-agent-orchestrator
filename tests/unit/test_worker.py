from contextlib import contextmanager
import asyncio
from unittest.mock import MagicMock, patch

import pytest

from src.core.observability import get_request_id
from src.domain.enums import Decision
from src.worker.main import resume_invoice_job, run_invoice_job, shutdown, startup


def test_run_invoice_job_propagates_request_id_and_flushes():
    seen_request_ids: list[str] = []

    def fake_execute_run(thread_id: str, raw_invoice_text: str) -> dict:
        seen_request_ids.append(get_request_id())
        return {"thread_id": thread_id, "status": "PAID"}

    service = MagicMock()
    service.execute_run.side_effect = fake_execute_run
    ctx = {"container": MagicMock(workflow_service=service)}

    with patch("src.worker.main.get_client") as mock_langfuse:
        result = asyncio.run(run_invoice_job(ctx, "t-1", "raw invoice", "req-worker-1"))

    assert result == {"thread_id": "t-1", "status": "PAID"}
    assert seen_request_ids == ["req-worker-1"]
    assert get_request_id() == "-"
    mock_langfuse.return_value.flush.assert_called_once()


def test_resume_invoice_job_propagates_request_id_and_flushes_on_error():
    seen: list[tuple[str, Decision, str]] = []

    def fake_execute_resume(thread_id: str, decision: Decision) -> dict:
        seen.append((thread_id, decision, get_request_id()))
        raise RuntimeError("boom")

    service = MagicMock()
    service.execute_resume.side_effect = fake_execute_resume
    ctx = {"container": MagicMock(workflow_service=service)}

    with patch("src.worker.main.get_client") as mock_langfuse:
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(resume_invoice_job(ctx, "t-2", "approve", "req-worker-2"))

    assert seen == [("t-2", Decision.APPROVE, "req-worker-2")]
    assert get_request_id() == "-"
    mock_langfuse.return_value.flush.assert_called_once()


def test_worker_startup_and_shutdown_lifecycle():
    closed = []
    fake_container = MagicMock()

    @contextmanager
    def fake_create_container(settings):
        yield fake_container
        closed.append(True)

    ctx: dict = {}
    with (
        patch("src.worker.main.create_container", side_effect=fake_create_container),
        patch("src.worker.main.get_client") as mock_langfuse,
    ):
        asyncio.run(startup(ctx))
        assert ctx["container"] is fake_container
        assert closed == []

        asyncio.run(shutdown(ctx))
        assert closed == [True]
        mock_langfuse.return_value.flush.assert_called_once()
