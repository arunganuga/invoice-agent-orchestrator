import logging
import secrets
from typing import Any

from langfuse import propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.types import Command

from src.domain import (
    Decision,
    InvalidTransitionError,
    ThreadNotFoundError,
    WorkflowStatus,
)
from src.repositories.threads import ThreadRepository
from src.state import new_invoice_state

logger = logging.getLogger(__name__)


class WorkflowService:
    """Application service owning thread lifecycle, transition guards, and snapshot reconciliation."""

    def __init__(
        self,
        *,
        thread_repo: ThreadRepository,
        graph_app: Any,
        checkpointer: Any,
        thread_id_bytes: int = 4,
        max_invoice_chars: int = 50_000,
    ) -> None:
        self._thread_repo = thread_repo
        self._graph_app = graph_app
        self._checkpointer = checkpointer
        self._thread_id_bytes = thread_id_bytes
        self._max_invoice_chars = max_invoice_chars

    def list_threads(self) -> list[dict]:
        return [
            {
                "thread_id": record.thread_id,
                "title": record.title,
                "status": record.status,
                "created_at": record.created_at.isoformat(),
            }
            for record in self._thread_repo.list_all()
        ]

    def create_thread(self, title: str) -> dict:
        thread_id = f"thread-{secrets.token_hex(self._thread_id_bytes)}"
        record = self._thread_repo.create(thread_id, title, WorkflowStatus.NEW)
        return {
            "thread_id": record.thread_id,
            "title": record.title,
            "status": record.status,
        }

    def get_snapshot(self, thread_id: str) -> dict:
        record = self._thread_repo.get(thread_id)
        if record is None:
            raise ThreadNotFoundError(thread_id)

        result = self._read_checkpoint_snapshot(thread_id, fallback_status=record.status)
        if (
            record.status != WorkflowStatus.RUNNING.value
            and result["status"] != record.status
        ):
            logger.info(
                "Reconciling thread status from checkpoint (thread_id=%s, db=%s, checkpoint=%s)",
                thread_id,
                record.status,
                result["status"],
            )
            self._thread_repo.update_status(thread_id, result["status"])
        return result

    def run_thread(self, thread_id: str, raw_invoice_text: str) -> dict:
        if len(raw_invoice_text) > self._max_invoice_chars:
            raise ValueError(
                f"raw_invoice_text exceeds max length of {self._max_invoice_chars} characters"
            )

        self._thread_repo.lock_for_transition(
            thread_id,
            allowed_statuses=(WorkflowStatus.NEW.value, WorkflowStatus.FAILED.value),
            next_status=WorkflowStatus.RUNNING.value,
        )

        config = self._graph_config(thread_id)
        initial_state = new_invoice_state(
            thread_id=thread_id,
            raw_invoice_text=raw_invoice_text,
        )
        try:
            with propagate_attributes(session_id=thread_id, tags=["invoice-pipeline", "run"]):
                self._graph_app.invoke(initial_state, config=config)
        except Exception:
            self._thread_repo.update_status(thread_id, WorkflowStatus.FAILED.value)
            raise

        result = self._read_checkpoint_snapshot(
            thread_id, fallback_status=WorkflowStatus.FAILED.value
        )
        self._thread_repo.update_status(thread_id, result["status"])
        return result

    def resume_thread(self, thread_id: str, decision: Decision) -> dict:
        self._thread_repo.lock_for_transition(
            thread_id,
            allowed_statuses=(WorkflowStatus.AWAITING_REVIEW.value,),
            next_status=WorkflowStatus.RUNNING.value,
        )

        current = self._read_checkpoint_snapshot(
            thread_id, fallback_status=WorkflowStatus.FAILED.value
        )
        if current["interrupt"] is None:
            self._thread_repo.update_status(thread_id, current["status"])
            raise InvalidTransitionError(f"Thread '{thread_id}' is not awaiting human review")

        config = self._graph_config(thread_id)
        try:
            with propagate_attributes(session_id=thread_id, tags=["invoice-pipeline", "resume"]):
                self._graph_app.invoke(Command(resume=decision.value), config=config)
        except Exception:
            after_err = self._read_checkpoint_snapshot(
                thread_id, fallback_status=WorkflowStatus.FAILED.value
            )
            fallback = (
                WorkflowStatus.AWAITING_REVIEW.value
                if after_err["interrupt"] is not None
                else WorkflowStatus.FAILED.value
            )
            self._thread_repo.update_status(thread_id, fallback)
            raise

        result = self._read_checkpoint_snapshot(
            thread_id, fallback_status=WorkflowStatus.FAILED.value
        )
        self._thread_repo.update_status(thread_id, result["status"])
        return result

    def delete_thread(self, thread_id: str) -> dict:
        if self._thread_repo.get(thread_id) is None:
            raise ThreadNotFoundError(thread_id)

        # Delete checkpoints first (idempotent) so a partial failure is safe to retry.
        self._checkpointer.delete_thread(thread_id)
        self._thread_repo.delete(thread_id)
        return {"message": "Thread deleted", "thread_id": thread_id, "deleted": thread_id}

    def _graph_config(self, thread_id: str) -> dict:
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": [CallbackHandler()],
        }

    def _read_checkpoint_snapshot(self, thread_id: str, *, fallback_status: str) -> dict:
        snapshot = self._graph_app.get_state({"configurable": {"thread_id": thread_id}})
        interrupt_data = None
        if snapshot.next and snapshot.tasks and snapshot.tasks[0].interrupts:
            interrupt_data = snapshot.tasks[0].interrupts[0].value

        values = snapshot.values or {}
        if interrupt_data is not None:
            status = WorkflowStatus.AWAITING_REVIEW.value
        elif values.get("status"):
            status = str(values["status"])
        else:
            status = fallback_status

        return {
            "thread_id": thread_id,
            "status": status,
            "state": values,
            "interrupt": interrupt_data,
        }
