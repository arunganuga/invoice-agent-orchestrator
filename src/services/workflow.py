from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import logging
import random
import secrets
import time
from typing import Any

from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.types import Command

from src.core.errors import (
    InvalidTransitionError,
    ThreadNotFoundError,
    ValidationInputError,
)
from src.core.metrics import (
    WORKFLOW_DURATION_SECONDS,
    WORKFLOW_ESCALATIONS_TOTAL,
    WORKFLOW_RUNS_TOTAL,
)
from src.core.observability import get_request_id
from src.domain.enums import Decision, OverrideReasonCode, WorkflowStatus
from src.domain.ports import EvalFeedback, JobQueue
from src.repositories.decisions import DecisionRepository
from src.repositories.threads import ThreadRecord, ThreadRepository
from src.workflow.state import new_invoice_state

logger = logging.getLogger(__name__)


class WorkflowService:
    """Application service owning thread lifecycle, job enqueueing, execution, and reconciliation."""

    def __init__(
        self,
        *,
        thread_repo: ThreadRepository,
        graph_app: Any,
        checkpointer: Any,
        decision_repo: DecisionRepository | None = None,
        job_queue: JobQueue | None = None,
        eval_feedback: EvalFeedback | None = None,
        thread_id_bytes: int = 16,
        max_invoice_chars: int = 50_000,
        stuck_running_timeout_seconds: int = 360,
        auto_pay_audit_sample_rate: float = 0.05,
        rng: Callable[[], float] | None = None,
    ) -> None:
        self._thread_repo = thread_repo
        self._decision_repo = decision_repo
        self._graph_app = graph_app
        self._checkpointer = checkpointer
        self._job_queue = job_queue
        self._eval_feedback = eval_feedback
        self._thread_id_bytes = thread_id_bytes
        self._max_invoice_chars = max_invoice_chars
        self._stuck_running_timeout_seconds = stuck_running_timeout_seconds
        self._auto_pay_audit_sample_rate = auto_pay_audit_sample_rate
        self._rng = rng or random.random

    def list_threads(self) -> list[dict]:
        return [
            {
                "thread_id": record.thread_id,
                "title": record.title,
                "status": record.status,
                "created_at": record.created_at.isoformat(),
                "error": record.error_message,
                "audit_sampled": record.audit_sampled,
                "audit_review_valid": record.audit_review_valid,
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

    def get_snapshot(self, thread_id: str, *, include_raw: bool = False) -> dict:
        record = self._thread_repo.get(thread_id)
        if record is None:
            raise ThreadNotFoundError(thread_id)

        if record.status == WorkflowStatus.RUNNING.value:
            if self._is_stuck_running(record):
                timeout_msg = "Workflow timed out while running; please retry."
                logger.warning(
                    "Detected stuck RUNNING thread (thread_id=%s, updated_at=%s); marking FAILED",
                    thread_id,
                    record.updated_at,
                )
                self._thread_repo.update_status(
                    thread_id,
                    WorkflowStatus.FAILED.value,
                    error_message=timeout_msg,
                )
                return self._build_snapshot(
                    thread_id,
                    fallback_status=WorkflowStatus.FAILED.value,
                    override_status=WorkflowStatus.FAILED.value,
                    error_message=timeout_msg,
                    include_raw=include_raw,
                )

            return self._build_snapshot(
                thread_id,
                fallback_status=WorkflowStatus.RUNNING.value,
                override_status=WorkflowStatus.RUNNING.value,
                default_active_nodes=["extract"],
                error_message=None,
                include_raw=include_raw,
            )

        result = self._build_snapshot(
            thread_id,
            fallback_status=record.status,
            error_message=record.error_message,
            include_raw=include_raw,
        )
        if result["status"] != record.status and record.status != WorkflowStatus.FAILED.value:
            logger.info(
                "Reconciling thread status from checkpoint (thread_id=%s, db=%s, checkpoint=%s)",
                thread_id,
                record.status,
                result["status"],
            )
            self._thread_repo.update_status(thread_id, result["status"])
        return result

    async def enqueue_run(self, thread_id: str, raw_invoice_text: str) -> dict:
        if len(raw_invoice_text) > self._max_invoice_chars:
            raise ValidationInputError(
                f"raw_invoice_text exceeds max length of {self._max_invoice_chars} characters"
            )
        queue = self._require_job_queue()

        self._thread_repo.lock_for_transition(
            thread_id,
            allowed_statuses=(WorkflowStatus.NEW.value, WorkflowStatus.FAILED.value),
            next_status=WorkflowStatus.RUNNING.value,
        )

        request_id = get_request_id()
        try:
            job_id = await queue.enqueue_run(
                thread_id,
                raw_invoice_text,
                request_id=request_id,
            )
        except Exception as exc:
            self._thread_repo.update_status(
                thread_id,
                WorkflowStatus.FAILED.value,
                error_message=f"Failed to enqueue job: {exc}",
            )
            raise

        logger.info("Enqueued invoice run job (thread_id=%s, job_id=%s)", thread_id, job_id)
        snapshot = self._build_snapshot(
            thread_id,
            fallback_status=WorkflowStatus.RUNNING.value,
            override_status=WorkflowStatus.RUNNING.value,
            default_active_nodes=["extract"],
            error_message=None,
        )
        snapshot["job_id"] = job_id
        return snapshot

    async def enqueue_resume(
        self,
        thread_id: str,
        decision: Decision,
        *,
        reviewer: str | None = None,
        comment: str | None = None,
        override_reason_code: OverrideReasonCode | None = None,
    ) -> dict:
        queue = self._require_job_queue()

        locked_record = self._thread_repo.lock_for_transition(
            thread_id,
            allowed_statuses=(WorkflowStatus.AWAITING_REVIEW.value,),
            next_status=WorkflowStatus.RUNNING.value,
        )

        current = self._build_snapshot(
            thread_id, fallback_status=WorkflowStatus.FAILED.value
        )
        if current["interrupt"] is None:
            self._thread_repo.update_status(thread_id, current["status"])
            raise InvalidTransitionError(f"Thread '{thread_id}' is not awaiting human review")

        request_id = get_request_id()
        try:
            job_id = await queue.enqueue_resume(
                thread_id,
                decision,
                request_id=request_id,
            )
        except Exception as exc:
            self._thread_repo.update_status(
                thread_id,
                WorkflowStatus.AWAITING_REVIEW.value,
                error_message=f"Failed to enqueue resume job: {exc}",
            )
            raise

        if self._decision_repo is not None:
            self._decision_repo.record(
                thread_id=thread_id,
                decision=decision,
                reviewer=reviewer,
                comment=comment,
                override_reason_code=override_reason_code,
            )

        if self._eval_feedback is not None:
            self._eval_feedback.record_human_decision(
                thread_id=thread_id,
                trace_id=locked_record.last_trace_id,
                decision=decision,
                override_reason_code=override_reason_code,
                reviewer=reviewer,
                comment=comment,
            )

        logger.info(
            "Enqueued invoice resume job (thread_id=%s, decision=%s, reason=%s, reviewer=%s, job_id=%s)",
            thread_id,
            decision.value,
            override_reason_code.value if override_reason_code else None,
            reviewer,
            job_id,
        )
        snapshot = self._build_snapshot(
            thread_id,
            fallback_status=WorkflowStatus.RUNNING.value,
            override_status=WorkflowStatus.RUNNING.value,
            default_active_nodes=["escalate"],
            error_message=None,
        )
        snapshot["job_id"] = job_id
        return snapshot

    def record_audit_review(
        self,
        thread_id: str,
        *,
        valid: bool,
        reviewer: str | None = None,
        comment: str | None = None,
    ) -> dict:
        """Records a post-payment QA audit verdict for an auto-paid invoice."""
        record = self._thread_repo.get(thread_id)
        if record is None:
            raise ThreadNotFoundError(thread_id)
        if record.status != WorkflowStatus.PAID.value:
            raise InvalidTransitionError(
                f"Audit review is only allowed on PAID threads (current status: '{record.status}')"
            )

        updated = self._thread_repo.record_audit_review(thread_id, valid=valid)
        if self._eval_feedback is not None:
            self._eval_feedback.record_auto_pay_audit(
                thread_id=thread_id,
                trace_id=updated.last_trace_id,
                valid=valid,
                reviewer=reviewer,
                comment=comment,
            )

        logger.info(
            "Recorded auto-pay audit review (thread_id=%s, valid=%s, reviewer=%s)",
            thread_id,
            valid,
            reviewer,
        )
        return self._build_snapshot(
            thread_id,
            fallback_status=updated.status,
            error_message=updated.error_message,
        )

    def execute_run(self, thread_id: str, raw_invoice_text: str) -> dict:
        """Runs the workflow graph synchronously (called by the Arq worker)."""
        started = time.perf_counter()
        trace_id = Langfuse.create_trace_id()
        self._thread_repo.set_last_trace_id(thread_id, trace_id)
        config = self._graph_config(thread_id, trace_id=trace_id)
        initial_state = new_invoice_state(
            thread_id=thread_id,
            raw_invoice_text=raw_invoice_text,
        )
        try:
            with propagate_attributes(
                session_id=thread_id,
                tags=["invoice-pipeline", "run"],
                metadata={"request_id": get_request_id()},
            ):
                self._graph_app.invoke(initial_state, config=config)
        except Exception as exc:
            WORKFLOW_DURATION_SECONDS.labels(action="run").observe(time.perf_counter() - started)
            WORKFLOW_RUNS_TOTAL.labels(action="run", outcome=WorkflowStatus.FAILED.value).inc()
            logger.exception("Workflow execution failed in worker (thread_id=%s)", thread_id)
            self._thread_repo.update_status(
                thread_id,
                WorkflowStatus.FAILED.value,
                error_message=str(exc),
            )
            raise

        result = self._build_snapshot(
            thread_id, fallback_status=WorkflowStatus.FAILED.value
        )
        self._thread_repo.update_status(thread_id, result["status"], error_message=None)
        if (
            result["status"] == WorkflowStatus.PAID.value
            and self._auto_pay_audit_sample_rate > 0
            and self._rng() < self._auto_pay_audit_sample_rate
        ):
            self._thread_repo.mark_audit_sampled(thread_id)
            result["audit_sampled"] = True
        WORKFLOW_DURATION_SECONDS.labels(action="run").observe(time.perf_counter() - started)
        WORKFLOW_RUNS_TOTAL.labels(action="run", outcome=result["status"]).inc()
        if result["status"] == WorkflowStatus.AWAITING_REVIEW.value:
            WORKFLOW_ESCALATIONS_TOTAL.inc()
        return result

    def execute_resume(self, thread_id: str, decision: Decision) -> dict:
        """Resumes an interrupted workflow synchronously (called by the Arq worker)."""
        started = time.perf_counter()
        config = self._graph_config(thread_id)
        try:
            with propagate_attributes(
                session_id=thread_id,
                tags=["invoice-pipeline", "resume"],
                metadata={"request_id": get_request_id()},
            ):
                self._graph_app.invoke(Command(resume=decision.value), config=config)
        except Exception as exc:
            WORKFLOW_DURATION_SECONDS.labels(action="resume").observe(time.perf_counter() - started)
            WORKFLOW_RUNS_TOTAL.labels(action="resume", outcome=WorkflowStatus.FAILED.value).inc()
            logger.exception("Workflow resume failed in worker (thread_id=%s)", thread_id)
            after_err = self._build_snapshot(
                thread_id, fallback_status=WorkflowStatus.FAILED.value
            )
            fallback = (
                WorkflowStatus.AWAITING_REVIEW.value
                if after_err["interrupt"] is not None
                else WorkflowStatus.FAILED.value
            )
            self._thread_repo.update_status(
                thread_id,
                fallback,
                error_message=str(exc),
            )
            raise

        result = self._build_snapshot(
            thread_id, fallback_status=WorkflowStatus.FAILED.value
        )
        self._thread_repo.update_status(thread_id, result["status"], error_message=None)
        WORKFLOW_DURATION_SECONDS.labels(action="resume").observe(time.perf_counter() - started)
        WORKFLOW_RUNS_TOTAL.labels(action="resume", outcome=result["status"]).inc()
        return result

    def delete_thread(self, thread_id: str) -> dict:
        if self._thread_repo.get(thread_id) is None:
            raise ThreadNotFoundError(thread_id)

        # Delete checkpoints first (idempotent) so a partial failure is safe to retry.
        self._checkpointer.delete_thread(thread_id)
        self._thread_repo.delete(thread_id)
        return {"message": "Thread deleted", "thread_id": thread_id, "deleted": thread_id}

    def _require_job_queue(self) -> JobQueue:
        if self._job_queue is None:
            raise RuntimeError("JobQueue is not configured on WorkflowService")
        return self._job_queue

    def _is_stuck_running(self, record: ThreadRecord) -> bool:
        if record.updated_at is None:
            return False
        updated = record.updated_at
        if updated.tzinfo is None:
            now = datetime.now()
        else:
            now = datetime.now(timezone.utc)
        return (now - updated) > timedelta(seconds=self._stuck_running_timeout_seconds)

    def _graph_config(self, thread_id: str, *, trace_id: str | None = None) -> dict:
        callback = (
            CallbackHandler(trace_context={"trace_id": trace_id})
            if trace_id
            else CallbackHandler()
        )
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": [callback],
        }

    def _list_decisions(self, thread_id: str) -> list[dict]:
        if self._decision_repo is None:
            return []
        return [
            {
                "id": d.id,
                "decision": d.decision,
                "reviewer": d.reviewer,
                "comment": d.comment,
                "override_reason_code": d.override_reason_code,
                "decided_at": d.decided_at.isoformat(),
            }
            for d in self._decision_repo.list_for_thread(thread_id)
        ]

    def _build_snapshot(
        self,
        thread_id: str,
        *,
        fallback_status: str,
        override_status: str | None = None,
        default_active_nodes: list[str] | None = None,
        error_message: str | None = None,
        include_raw: bool = False,
    ) -> dict:
        snapshot = self._graph_app.get_state({"configurable": {"thread_id": thread_id}})
        interrupt_data = None
        if snapshot.next and snapshot.tasks and snapshot.tasks[0].interrupts:
            interrupt_data = snapshot.tasks[0].interrupts[0].value

        values = snapshot.values or {}
        has_invoice = bool(values.get("raw_invoice_text"))
        shaped_state = dict(values)
        if not include_raw:
            shaped_state.pop("raw_invoice_text", None)

        active_nodes = list(snapshot.next) if snapshot.next else []

        if override_status is not None:
            status = override_status
            if status == WorkflowStatus.RUNNING.value and not active_nodes and default_active_nodes:
                active_nodes = list(default_active_nodes)
            if status == WorkflowStatus.RUNNING.value:
                interrupt_data = None
        elif interrupt_data is not None:
            status = WorkflowStatus.AWAITING_REVIEW.value
        elif values.get("status"):
            status = str(values["status"])
        else:
            status = fallback_status

        record = self._thread_repo.get(thread_id)
        return {
            "thread_id": thread_id,
            "status": status,
            "active_nodes": active_nodes,
            "has_invoice": has_invoice,
            "state": shaped_state,
            "interrupt": interrupt_data,
            "error": error_message,
            "audit_sampled": record.audit_sampled if record else False,
            "audit_review_valid": record.audit_review_valid if record else None,
            "decisions": self._list_decisions(thread_id),
        }
