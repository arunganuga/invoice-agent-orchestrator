from __future__ import annotations

import logging
from typing import Any

from langfuse import get_client

from src.domain.enums import Decision, OverrideReasonCode

logger = logging.getLogger(__name__)


def _format_comment(reviewer: str | None, comment: str | None) -> str | None:
    parts: list[str] = []
    if reviewer:
        parts.append(f"reviewer={reviewer}")
    if comment:
        parts.append(comment)
    return " | ".join(parts) if parts else None


def _score_target(thread_id: str, trace_id: str | None) -> dict[str, str]:
    """Langfuse Cloud requires exactly one of trace_id or session_id per score."""
    if trace_id:
        return {"trace_id": trace_id}
    return {"session_id": thread_id}


class LangfuseFeedbackAdapter:
    """Fail-open online eval feedback adapter logging human review & QA audit scores to Langfuse."""

    def __init__(self, langfuse_client: Any | None = None) -> None:
        self._client = langfuse_client

    def _get_client(self) -> Any:
        return self._client if self._client is not None else get_client()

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
        try:
            client = self._get_client()
            formatted_comment = _format_comment(reviewer, comment)
            common: dict[str, Any] = {
                **_score_target(thread_id, trace_id),
                "comment": formatted_comment,
            }

            client.create_score(
                name="human_decision",
                value=decision.value,
                data_type="CATEGORICAL",
                **common,
            )
            client.create_score(
                name="human_override",
                value=1 if decision == Decision.APPROVE else 0,
                data_type="BOOLEAN",
                **common,
            )
            if override_reason_code is not None:
                client.create_score(
                    name="override_reason_code",
                    value=override_reason_code.value,
                    data_type="CATEGORICAL",
                    **common,
                )
            if hasattr(client, "flush"):
                client.flush()
        except Exception as exc:
            logger.warning(
                "Failed to publish human decision feedback to Langfuse (thread_id=%s, trace_id=%s): %s",
                thread_id,
                trace_id,
                exc,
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
        try:
            client = self._get_client()
            formatted_comment = _format_comment(reviewer, comment)
            common: dict[str, Any] = {
                **_score_target(thread_id, trace_id),
                "comment": formatted_comment,
            }

            client.create_score(
                name="auto_pay_audit",
                value=1 if valid else 0,
                data_type="BOOLEAN",
                **common,
            )
            if hasattr(client, "flush"):
                client.flush()
        except Exception as exc:
            logger.warning(
                "Failed to publish auto-pay audit feedback to Langfuse (thread_id=%s, trace_id=%s): %s",
                thread_id,
                trace_id,
                exc,
            )
