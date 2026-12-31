from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import psycopg
from psycopg_pool import ConnectionPool

from src.core.errors import (
    InvalidTransitionError,
    ThreadNotFoundError,
    UpstreamUnavailableError,
)
from src.core.metrics import UPSTREAM_ERRORS_TOTAL
from src.domain.enums import WorkflowStatus


@dataclass(frozen=True)
class ThreadRecord:
    thread_id: str
    title: str
    status: str
    created_at: datetime
    updated_at: datetime | None = None
    error_message: str | None = None
    last_trace_id: str | None = None
    audit_sampled: bool = False
    audit_review_valid: bool | None = None
    audit_reviewed_at: datetime | None = None


class ThreadRepository(Protocol):
    def create(
        self,
        thread_id: str,
        title: str,
        status: WorkflowStatus = WorkflowStatus.NEW,
    ) -> ThreadRecord: ...

    def get(self, thread_id: str) -> ThreadRecord | None: ...

    def list_all(self) -> list[ThreadRecord]: ...

    def update_status(
        self,
        thread_id: str,
        status: str,
        *,
        error_message: str | None = None,
    ) -> None: ...

    def set_last_trace_id(self, thread_id: str, trace_id: str) -> None: ...

    def mark_audit_sampled(self, thread_id: str) -> None: ...

    def record_audit_review(self, thread_id: str, *, valid: bool) -> ThreadRecord: ...

    def delete(self, thread_id: str) -> bool: ...

    def lock_for_transition(
        self,
        thread_id: str,
        *,
        allowed_statuses: Collection[str],
        next_status: str,
    ) -> ThreadRecord: ...


_THREAD_COLUMNS = (
    "thread_id, title, status, created_at, updated_at, error_message, "
    "last_trace_id, audit_sampled, audit_review_valid, audit_reviewed_at"
)


class PostgresThreadRepository:
    def __init__(self, db_pool: ConnectionPool) -> None:
        self._db_pool = db_pool

    def create(
        self,
        thread_id: str,
        title: str,
        status: WorkflowStatus = WorkflowStatus.NEW,
    ) -> ThreadRecord:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        INSERT INTO workflow_threads (thread_id, title, status)
                        VALUES (%s, %s, %s)
                        RETURNING {_THREAD_COLUMNS}
                        """,
                        (thread_id, title, status.value),
                    )
                    row = cur.fetchone()
            return self._to_record(row)
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def get(self, thread_id: str) -> ThreadRecord | None:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT {_THREAD_COLUMNS}
                        FROM workflow_threads
                        WHERE thread_id = %s
                        """,
                        (thread_id,),
                    )
                    row = cur.fetchone()
            return self._to_record(row) if row else None
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def list_all(self) -> list[ThreadRecord]:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT {_THREAD_COLUMNS}
                        FROM workflow_threads
                        ORDER BY created_at DESC
                        """
                    )
                    rows = cur.fetchall()
            return [self._to_record(row) for row in rows]
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def update_status(
        self,
        thread_id: str,
        status: str,
        *,
        error_message: str | None = None,
    ) -> None:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE workflow_threads
                        SET status = %s, error_message = %s, updated_at = NOW()
                        WHERE thread_id = %s
                        """,
                        (str(status), error_message, thread_id),
                    )
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def set_last_trace_id(self, thread_id: str, trace_id: str) -> None:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE workflow_threads
                        SET last_trace_id = %s, updated_at = NOW()
                        WHERE thread_id = %s
                        """,
                        (trace_id, thread_id),
                    )
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def mark_audit_sampled(self, thread_id: str) -> None:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE workflow_threads
                        SET audit_sampled = TRUE, updated_at = NOW()
                        WHERE thread_id = %s
                        """,
                        (thread_id,),
                    )
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def record_audit_review(self, thread_id: str, *, valid: bool) -> ThreadRecord:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        UPDATE workflow_threads
                        SET audit_sampled = TRUE,
                            audit_review_valid = %s,
                            audit_reviewed_at = NOW(),
                            updated_at = NOW()
                        WHERE thread_id = %s
                        RETURNING {_THREAD_COLUMNS}
                        """,
                        (valid, thread_id),
                    )
                    row = cur.fetchone()
            if row is None:
                raise ThreadNotFoundError(thread_id)
            return self._to_record(row)
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def delete(self, thread_id: str) -> bool:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM workflow_threads WHERE thread_id = %s",
                        (thread_id,),
                    )
                    return cur.rowcount > 0
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def lock_for_transition(
        self,
        thread_id: str,
        *,
        allowed_statuses: Collection[str],
        next_status: str,
    ) -> ThreadRecord:
        """Atomically lock the thread row, verify its current status, and move to next_status."""
        allowed = {str(s) for s in allowed_statuses}
        try:
            with self._db_pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            f"""
                            SELECT {_THREAD_COLUMNS}
                            FROM workflow_threads
                            WHERE thread_id = %s
                            FOR UPDATE
                            """,
                            (thread_id,),
                        )
                        row = cur.fetchone()
                        if row is None:
                            raise ThreadNotFoundError(thread_id)

                        current_status = row["status"]
                        if current_status not in allowed:
                            raise InvalidTransitionError(
                                f"Cannot transition thread '{thread_id}' from '{current_status}' "
                                f"to '{next_status}' (allowed: {sorted(allowed)})"
                            )

                        cur.execute(
                            f"""
                            UPDATE workflow_threads
                            SET status = %s, error_message = NULL, updated_at = NOW()
                            WHERE thread_id = %s
                            RETURNING {_THREAD_COLUMNS}
                            """,
                            (str(next_status), thread_id),
                        )
                        updated = cur.fetchone()
            return self._to_record(updated)
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    @staticmethod
    def _to_record(row: dict) -> ThreadRecord:
        return ThreadRecord(
            thread_id=row["thread_id"],
            title=row["title"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row.get("updated_at"),
            error_message=row.get("error_message"),
            last_trace_id=row.get("last_trace_id"),
            audit_sampled=bool(row.get("audit_sampled", False)),
            audit_review_valid=row.get("audit_review_valid"),
            audit_reviewed_at=row.get("audit_reviewed_at"),
        )
