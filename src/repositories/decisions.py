from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import psycopg
from psycopg_pool import ConnectionPool

from src.core.errors import UpstreamUnavailableError
from src.core.metrics import UPSTREAM_ERRORS_TOTAL
from src.domain.enums import Decision


@dataclass(frozen=True)
class DecisionRecord:
    id: int
    thread_id: str
    decision: str
    reviewer: str | None
    comment: str | None
    decided_at: datetime


class DecisionRepository(Protocol):
    def record(
        self,
        *,
        thread_id: str,
        decision: Decision,
        reviewer: str | None = None,
        comment: str | None = None,
    ) -> DecisionRecord: ...

    def list_for_thread(self, thread_id: str) -> list[DecisionRecord]: ...


class PostgresDecisionRepository:
    def __init__(self, db_pool: ConnectionPool) -> None:
        self._db_pool = db_pool

    def record(
        self,
        *,
        thread_id: str,
        decision: Decision,
        reviewer: str | None = None,
        comment: str | None = None,
    ) -> DecisionRecord:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO workflow_decisions (thread_id, decision, reviewer, comment)
                        VALUES (%s, %s, %s, %s)
                        RETURNING id, thread_id, decision, reviewer, comment, decided_at
                        """,
                        (thread_id, decision.value, reviewer, comment),
                    )
                    row = cur.fetchone()
            return self._to_record(row)
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    def list_for_thread(self, thread_id: str) -> list[DecisionRecord]:
        try:
            with self._db_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, thread_id, decision, reviewer, comment, decided_at
                        FROM workflow_decisions
                        WHERE thread_id = %s
                        ORDER BY decided_at DESC, id DESC
                        """,
                        (thread_id,),
                    )
                    rows = cur.fetchall()
            return [self._to_record(row) for row in rows]
        except psycopg.Error as exc:
            UPSTREAM_ERRORS_TOTAL.labels(service="postgres").inc()
            raise UpstreamUnavailableError("postgres", str(exc)) from exc

    @staticmethod
    def _to_record(row: dict) -> DecisionRecord:
        return DecisionRecord(
            id=int(row["id"]),
            thread_id=row["thread_id"],
            decision=row["decision"],
            reviewer=row.get("reviewer"),
            comment=row.get("comment"),
            decided_at=row["decided_at"],
        )
