"""Create workflow_decisions audit table.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-28
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0002"
down_revision: Union[str, Sequence[str], None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS workflow_decisions (
            id BIGSERIAL PRIMARY KEY,
            thread_id VARCHAR(50) NOT NULL REFERENCES workflow_threads(thread_id) ON DELETE CASCADE,
            decision TEXT NOT NULL,
            reviewer TEXT,
            comment TEXT,
            decided_at TIMESTAMP NOT NULL DEFAULT NOW()
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_workflow_decisions_thread_id
        ON workflow_decisions (thread_id, decided_at DESC)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS workflow_decisions")
