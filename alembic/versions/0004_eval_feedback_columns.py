"""Add online eval feedback columns to workflow_threads and workflow_decisions.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-31
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0004"
down_revision: Union[str, Sequence[str], None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE workflow_threads
        ADD COLUMN IF NOT EXISTS last_trace_id TEXT,
        ADD COLUMN IF NOT EXISTS audit_sampled BOOLEAN NOT NULL DEFAULT FALSE,
        ADD COLUMN IF NOT EXISTS audit_review_valid BOOLEAN,
        ADD COLUMN IF NOT EXISTS audit_reviewed_at TIMESTAMPTZ
        """
    )
    op.execute(
        """
        ALTER TABLE workflow_decisions
        ADD COLUMN IF NOT EXISTS override_reason_code TEXT
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE workflow_decisions
        DROP COLUMN IF EXISTS override_reason_code
        """
    )
    op.execute(
        """
        ALTER TABLE workflow_threads
        DROP COLUMN IF EXISTS audit_reviewed_at,
        DROP COLUMN IF EXISTS audit_review_valid,
        DROP COLUMN IF EXISTS audit_sampled,
        DROP COLUMN IF EXISTS last_trace_id
        """
    )
