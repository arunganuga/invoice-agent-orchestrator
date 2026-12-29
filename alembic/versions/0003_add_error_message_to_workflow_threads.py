"""Add error_message column to workflow_threads.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-28
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0003"
down_revision: Union[str, Sequence[str], None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE workflow_threads
        ADD COLUMN IF NOT EXISTS error_message TEXT
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE workflow_threads
        DROP COLUMN IF EXISTS error_message
        """
    )
