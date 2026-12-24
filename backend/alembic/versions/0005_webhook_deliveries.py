"""Add webhook_deliveries table for idempotent GitHub webhook tracking.

Revision ID: 0005_webhook_deliveries
Revises: 0004_user_github_id
Create Date: 2026-12-22 10:55:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0005_webhook_deliveries"
down_revision: Union[str, None] = "0004_user_github_id"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "webhook_deliveries",
        sa.Column("id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column("delivery_id", sa.String(length=100), nullable=False),
        sa.Column("event_type", sa.String(length=50), nullable=False),
        sa.Column("repo_full_name", sa.String(length=200), nullable=True),
        sa.Column(
            "team_id",
            sa.String(length=36),
            sa.ForeignKey("teams.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "job_id",
            sa.String(length=36),
            sa.ForeignKey("jobs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column(
            "received_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_webhook_deliveries_delivery_id",
        "webhook_deliveries",
        ["delivery_id"],
        unique=True,
    )
    op.create_index(
        "ix_webhook_deliveries_team_id",
        "webhook_deliveries",
        ["team_id"],
        unique=False,
    )
    op.create_index(
        "ix_webhook_deliveries_team_status",
        "webhook_deliveries",
        ["team_id", "status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_webhook_deliveries_team_status", table_name="webhook_deliveries")
    op.drop_index("ix_webhook_deliveries_team_id", table_name="webhook_deliveries")
    op.drop_index("ix_webhook_deliveries_delivery_id", table_name="webhook_deliveries")
    op.drop_table("webhook_deliveries")
