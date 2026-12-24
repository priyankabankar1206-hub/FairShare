"""Add manual_work_logs table for student non-code contribution tracking.

Revision ID: 0006_manual_work_logs
Revises: 0005_webhook_deliveries
Create Date: 2026-12-23 13:50:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0006_manual_work_logs"
down_revision: Union[str, None] = "0005_webhook_deliveries"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "manual_work_logs",
        sa.Column("id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column(
            "team_id",
            sa.String(length=36),
            sa.ForeignKey("teams.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "member_id",
            sa.String(length=36),
            sa.ForeignKey("team_members.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("category", sa.String(length=50), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("hours", sa.Float(), nullable=False),
        sa.Column("work_date", sa.Date(), nullable=False),
        sa.Column("evidence_url", sa.Text(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="pending"),
        sa.Column(
            "reviewed_by",
            sa.String(length=36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("review_note", sa.Text(), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "team_id",
            "member_id",
            "title",
            "work_date",
            name="uq_work_log_member_date_title",
        ),
    )
    op.create_index("ix_manual_work_logs_team_id", "manual_work_logs", ["team_id"], unique=False)
    op.create_index("ix_manual_work_logs_member_id", "manual_work_logs", ["member_id"], unique=False)
    op.create_index(
        "ix_manual_work_logs_team_status",
        "manual_work_logs",
        ["team_id", "status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_manual_work_logs_team_status", table_name="manual_work_logs")
    op.drop_index("ix_manual_work_logs_member_id", table_name="manual_work_logs")
    op.drop_index("ix_manual_work_logs_team_id", table_name="manual_work_logs")
    op.drop_table("manual_work_logs")
