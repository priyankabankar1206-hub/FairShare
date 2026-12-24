"""Add nullable created_by foreign key to teams for instructor ownership.

Revision ID: 0003_team_created_by
Revises: 0002_jobs_and_identities
Create Date: 2026-12-02 22:05:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0003_team_created_by"
down_revision: Union[str, None] = "0002_jobs_and_identities"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "teams",
        sa.Column("created_by", sa.String(length=36), nullable=True),
    )
    op.create_foreign_key(
        "fk_teams_created_by_users",
        "teams",
        "users",
        ["created_by"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index("ix_teams_created_by", "teams", ["created_by"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_teams_created_by", table_name="teams")
    op.drop_constraint("fk_teams_created_by_users", "teams", type_="foreignkey")
    op.drop_column("teams", "created_by")
