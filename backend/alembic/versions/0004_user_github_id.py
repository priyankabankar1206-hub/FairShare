"""Add nullable unique github_id to users with safe legacy gh_ backfill.

Revision ID: 0004_user_github_id
Revises: 0003_team_created_by
Create Date: 2026-12-20 15:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0004_user_github_id"
down_revision: Union[str, None] = "0003_team_created_by"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("github_id", sa.String(length=64), nullable=True),
    )
    op.create_index("ix_users_github_id", "users", ["github_id"], unique=True)

    # Safely backfill only strictly numeric legacy `gh_<digits>` IDs that are unique.
    op.execute(
        """
        WITH valid_legacy AS (
            SELECT id, substring(id from 4) AS gh_id
            FROM users
            WHERE github_id IS NULL
              AND id ~ '^gh_[0-9]+$'
              AND length(substring(id from 4)) BETWEEN 1 AND 64
        ),
        unique_legacy AS (
            SELECT gh_id
            FROM valid_legacy
            GROUP BY gh_id
            HAVING COUNT(*) = 1
        )
        UPDATE users u
        SET github_id = v.gh_id
        FROM valid_legacy v
        JOIN unique_legacy ul ON ul.gh_id = v.gh_id
        WHERE u.id = v.id
          AND NOT EXISTS (
              SELECT 1 FROM users u2 WHERE u2.github_id = v.gh_id
          );
        """
    )


def downgrade() -> None:
    op.drop_index("ix_users_github_id", table_name="users")
    op.drop_column("users", "github_id")
