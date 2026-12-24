"""Persistent background jobs and identity mapping metadata (Task B5).

Revision ID: 0002_jobs_and_identities
Revises: 0001_initial_schema
Create Date: 2026-11-23 03:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '0002_jobs_and_identities'
down_revision: Union[str, None] = '0001_initial_schema'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Update jobs table: add created_at and details (JSONB)
    op.add_column(
        'jobs',
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False)
    )
    op.add_column(
        'jobs',
        sa.Column('details', postgresql.JSONB(astext_type=sa.Text()), nullable=True)
    )

    # 2. Update identities table: add mapped_by, mapped_at, is_manual
    op.add_column(
        'identities',
        sa.Column('mapped_by', sa.String(length=100), nullable=True)
    )
    op.add_column(
        'identities',
        sa.Column('mapped_at', sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        'identities',
        sa.Column('is_manual', sa.Boolean(), server_default=sa.text('false'), nullable=False)
    )

    # 3. Populate default metadata for existing identity rows
    op.execute(
        "UPDATE identities SET mapped_by = 'system:initial_seed', mapped_at = NOW(), is_manual = FALSE "
        "WHERE mapped_by IS NULL"
    )

    # 4. Add unique constraint on (team_id, git_email, git_name) to prevent duplicate mappings
    op.create_unique_constraint(
        'uq_identities_team_email_name',
        'identities',
        ['team_id', 'git_email', 'git_name']
    )


def downgrade() -> None:
    op.drop_constraint('uq_identities_team_email_name', 'identities', type_='unique')
    op.drop_column('identities', 'is_manual')
    op.drop_column('identities', 'mapped_at')
    op.drop_column('identities', 'mapped_by')
    op.drop_column('jobs', 'details')
    op.drop_column('jobs', 'created_at')
