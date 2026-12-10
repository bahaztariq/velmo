"""Viewer role and notes on runs

Revision ID: b4c7d9e2f1a3
Revises: 9b3e51c0d2a4
Create Date: 2026-12-10 22:00:00

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'b4c7d9e2f1a3'
down_revision: Union[str, Sequence[str], None] = '9b3e51c0d2a4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("ALTER TYPE workspace_role ADD VALUE IF NOT EXISTS 'viewer'")
    op.create_table(
        'experiment_notes',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('experiment_id', sa.Uuid(), nullable=False),
        sa.Column('user_id', sa.Uuid(), nullable=False),
        sa.Column('body', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['experiment_id'], ['experiments.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_experiment_notes_experiment_id'), 'experiment_notes', ['experiment_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_experiment_notes_experiment_id'), table_name='experiment_notes')
    op.drop_table('experiment_notes')
    # Postgres can't drop an enum value; 'viewer' stays defined but unused.
