"""Code Studio scripts, deployment keys and usage

Revision ID: 9b3e51c0d2a4
Revises: 7fc43d15c207
Create Date: 2026-12-10 21:10:00

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '9b3e51c0d2a4'
down_revision: Union[str, Sequence[str], None] = '7fc43d15c207'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'scripts',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('project_id', sa.Uuid(), nullable=False),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column('code', sa.Text(), nullable=False),
        sa.Column('environment', sa.String(length=30), nullable=False),
        sa.Column('dataset_ids', sa.JSON(), nullable=False),
        sa.Column('timeout_s', sa.Integer(), nullable=False),
        sa.Column('memory_gb', sa.Float(), nullable=False),
        sa.Column('created_by', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['created_by'], ['users.id']),
        sa.ForeignKeyConstraint(['project_id'], ['projects.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_scripts_project_id'), 'scripts', ['project_id'], unique=False)
    op.add_column('deployments', sa.Column('key_prefix', sa.String(length=16), nullable=False, server_default=''))
    op.add_column('deployments', sa.Column('requests', sa.Integer(), nullable=False, server_default='0'))
    op.add_column('deployments', sa.Column('last_used_at', sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column('deployments', 'last_used_at')
    op.drop_column('deployments', 'requests')
    op.drop_column('deployments', 'key_prefix')
    op.drop_index(op.f('ix_scripts_project_id'), table_name='scripts')
    op.drop_table('scripts')
