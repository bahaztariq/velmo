"""Deployment request log and per-key rate limits

Revision ID: e3f4a5b6c7d8
Revises: d2e3f4a5b6c7
Create Date: 2026-12-11 09:00:00

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'e3f4a5b6c7d8'
down_revision: Union[str, Sequence[str], None] = 'd2e3f4a5b6c7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('deployments', sa.Column('rate_limit', sa.Integer(), nullable=True, server_default='60'))
    op.create_table(
        'deployment_requests',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('deployment_id', sa.Uuid(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('status', sa.Integer(), nullable=False),
        sa.Column('latency_ms', sa.Float(), nullable=False),
        sa.Column('rows', sa.Integer(), nullable=False),
        sa.Column('error', sa.String(length=300), nullable=False),
        sa.Column('sample', sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(['deployment_id'], ['deployments.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_deployment_requests_deployment_id'), 'deployment_requests', ['deployment_id'])
    op.create_index(op.f('ix_deployment_requests_created_at'), 'deployment_requests', ['created_at'])


def downgrade() -> None:
    op.drop_table('deployment_requests')
    op.drop_column('deployments', 'rate_limit')
