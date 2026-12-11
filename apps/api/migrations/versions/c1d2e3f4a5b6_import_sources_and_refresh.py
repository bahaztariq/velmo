"""URL, SQL and S3 imports, with scheduled refresh

Revision ID: c1d2e3f4a5b6
Revises: b4c7d9e2f1a3
Create Date: 2026-12-11 02:00:00

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'c1d2e3f4a5b6'
down_revision: Union[str, Sequence[str], None] = 'b4c7d9e2f1a3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        for v in ("url", "sql", "s3"):
            op.execute(f"ALTER TYPE import_source ADD VALUE IF NOT EXISTS '{v}'")
    op.add_column('dataset_imports', sa.Column('secret', sa.Text(), nullable=True))
    op.add_column('dataset_imports', sa.Column('refresh_hours', sa.Integer(), nullable=True))
    op.add_column('dataset_imports', sa.Column('next_refresh_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('dataset_imports', sa.Column('last_refresh_at', sa.DateTime(timezone=True), nullable=True))
    op.create_index(op.f('ix_dataset_imports_next_refresh_at'), 'dataset_imports', ['next_refresh_at'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_dataset_imports_next_refresh_at'), table_name='dataset_imports')
    for c in ('last_refresh_at', 'next_refresh_at', 'refresh_hours', 'secret'):
        op.drop_column('dataset_imports', c)
