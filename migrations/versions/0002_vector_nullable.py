"""Allow a cache row to exist before its vector is computed.

A vector column that is still NULL is a real state (a row was reserved or
an embedding job failed); the factor must report that state as
"vector_missing" instead of crashing. The NULL distance is handled in the
application and planned as stale by the nightly backfill.

Revision ID: 0002_vector_nullable
Revises: 0001_semantic_factor
Create Date: 2026-12-01
"""
from __future__ import annotations

import os

from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0002_vector_nullable"
down_revision = "0001_semantic_factor"
branch_labels = None
depends_on = None

VECTOR_DIM = int(os.environ.get("SEM_VECTOR_DIM", "1536"))


def upgrade() -> None:
    for table in ("company_text_vectors", "supply_text_vectors"):
        op.alter_column(
            table,
            "embedding",
            existing_type=Vector(VECTOR_DIM),
            nullable=True,
        )


def downgrade() -> None:
    for table in ("company_text_vectors", "supply_text_vectors"):
        op.execute(f"DELETE FROM {table} WHERE embedding IS NULL")
        op.alter_column(
            table,
            "embedding",
            existing_type=Vector(VECTOR_DIM),
            nullable=False,
        )
