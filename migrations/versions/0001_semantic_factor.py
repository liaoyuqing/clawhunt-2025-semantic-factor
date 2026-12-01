"""Create the semantic factor tables.

Revision ID: 0001_semantic_factor
Revises:
Create Date: 2026-12-01

The four business tables carry the unified fields (id UUID, org_id,
site_id, created_at, created_by, updated_at, deleted_at). Candidate text
vectors live in real pgvector columns whose width comes from
SEM_VECTOR_DIM (1536 by default), so a vector of a different width is
rejected by the database as well as by the application.
"""
from __future__ import annotations

import os

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

from app.semantic.schema import ensure_vector_extension

revision = "0001_semantic_factor"
down_revision = None
branch_labels = None
depends_on = None

VECTOR_DIM = int(os.environ.get("SEM_VECTOR_DIM", "1536"))
ZERO_UUID = "00000000-0000-4000-8000-000000000000"


def _audit_columns() -> list[sa.Column]:
    return [
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("org_id", sa.String(36), nullable=False, server_default=ZERO_UUID),
        sa.Column("site_id", sa.String(36), nullable=False, server_default=ZERO_UUID),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("created_by", sa.String(64), nullable=False, server_default="system"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    ]


def upgrade() -> None:
    ensure_vector_extension(op.get_bind())

    op.create_table(
        "companies",
        *_audit_columns(),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("intro", sa.Text(), nullable=False, server_default=""),
        sa.Column("capability_line", sa.String(200), nullable=False, server_default=""),
        sa.Column("intro_updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("capability_updated_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "supply_items",
        *_audit_columns(),
        sa.Column("company_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("description_updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["company_id"], ["companies.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_supply_items_company", "supply_items", ["company_id"])

    op.create_table(
        "company_text_vectors",
        *_audit_columns(),
        sa.Column("company_id", sa.Uuid(), nullable=False),
        sa.Column("text_hash", sa.String(64), nullable=False),
        sa.Column("field_used", sa.String(64), nullable=False),
        sa.Column("field_updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("embedding", Vector(VECTOR_DIM), nullable=False),
        sa.ForeignKeyConstraint(["company_id"], ["companies.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("company_id", name="uq_company_text_vector_company"),
    )

    op.create_table(
        "supply_text_vectors",
        *_audit_columns(),
        sa.Column("supply_item_id", sa.Uuid(), nullable=False),
        sa.Column("text_hash", sa.String(64), nullable=False),
        sa.Column("field_used", sa.String(64), nullable=False),
        sa.Column("field_updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("embedding", Vector(VECTOR_DIM), nullable=False),
        sa.ForeignKeyConstraint(["supply_item_id"], ["supply_items.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("supply_item_id", name="uq_supply_text_vector_item"),
    )


def downgrade() -> None:
    op.drop_table("supply_text_vectors")
    op.drop_table("company_text_vectors")
    op.drop_index("ix_supply_items_company", table_name="supply_items")
    op.drop_table("supply_items")
    op.drop_table("companies")
