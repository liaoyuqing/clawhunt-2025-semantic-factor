"""SQLAlchemy models for the semantic factor.

Every business table carries the platform-wide fields: id (UUID), org_id,
site_id, created_at, created_by, updated_at and deleted_at (soft delete).
Candidate text vectors live in pgvector columns whose width is deployment
configuration (SEM_VECTOR_DIM, 1536 by default).
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, String, Text, Uuid, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

ZERO_UUID = "00000000-0000-4000-8000-000000000000"
VECTOR_DIM = int(os.environ.get("SEM_VECTOR_DIM", "1536"))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class AuditMixin:
    """The unified business fields shared by every table."""

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    org_id: Mapped[str] = mapped_column(
        String(36), nullable=False, default=ZERO_UUID, server_default=ZERO_UUID
    )
    site_id: Mapped[str] = mapped_column(
        String(36), nullable=False, default=ZERO_UUID, server_default=ZERO_UUID
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    created_by: Mapped[str] = mapped_column(
        String(64), nullable=False, default="system", server_default="system"
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
        onupdate=utcnow,
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class Company(AuditMixin, Base):
    """Local projection of an S2-CRM company (fields used by this factor)."""

    __tablename__ = "companies"

    name: Mapped[str] = mapped_column(String(200), nullable=False)
    intro: Mapped[str] = mapped_column(Text, nullable=False, default="")
    capability_line: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    intro_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    capability_updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class SupplyItem(AuditMixin, Base):
    """Local projection of a supply item (description is the candidate text)."""

    __tablename__ = "supply_items"

    company_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    description_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class CompanyTextVector(AuditMixin, Base):
    """Cached embedding of a company intro plus capability line."""

    __tablename__ = "company_text_vectors"

    company_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    field_used: Mapped[str] = mapped_column(String(64), nullable=False)
    field_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(VECTOR_DIM), nullable=True
    )


class SupplyTextVector(AuditMixin, Base):
    """Cached embedding of a supply item description."""

    __tablename__ = "supply_text_vectors"

    supply_item_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("supply_items.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    field_used: Mapped[str] = mapped_column(String(64), nullable=False)
    field_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(VECTOR_DIM), nullable=True
    )
