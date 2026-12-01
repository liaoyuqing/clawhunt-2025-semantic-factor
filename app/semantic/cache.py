"""Candidate text vector cache.

A cache row is keyed by the candidate id and stores the hash of the text it
was computed from, the field that supplied the text, that field update time
and the computation time. A read is a hit only when the hash, the field and
the model version still match; otherwise the vector is recomputed.
"""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import SemanticConfig
from .gateway import EmbeddingGateway
from .models import (
    Company,
    CompanyTextVector,
    SupplyItem,
    SupplyTextVector,
    utcnow,
)

COMPANY_INTRO_FIELD = "company.intro"
SUPPLY_DESCRIPTION_FIELD = "supply_item.description"


class NoTextSourceError(Exception):
    """The candidate has no usable source text for this factor.

    Deliberately not a ValueError: callers that want to skip such a
    candidate must say so explicitly instead of swallowing every value
    error that a text builder might raise.
    """


class SemanticDimensionError(ValueError):
    """The gateway width and the configured width disagree."""


@dataclass(frozen=True)
class CacheResult:
    row: CompanyTextVector | SupplyTextVector
    status: str  # hit | miss | recomputed | unchanged


def text_hash(text: str) -> str:
    normalised = " ".join(text.split()).casefold()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def company_text(company: Company) -> tuple[str, str, datetime]:
    """Return (text, field_used, field_updated_at) for a company candidate."""
    intro = (company.intro or "").strip()
    if not intro:
        # The capability line may enrich the vector text, but it is never a
        # source field of its own: AC3 only admits company.intro here.
        raise NoTextSourceError(f"company {company.id} has no intro")
    parts = [intro]
    capability = (company.capability_line or "").strip()
    if capability:
        parts.append(capability)
    stamps = [company.intro_updated_at]
    if capability and company.capability_updated_at is not None:
        stamps.append(company.capability_updated_at)
    updated = max(stamps) if stamps else (company.updated_at or utcnow())
    return "\n".join(parts), COMPANY_INTRO_FIELD, updated


def supply_text(item: SupplyItem) -> tuple[str, str, datetime]:
    """Return (text, field_used, field_updated_at) for a supply candidate."""
    if item.description and item.description.strip():
        return item.description.strip(), SUPPLY_DESCRIPTION_FIELD, item.description_updated_at
    raise NoTextSourceError(f"supply item {item.id} has no description")


def _embed(gateway: EmbeddingGateway, config: SemanticConfig, text: str) -> list[float]:
    if gateway.dim != config.dim:
        raise SemanticDimensionError(
            f"gateway width {gateway.dim} does not match SEM_VECTOR_DIM {config.dim}"
        )
    vector = gateway.embed([text])[0]
    if len(vector) != config.dim:
        raise SemanticDimensionError(
            f"gateway returned width {len(vector)}, expected {config.dim}"
        )
    return [float(value) for value in vector]


def _live_company_vector(session: Session, company_id: uuid.UUID) -> CompanyTextVector | None:
    return session.scalar(
        select(CompanyTextVector).where(
            CompanyTextVector.company_id == company_id,
            CompanyTextVector.deleted_at.is_(None),
        )
    )


def _live_supply_vector(session: Session, item_id: uuid.UUID) -> SupplyTextVector | None:
    return session.scalar(
        select(SupplyTextVector).where(
            SupplyTextVector.supply_item_id == item_id,
            SupplyTextVector.deleted_at.is_(None),
        )
    )


def ensure_company_vector(
    session: Session,
    company_id: uuid.UUID,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
    now: datetime | None = None,
) -> CacheResult:
    """Read-through cache: hit, miss or recompute after a text change."""
    company = session.get(Company, company_id)
    if company is None or company.deleted_at is not None:
        raise LookupError(f"company {company_id} does not exist")
    text, field_used, field_updated_at = company_text(company)
    digest = text_hash(text)
    row = _live_company_vector(session, company_id)
    if (
        row is not None
        and row.text_hash == digest
        and row.field_used == field_used
        and row.model_version == gateway.model_version
    ):
        if row.field_updated_at != field_updated_at:
            row.field_updated_at = field_updated_at
            session.flush()
        return CacheResult(row, "hit")
    vector = _embed(gateway, config, text)
    status = "miss" if row is None else "recomputed"
    if row is None:
        row = CompanyTextVector(company_id=company_id)
    row.text_hash = digest
    row.field_used = field_used
    row.field_updated_at = field_updated_at
    row.computed_at = now or utcnow()
    row.model_version = gateway.model_version
    row.embedding = vector
    session.add(row)
    session.flush()
    return CacheResult(row, status)


def recompute_company_vector(
    session: Session,
    company_id: uuid.UUID,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
    now: datetime | None = None,
) -> CacheResult:
    """Event path: recompute only when the text actually changed."""
    company = session.get(Company, company_id)
    if company is None or company.deleted_at is not None:
        raise LookupError(f"company {company_id} does not exist")
    text, field_used, field_updated_at = company_text(company)
    digest = text_hash(text)
    row = _live_company_vector(session, company_id)
    if row is not None and row.text_hash == digest and row.field_used == field_used:
        return CacheResult(row, "unchanged")
    vector = _embed(gateway, config, text)
    status = "recomputed" if row is not None else "miss"
    if row is None:
        row = CompanyTextVector(company_id=company_id)
    row.text_hash = digest
    row.field_used = field_used
    row.field_updated_at = field_updated_at
    row.computed_at = now or utcnow()
    row.model_version = gateway.model_version
    row.embedding = vector
    session.add(row)
    session.flush()
    return CacheResult(row, status)


def ensure_supply_vector(
    session: Session,
    item_id: uuid.UUID,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
    now: datetime | None = None,
) -> CacheResult:
    item = session.get(SupplyItem, item_id)
    if item is None or item.deleted_at is not None:
        raise LookupError(f"supply item {item_id} does not exist")
    text, field_used, field_updated_at = supply_text(item)
    digest = text_hash(text)
    row = _live_supply_vector(session, item_id)
    if (
        row is not None
        and row.text_hash == digest
        and row.field_used == field_used
        and row.model_version == gateway.model_version
    ):
        if row.field_updated_at != field_updated_at:
            row.field_updated_at = field_updated_at
            session.flush()
        return CacheResult(row, "hit")
    vector = _embed(gateway, config, text)
    status = "miss" if row is None else "recomputed"
    if row is None:
        row = SupplyTextVector(supply_item_id=item_id)
    row.text_hash = digest
    row.field_used = field_used
    row.field_updated_at = field_updated_at
    row.computed_at = now or utcnow()
    row.model_version = gateway.model_version
    row.embedding = vector
    session.add(row)
    session.flush()
    return CacheResult(row, status)
