"""The semantic similarity factor.

A demand title plus description is embedded once; candidate vectors come
from the cache tables and are ordered by pgvector cosine distance inside
PostgreSQL. Each candidate yields a score and an explainable evidence block
(the source field, that field update time and up to three shared keywords).
The vector itself is never part of a result or of the evidence.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from .cache import (
    COMPANY_INTRO_FIELD,
    SUPPLY_DESCRIPTION_FIELD,
    SemanticDimensionError,
    company_text,
)
from .config import SemanticConfig
from .gateway import EmbeddingGateway
from .keywords import KeywordEvidence, shared_keyword_evidence
from .mapping import similarity_to_score
from .models import Company, CompanyTextVector, SupplyItem, SupplyTextVector

CandidateKind = Literal["supply_item", "company"]


def demand_text(title: str, description: str) -> str:
    """The text that represents one demand entry."""
    parts = [part.strip() for part in (title, description) if part and part.strip()]
    return "\n".join(parts)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Plain cosine similarity, used for single-pair checks."""
    if len(left) != len(right):
        raise ValueError(f"vector width mismatch: {len(left)} vs {len(right)}")
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0.0 or norm_right == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return max(-1.0, min(1.0, dot / (norm_left * norm_right)))


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


UPDATED_AT_PRECISION = "minute"
COMPANY_UPDATED_AT_SOURCE = "company_text_vectors.field_updated_at"
SUPPLY_UPDATED_AT_SOURCE = "supply_text_vectors.field_updated_at"


def _minute_utc(value: datetime) -> str:
    """Format an update time to whole minutes in UTC, e.g. 2026-12-01T16:05:00Z."""
    return _as_utc(value).replace(second=0, microsecond=0).isoformat().replace("+00:00", "Z")


def _updated_at_source(field_used: str) -> str:
    if field_used == SUPPLY_DESCRIPTION_FIELD:
        return SUPPLY_UPDATED_AT_SOURCE
    return COMPANY_UPDATED_AT_SOURCE


@dataclass(frozen=True)
class Evidence:
    field_used: str
    field_updated_at: datetime | None
    keywords: tuple[str, ...]
    reason: str | None = None
    text_truncated: bool = False
    original_chars: int | None = None
    truncated_bigrams: bool = False

    def as_dict(self) -> dict:
        payload = {
            "field": self.field_used,
            "updated_at": (
                _minute_utc(self.field_updated_at)
                if self.field_updated_at is not None
                else None
            ),
            "updated_at_precision": UPDATED_AT_PRECISION,
            "updated_at_source": _updated_at_source(self.field_used),
            "keywords": list(self.keywords),
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.text_truncated:
            payload["text_truncated"] = True
            payload["original_chars"] = self.original_chars
        if self.truncated_bigrams:
            payload["truncated_bigrams"] = True
        return payload


def _evidence_from_keywords(
    field_used: str,
    field_updated_at: datetime | None,
    extraction: KeywordEvidence,
    reason: str | None = None,
) -> Evidence:
    return Evidence(
        field_used=field_used,
        field_updated_at=field_updated_at,
        keywords=extraction.keywords,
        reason=reason,
        text_truncated=extraction.text_truncated,
        original_chars=(
            extraction.original_chars if extraction.text_truncated else None
        ),
        truncated_bigrams=extraction.truncated_bigrams,
    )


@dataclass(frozen=True)
class FactorResult:
    candidate_id: str
    candidate_kind: str
    cosine: float
    score: float
    evidence: Evidence

    def as_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "candidate_kind": self.candidate_kind,
            "cosine": round(self.cosine, 6),
            "score": round(self.score, 6),
            "evidence": self.evidence.as_dict(),
        }


def _query_vector(
    gateway: EmbeddingGateway, config: SemanticConfig, text: str
) -> list[float]:
    if gateway.dim != config.dim:
        raise SemanticDimensionError(
            f"gateway width {gateway.dim} does not match SEM_VECTOR_DIM {config.dim}"
        )
    vector = [float(value) for value in gateway.embed([text])[0]]
    if len(vector) != config.dim:
        raise SemanticDimensionError(
            f"gateway returned width {len(vector)}, expected {config.dim}"
        )
    return vector


def score_supply_candidates(
    session: Session,
    title: str,
    description: str,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
    limit: int = 50,
) -> list[FactorResult]:
    """Score supply item descriptions against one demand text."""
    text = demand_text(title, description)
    if not text:
        raise ValueError("demand title and description are both empty")
    query = _query_vector(gateway, config, text)
    distance = SupplyTextVector.embedding.cosine_distance(query)
    statement = (
        select(
            SupplyItem.id,
            SupplyItem.description,
            SupplyTextVector.field_updated_at,
            distance.label("distance"),
        )
        .join(SupplyItem, SupplyItem.id == SupplyTextVector.supply_item_id)
        .where(
            SupplyItem.deleted_at.is_(None),
            SupplyTextVector.deleted_at.is_(None),
        )
        .order_by(distance, SupplyItem.id)
        .limit(limit)
    )
    results: list[FactorResult] = []
    # Only the fact columns are read back: the stored vector never leaves
    # PostgreSQL, which keeps the payload small and the evidence vector-free.
    for item_id, description, field_updated_at, raw_distance in (
        session.execute(statement).all()
    ):
        if not description or not description.strip():
            results.append(
                FactorResult(
                    candidate_id=str(item_id),
                    candidate_kind="supply_item",
                    cosine=0.0,
                    score=0.0,
                    evidence=Evidence(
                        field_used=SUPPLY_DESCRIPTION_FIELD,
                        field_updated_at=field_updated_at,
                        keywords=(),
                        reason="no_text_source",
                    ),
                )
            )
            continue
        keyword_evidence = shared_keyword_evidence(text, description)
        if raw_distance is None:
            results.append(
                FactorResult(
                    candidate_id=str(item_id),
                    candidate_kind="supply_item",
                    cosine=0.0,
                    score=0.0,
                    evidence=_evidence_from_keywords(
                        SUPPLY_DESCRIPTION_FIELD,
                        field_updated_at,
                        keyword_evidence,
                        reason="vector_missing",
                    ),
                )
            )
            continue
        cosine = max(-1.0, min(1.0, 1.0 - float(raw_distance)))
        results.append(
            FactorResult(
                candidate_id=str(item_id),
                candidate_kind="supply_item",
                cosine=cosine,
                score=round(similarity_to_score(cosine, config.low, config.high), 6),
                evidence=_evidence_from_keywords(
                    SUPPLY_DESCRIPTION_FIELD, field_updated_at, keyword_evidence
                ),
            )
        )
    return results


def score_company_candidates(
    session: Session,
    title: str,
    description: str,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
    limit: int = 50,
) -> list[FactorResult]:
    """Score company intro plus capability line against one demand text."""
    text = demand_text(title, description)
    if not text:
        raise ValueError("demand title and description are both empty")
    query = _query_vector(gateway, config, text)
    distance = CompanyTextVector.embedding.cosine_distance(query)
    statement = (
        select(
            Company,
            CompanyTextVector.field_updated_at,
            distance.label("distance"),
        )
        .join(Company, Company.id == CompanyTextVector.company_id)
        .where(
            Company.deleted_at.is_(None),
            CompanyTextVector.deleted_at.is_(None),
        )
        .order_by(distance, Company.id)
        .limit(limit)
    )
    results: list[FactorResult] = []
    for company, field_updated_at, raw_distance in (
        session.execute(statement).all()
    ):
        if not (company.intro or "").strip():
            results.append(
                FactorResult(
                    candidate_id=str(company.id),
                    candidate_kind="company",
                    cosine=0.0,
                    score=0.0,
                    evidence=Evidence(
                        field_used=COMPANY_INTRO_FIELD,
                        field_updated_at=field_updated_at,
                        keywords=(),
                        reason="no_text_source",
                    ),
                )
            )
            continue
        source_text, _, _ = company_text(company)
        keyword_evidence = shared_keyword_evidence(text, source_text)
        if raw_distance is None:
            results.append(
                FactorResult(
                    candidate_id=str(company.id),
                    candidate_kind="company",
                    cosine=0.0,
                    score=0.0,
                    evidence=_evidence_from_keywords(
                        COMPANY_INTRO_FIELD,
                        field_updated_at,
                        keyword_evidence,
                        reason="vector_missing",
                    ),
                )
            )
            continue
        cosine = max(-1.0, min(1.0, 1.0 - float(raw_distance)))
        results.append(
            FactorResult(
                candidate_id=str(company.id),
                candidate_kind="company",
                cosine=cosine,
                score=round(similarity_to_score(cosine, config.low, config.high), 6),
                evidence=_evidence_from_keywords(
                    COMPANY_INTRO_FIELD, field_updated_at, keyword_evidence
                ),
            )
        )
    return results


def score_candidates(
    session: Session,
    title: str,
    description: str,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
    kind: CandidateKind = "supply_item",
    limit: int = 50,
) -> list[FactorResult]:
    """Dispatch on the candidate kind."""
    if kind == "supply_item":
        return score_supply_candidates(session, title, description, gateway, config, limit)
    if kind == "company":
        return score_company_candidates(session, title, description, gateway, config, limit)
    raise ValueError(f"unknown candidate kind: {kind}")


def score_one_company(
    session: Session,
    company_id: uuid.UUID,
    title: str,
    description: str,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
) -> FactorResult:
    """Score a single company candidate (cache row must exist)."""
    company = session.get(Company, company_id)
    if company is None:
        raise LookupError(f"company {company_id} does not exist")
    row = session.scalar(
        select(CompanyTextVector).where(CompanyTextVector.company_id == company_id)
    )
    if row is None:
        raise LookupError(f"company {company_id} has no cached vector")
    text = demand_text(title, description)
    if not text:
        raise ValueError("demand title and description are both empty")
    if not (company.intro or "").strip():
        return FactorResult(
            candidate_id=str(company.id),
            candidate_kind="company",
            cosine=0.0,
            score=0.0,
            evidence=Evidence(
                field_used=COMPANY_INTRO_FIELD,
                field_updated_at=company.intro_updated_at,
                keywords=(),
                reason="no_text_source",
            ),
        )
    source_text, _, _ = company_text(company)
    keyword_evidence = shared_keyword_evidence(text, source_text)
    if row.embedding is None:
        return FactorResult(
            candidate_id=str(company.id),
            candidate_kind="company",
            cosine=0.0,
            score=0.0,
            evidence=_evidence_from_keywords(
                COMPANY_INTRO_FIELD,
                row.field_updated_at,
                keyword_evidence,
                reason="vector_missing",
            ),
        )
    query = _query_vector(gateway, config, text)
    cosine = max(-1.0, min(1.0, cosine_similarity(query, row.embedding)))
    return FactorResult(
        candidate_id=str(company.id),
        candidate_kind="company",
        cosine=cosine,
        score=round(similarity_to_score(cosine, config.low, config.high), 6),
        evidence=_evidence_from_keywords(
            COMPANY_INTRO_FIELD, row.field_updated_at, keyword_evidence
        ),
    )
