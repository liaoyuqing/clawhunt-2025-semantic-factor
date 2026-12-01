"""Nightly backfill of missing or stale company text vectors.

The job plans work by comparing every live company text hash with the hash
stored in the cache row. It then recomputes only the planned companies, so
a nightly run over a healthy corpus does no gateway work.

A company without an intro has no usable text source: it is counted as
skipped_no_text and the batch continues. Every other per-company failure is
counted as failed and also does not abort the batch.

Run it as ``python -m app.semantic.backfill --limit 500``; the database is
taken from SEM_DATABASE_URL and the gateway from SEM_GATEWAY_URL (the
deterministic stub is used when that variable is empty, e.g. in tests).
"""
from __future__ import annotations

import argparse
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from .cache import (
    NoTextSourceError,
    company_text,
    ensure_company_vector,
    text_hash,
)
from .config import SemanticConfig
from .gateway import DeterministicStubGateway, EmbeddingGateway, HttpEmbeddingGateway
from .models import Company, CompanyTextVector


@dataclass(frozen=True)
class BackfillItem:
    company_id: uuid.UUID
    reason: str  # missing | stale


@dataclass(frozen=True)
class BackfillPlan:
    """Planned work plus the counts needed for the run report."""

    items: list[BackfillItem]
    scanned: int
    skipped_no_text: int


def plan_backfill(session: Session, model_version: str | None = None) -> BackfillPlan:
    """Companies whose cached vector is absent or no longer matches the text."""
    companies = session.scalars(
        select(Company).where(Company.deleted_at.is_(None)).order_by(Company.id)
    ).all()
    rows = {
        row.company_id: row
        for row in session.scalars(
            select(CompanyTextVector).where(CompanyTextVector.deleted_at.is_(None))
        ).all()
    }
    planned: list[BackfillItem] = []
    skipped_no_text = 0
    for company in companies:
        try:
            text, field_used, _ = company_text(company)
        except NoTextSourceError:
            skipped_no_text += 1
            continue
        row = rows.get(company.id)
        if row is None:
            planned.append(BackfillItem(company.id, "missing"))
        elif (
            row.text_hash != text_hash(text)
            or row.field_used != field_used
            or row.embedding is None
        ):
            planned.append(BackfillItem(company.id, "stale"))
        elif model_version is not None and row.model_version != model_version:
            planned.append(BackfillItem(company.id, "stale"))
    return BackfillPlan(planned, len(companies), skipped_no_text)


def run_backfill(
    session: Session,
    gateway: EmbeddingGateway,
    config: SemanticConfig,
    limit: int | None = None,
    now: datetime | None = None,
) -> dict:
    """Recompute the planned vectors and return a machine-readable report.

    scanned counts every live company examined. recomputed counts vectors
    written; skipped_stale counts planned rows left for a later run because
    of --limit; skipped_no_text counts companies without an intro; failed
    counts per-company errors (the batch always continues).
    """
    plan = plan_backfill(session, model_version=gateway.model_version)
    batch = plan.items if limit is None else plan.items[:limit]
    report = {
        "scanned": plan.scanned,
        "recomputed": 0,
        "skipped_stale": len(plan.items) - len(batch),
        "skipped_no_text": plan.skipped_no_text,
        "failed": 0,
    }
    for item in batch:
        try:
            ensure_company_vector(session, item.company_id, gateway, config, now=now)
        except NoTextSourceError:
            # The intro disappeared between planning and computing.
            report["skipped_no_text"] += 1
        except Exception:
            report["failed"] += 1
        else:
            report["recomputed"] += 1
    session.commit()
    return report


def build_gateway(config: SemanticConfig) -> EmbeddingGateway:
    if config.gateway_url:
        return HttpEmbeddingGateway(
            config.gateway_url,
            api_key=config.gateway_key,
            dim=config.dim,
            model_version=config.model_version,
        )
    return DeterministicStubGateway(dim=config.dim, model_version=config.model_version)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill company text vectors")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    url = os.environ.get("SEM_DATABASE_URL", "").strip()
    if not url:
        print("SEM_DATABASE_URL is not set")
        return 2
    config = SemanticConfig.from_env()
    engine = create_engine(url, future=True)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    with factory() as session:
        report = run_backfill(session, build_gateway(config), config, limit=args.limit)
    engine.dispose()
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
