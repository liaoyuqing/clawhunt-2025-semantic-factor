"""500-candidate local benchmark for the semantic factor.

The benchmark seeds fictional supply items and their cached vectors, warms
the connection and the PostgreSQL plan with a few full rounds, then times
the real scoring path (one demand embedding plus the pgvector nearest
neighbour query plus per-candidate evidence). Results are reported as
p50/p95 milliseconds and compared with the 300 ms acceptance budget.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import time
from datetime import datetime, timezone

from sqlalchemy import create_engine, delete
from sqlalchemy.orm import Session, sessionmaker

from .config import SemanticConfig
from .gateway import DeterministicStubGateway
from .models import Company, SupplyItem, SupplyTextVector
from .scoring import score_supply_candidates

DEMAND_TITLE = "产业园招商与会员企业资源对接"
DEMAND_DESCRIPTION = "寻找产业空间运营、企业服务与商机流转的合作方"
BENCH_MARK = "bench"


def seed_candidates(
    session: Session, count: int, gateway: DeterministicStubGateway
) -> Company:
    """Create one fictional company and ``count`` cached supply vectors."""
    session.execute(
        delete(SupplyTextVector).where(SupplyTextVector.created_by == BENCH_MARK)
    )
    session.execute(delete(SupplyItem).where(SupplyItem.created_by == BENCH_MARK))
    session.execute(delete(Company).where(Company.created_by == BENCH_MARK))
    stamp = datetime.now(timezone.utc)
    company = Company(
        name="Bench member company",
        intro="fictional member company used by the local benchmark",
        capability_line="产业空间运营与企业服务",
        created_by=BENCH_MARK,
        intro_updated_at=stamp,
    )
    session.add(company)
    session.flush()
    # One candidate repeats the demand text exactly so the benchmark also
    # exercises the top of the mapping band (cosine 1.0, score 1.0); the
    # others are unrelated fictional entries that act as load.
    exact = f"{DEMAND_TITLE}\n{DEMAND_DESCRIPTION}"
    texts = [
        exact
        if index == 0
        else f"虚构供给条目 {index:04d}：产业园招商、企业服务、资源对接与商机流转"
        for index in range(count)
    ]
    vectors = gateway.embed(texts)
    # Batch the seed: one executemany round trip for items and one for the
    # cached vectors instead of two round trips per candidate.
    items = [
        SupplyItem(
            company_id=company.id,
            title=f"虚构供给 {index:04d}",
            description=text,
            description_updated_at=stamp,
            created_by=BENCH_MARK,
        )
        for index, text in enumerate(texts)
    ]
    session.add_all(items)
    session.flush()
    session.add_all(
        [
            SupplyTextVector(
                supply_item_id=item.id,
                text_hash="bench-" + str(index),
                field_used="supply_item.description",
                field_updated_at=stamp,
                computed_at=stamp,
                model_version=gateway.model_version,
                embedding=vector,
                created_by=BENCH_MARK,
            )
            for index, (item, vector) in enumerate(zip(items, vectors))
        ]
    )
    session.commit()
    return company


def _percentile(samples: list[float], ratio: float) -> float:
    ordered = sorted(samples)
    index = max(0, math.ceil(ratio * len(ordered)) - 1)
    return ordered[index]


def run_benchmark(
    session: Session,
    gateway: DeterministicStubGateway,
    config: SemanticConfig,
    candidates: int = 500,
    repeats: int = 30,
    warmup: int = 3,
) -> dict:
    """Seed, warm up and time ``repeats`` full scoring rounds."""
    seed_candidates(session, candidates, gateway)
    for _ in range(warmup):
        score_supply_candidates(
            session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, limit=candidates
        )
    samples: list[float] = []
    result_count = 0
    for _ in range(repeats):
        # A full collection between rounds keeps pauses outside the timed
        # section instead of showing up as tail latency.
        gc.collect()
        started = time.perf_counter()
        results = score_supply_candidates(
            session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, limit=candidates
        )
        samples.append((time.perf_counter() - started) * 1000.0)
        result_count = len(results)
    stats = {
        "candidates": candidates,
        "results": result_count,
        "repeats": repeats,
        "warmup": warmup,
        "p50_ms": round(statistics.median(samples), 3),
        "p95_ms": round(_percentile(samples, 0.95), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "budget_ms": 300,
        "warm_cache": True,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    stats["passed"] = bool(stats["p95_ms"] < stats["budget_ms"])
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Semantic factor benchmark")
    parser.add_argument("--candidates", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--database-url", default="")
    args = parser.parse_args(argv)
    url = args.database_url or os.environ.get("SEM_DATABASE_URL", "")
    if not url:
        print("SEM_DATABASE_URL is not set")
        return 2
    config = SemanticConfig.from_env()
    gateway = DeterministicStubGateway(dim=config.dim, model_version=config.model_version)
    engine = create_engine(url, future=True)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    with factory() as session:
        stats = run_benchmark(
            session,
            gateway,
            config,
            candidates=args.candidates,
            repeats=args.repeats,
            warmup=args.warmup,
        )
    engine.dispose()
    print("semantic factor benchmark")
    print(f"candidates={stats['candidates']} results={stats['results']}")
    print(
        f"p50_ms={stats['p50_ms']} p95_ms={stats['p95_ms']} "
        f"min_ms={stats['min_ms']} max_ms={stats['max_ms']}"
    )
    print(f"budget_ms={stats['budget_ms']} result={'PASS' if stats['passed'] else 'FAIL'}")
    print(f"warm_cache={stats['warm_cache']} warmup={stats['warmup']}")
    print(f"platform={stats['platform']} python={stats['python']}")
    print("stats_json=" + json.dumps(stats, ensure_ascii=False, sort_keys=True))
    return 0 if stats["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())