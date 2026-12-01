from __future__ import annotations

from app.semantic.bench import _percentile, run_benchmark


def test_percentile_helper_uses_the_nearest_rank() -> None:
    samples = [4.0, 1.0, 3.0, 2.0]
    assert _percentile(samples, 0.50) == 2.0
    assert _percentile(samples, 0.95) == 4.0
    assert _percentile(samples, 0.01) == 1.0


def test_five_hundred_candidates_fit_the_300_ms_budget(session, gateway, config) -> None:
    stats = run_benchmark(session, gateway, config, candidates=500, repeats=10, warmup=2)
    assert stats["candidates"] == 500
    assert stats["results"] == 500
    assert stats["p50_ms"] < 300
    assert stats["p95_ms"] < 300
    assert stats["passed"] is True
    assert stats["warm_cache"] is True
