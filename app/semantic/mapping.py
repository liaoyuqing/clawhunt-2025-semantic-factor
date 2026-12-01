"""Cosine similarity to factor score mapping.

The two thresholds come from SemanticConfig (environment variables). The
band is closed at both ends: cosine equal to low scores 0, cosine equal to
high scores 1, and the band between them is linear. Scores are quantised to
six decimals so that boundary values stay exact across platforms.
"""
from __future__ import annotations

import math

from .config import SemanticConfig

SCORE_PRECISION = 6


def similarity_to_score(cosine: float, low: float = 0.30, high: float = 0.85) -> float:
    """Map cosine to a score in [0, 1] with a linear band.

    cosine <= low returns 0, cosine >= high returns 1, and values inside
    the band follow (cosine - low) / (high - low).
    """
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"invalid band: low={low!r} high={high!r}")
    value = float(cosine)
    if not math.isfinite(value):
        raise ValueError(f"cosine must be finite, got {cosine!r}")
    if value <= low:
        return 0.0
    if value >= high:
        return 1.0
    return round((value - low) / (high - low), SCORE_PRECISION)


def score_with_config(cosine: float, config: SemanticConfig) -> float:
    """Convenience wrapper that uses the configured thresholds."""
    return similarity_to_score(cosine, config.low, config.high)
