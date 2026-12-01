"""Cosine similarity to factor score mapping.

The two thresholds come from SemanticConfig (environment variables). The
requirement is literal: cosine at or below low scores 0, cosine at or above
high scores 1, and the closed interval [low, high] is linear. The endpoints therefore
take the linear branch and land on exactly 0 and 1. Scores are quantised to
six decimals so that boundary values stay exact across platforms.
"""
from __future__ import annotations

import math

from .config import SemanticConfig

SCORE_PRECISION = 6


def mapping_branch(cosine: float, low: float = 0.30, high: float = 0.85) -> str:
    """Return ``below_low``, ``linear`` or ``above_high`` for one cosine."""
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"invalid band: low={low!r} high={high!r}")
    value = float(cosine)
    if not math.isfinite(value):
        raise ValueError(f"cosine must be finite, got {cosine!r}")
    if value < low:
        return "below_low"
    if value > high:
        return "above_high"
    return "linear"


def similarity_to_score(cosine: float, low: float = 0.30, high: float = 0.85) -> float:
    """Map cosine to a score in [0, 1] with a linear band.

    cosine < low returns 0, cosine > high returns 1, and every value in the
    closed interval [low, high] follows (cosine - low) / (high - low); the
    two endpoints take that linear branch and evaluate to exactly 0 and 1.
    """
    branch = mapping_branch(cosine, low, high)
    value = float(cosine)
    if branch == "below_low":
        return 0.0
    if branch == "above_high":
        return 1.0
    return round((value - low) / (high - low), SCORE_PRECISION)


def score_with_config(cosine: float, config: SemanticConfig) -> float:
    """Convenience wrapper that uses the configured thresholds."""
    return similarity_to_score(cosine, config.low, config.high)
