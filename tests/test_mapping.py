from __future__ import annotations

import math

import pytest

from app.semantic.config import SemanticConfig
from app.semantic.mapping import mapping_branch, score_with_config, similarity_to_score


@pytest.mark.parametrize(
    "cosine,expected",
    [
        (-0.5, 0.0),
        (0.0, 0.0),
        (0.29, 0.0),
        (0.30, 0.0),
        (0.575, 0.5),
        (0.80, 0.909091),
        (0.85, 1.0),
        (0.86, 1.0),
        (1.0, 1.0),
    ],
)
def test_default_band_points(cosine: float, expected: float) -> None:
    assert similarity_to_score(cosine) == pytest.approx(expected, abs=1e-9)


def test_band_is_closed_at_both_ends() -> None:
    assert similarity_to_score(0.30) == 0.0
    assert similarity_to_score(0.85) == 1.0
    assert similarity_to_score(0.849999) < 1.0


def test_endpoints_take_the_linear_branch() -> None:
    # The requirement says "< 0.3 -> 0, > 0.85 -> 1, linear in between", so
    # 0.30 and 0.85 must be mapped by the linear branch, not by the guards.
    assert mapping_branch(0.30) == "linear"
    assert mapping_branch(0.85) == "linear"
    assert mapping_branch(0.299999) == "below_low"
    assert mapping_branch(0.850001) == "above_high"


def test_score_is_monotonic_across_the_band() -> None:
    values = [0.0, 0.29, 0.30, 0.40, 0.50, 0.575, 0.70, 0.84, 0.85, 0.90]
    scores = [similarity_to_score(value) for value in values]
    assert scores == sorted(scores)
    assert scores[0] == 0.0 and scores[-1] == 1.0
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_custom_thresholds_map_the_middle_to_half() -> None:
    assert similarity_to_score(0.40, low=0.20, high=0.60) == 0.5
    assert similarity_to_score(0.19, low=0.20, high=0.60) == 0.0
    assert similarity_to_score(0.61, low=0.20, high=0.60) == 1.0


def test_config_thresholds_are_used_by_the_wrapper() -> None:
    config = SemanticConfig(low=0.20, high=0.60, dim=64)
    assert score_with_config(0.40, config) == 0.5


def test_thresholds_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEM_SIM_LOW", "0.10")
    monkeypatch.setenv("SEM_SIM_HIGH", "0.50")
    config = SemanticConfig.from_env()
    assert config.low == 0.10 and config.high == 0.50
    assert score_with_config(0.30, config) == 0.5


def test_invalid_bands_are_rejected() -> None:
    with pytest.raises(ValueError):
        similarity_to_score(0.5, low=0.8, high=0.2)
    with pytest.raises(ValueError):
        SemanticConfig(low=0.9, high=0.8)
    with pytest.raises(ValueError):
        SemanticConfig(low=0.1, high=1.2)


def test_non_finite_cosine_is_rejected() -> None:
    for value in (math.nan, math.inf):
        with pytest.raises(ValueError):
            similarity_to_score(value)
