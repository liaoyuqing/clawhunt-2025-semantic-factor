"""Runtime configuration.

Every value a deployment may tune - the two thresholds, the vector width,
the model version and the gateway endpoint - is read from the environment.
The module only defines the documented defaults.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_LOW = 0.30
DEFAULT_HIGH = 0.85
DEFAULT_DIM = 1536
DEFAULT_MODEL_VERSION = "stub-sem-v1"


def _float_env(name: str, fallback: float) -> float:
    raw = os.environ.get(name, "").strip()
    return fallback if not raw else float(raw)


def _int_env(name: str, fallback: int) -> int:
    raw = os.environ.get(name, "").strip()
    return fallback if not raw else int(raw)


@dataclass(frozen=True)
class SemanticConfig:
    """Thresholds and gateway settings for the semantic factor."""

    low: float = DEFAULT_LOW
    high: float = DEFAULT_HIGH
    dim: int = DEFAULT_DIM
    model_version: str = DEFAULT_MODEL_VERSION
    gateway_url: str = ""
    gateway_key: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError(
                "SEM_SIM_LOW and SEM_SIM_HIGH must satisfy 0 <= low < high <= 1, "
                f"got low={self.low!r} high={self.high!r}"
            )
        if not 8 <= self.dim <= 8192:
            raise ValueError(f"SEM_VECTOR_DIM must be within 8..8192, got {self.dim}")

    @classmethod
    def from_env(cls) -> "SemanticConfig":
        return cls(
            low=_float_env("SEM_SIM_LOW", DEFAULT_LOW),
            high=_float_env("SEM_SIM_HIGH", DEFAULT_HIGH),
            dim=_int_env("SEM_VECTOR_DIM", DEFAULT_DIM),
            model_version=os.environ.get("SEM_MODEL_VERSION", DEFAULT_MODEL_VERSION),
            gateway_url=os.environ.get("SEM_GATEWAY_URL", ""),
            gateway_key=os.environ.get("SEM_GATEWAY_KEY", ""),
        )
