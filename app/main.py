"""FastAPI surface for the semantic similarity factor.

The endpoint returns a score and its evidence for the best candidates of
one demand. It never returns a vector and never sends anything outside the
platform; results belong in the AI review queue for human confirmation.
"""
from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from .semantic.config import SemanticConfig
from .semantic.gateway import DeterministicStubGateway, HttpEmbeddingGateway
from .semantic.scoring import score_candidates


class ScoreRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    description: str = Field(default="", max_length=4000)
    kind: Literal["supply_item", "company"] = "supply_item"
    limit: int = Field(default=20, ge=1, le=500)


def create_app(session_factory=None, gateway=None, config: SemanticConfig | None = None) -> FastAPI:
    """Build the app; tests inject the session factory and the stub gateway."""
    cfg = config or SemanticConfig.from_env()
    if session_factory is None:
        url = os.environ.get("SEM_DATABASE_URL", "").strip()
        if not url:
            raise RuntimeError("SEM_DATABASE_URL is required to start the API")
        engine = create_engine(url, pool_pre_ping=True, future=True)
        session_factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    if gateway is None:
        if cfg.gateway_url:
            gateway = HttpEmbeddingGateway(
                cfg.gateway_url,
                api_key=cfg.gateway_key,
                dim=cfg.dim,
                model_version=cfg.model_version,
            )
        else:
            gateway = DeterministicStubGateway(
                dim=cfg.dim, model_version=cfg.model_version
            )

    app = FastAPI(title="semantic similarity factor", version="1.0.0")

    @app.get("/healthz")
    def healthz() -> dict:
        return {
            "status": "ok",
            "factor": "semantic_similarity",
            "low": cfg.low,
            "high": cfg.high,
            "dim": cfg.dim,
            "model_version": gateway.model_version,
        }

    @app.post("/api/v1/match/semantic/score")
    def score(request: ScoreRequest) -> dict:
        with session_factory() as session:
            results = score_candidates(
                session,
                request.title,
                request.description,
                gateway,
                cfg,
                kind=request.kind,
                limit=request.limit,
            )
        return {
            "factor": "semantic_similarity",
            "thresholds": {"low": cfg.low, "high": cfg.high},
            "count": len(results),
            "results": [result.as_dict() for result in results],
        }

    return app


if os.environ.get("SEM_DATABASE_URL", "").strip():
    app = create_app()
