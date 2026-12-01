from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.main import create_app
from app.semantic.cache import ensure_company_vector, ensure_supply_vector
from conftest import FIXED_TIME, make_company, make_supply


@pytest.fixture()
def client(engine, gateway, config):
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    return TestClient(create_app(session_factory=factory, gateway=gateway, config=config))


def test_healthz_reports_the_factor_and_thresholds(client) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["factor"] == "semantic_similarity"
    assert body["low"] == 0.30 and body["high"] == 0.85
    assert body["dim"] == 1536


def test_score_endpoint_returns_evidence_without_vectors(client, session, gateway, config) -> None:
    company = make_company(session)
    item = make_supply(session, company, description="产业空间运营与企业服务")
    ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    session.commit()
    response = client.post(
        "/api/v1/match/semantic/score",
        json={
            "title": "产业园招商与资源对接",
            "description": "寻找企业服务合作方",
            "kind": "supply_item",
            "limit": 5,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["factor"] == "semantic_similarity"
    assert body["count"] == 1
    entry = body["results"][0]
    assert set(entry) == {"candidate_id", "candidate_kind", "cosine", "score", "evidence"}
    assert set(entry["evidence"]) == {
        "field", "updated_at", "updated_at_precision", "updated_at_source", "keywords"
    }
    assert entry["evidence"]["field"] == "supply_item.description"
    assert "embedding" not in json.dumps(body)


def test_company_kind_is_supported(client, session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营与企业服务")
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    session.commit()
    response = client.post(
        "/api/v1/match/semantic/score",
        json={"title": "产业园招商", "kind": "company", "limit": 3},
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert results[0]["candidate_kind"] == "company"
    assert results[0]["evidence"]["field"] == "company.intro"


def test_empty_title_is_rejected(client) -> None:
    response = client.post("/api/v1/match/semantic/score", json={"title": ""})
    assert response.status_code == 422


def test_limit_outside_the_range_is_rejected(client) -> None:
    response = client.post(
        "/api/v1/match/semantic/score", json={"title": "产业招商", "limit": 0}
    )
    assert response.status_code == 422
