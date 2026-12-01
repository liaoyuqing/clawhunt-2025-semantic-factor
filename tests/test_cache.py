from __future__ import annotations

import math
from datetime import timedelta

import pytest

from app.semantic.cache import (
    NoTextSourceError,
    SemanticDimensionError,
    company_text,
    ensure_company_vector,
    ensure_supply_vector,
    text_hash,
)
from app.semantic.config import SemanticConfig
from app.semantic.gateway import DeterministicStubGateway
from app.semantic.models import CompanyTextVector, SupplyTextVector
from conftest import FIXED_TIME, make_company, make_supply


def _norm(vector) -> float:
    return math.sqrt(sum(float(value) * float(value) for value in vector))


def test_first_read_is_a_miss_and_stores_the_vector(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营与企业服务")
    result = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    assert result.status == "miss"
    assert result.row.field_used == "company.intro"
    assert result.row.computed_at == FIXED_TIME
    assert result.row.text_hash == text_hash(company_text(company)[0])
    assert len(result.row.embedding) == config.dim
    assert _norm(result.row.embedding) == pytest.approx(1.0, abs=1e-6)
    assert len(gateway.calls) == 1


def test_second_read_is_a_hit_and_calls_no_gateway(session, gateway, config) -> None:
    company = make_company(session)
    first = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    second = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    assert first.status == "miss"
    assert second.status == "hit"
    assert len(gateway.calls) == 1


def test_intro_change_recomputes_on_the_next_read(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营")
    first = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    old_hash = first.row.text_hash
    company.intro = "跨境供应链金融与结算"
    company.intro_updated_at = FIXED_TIME + timedelta(days=2)
    session.flush()
    second = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME + timedelta(days=2))
    assert second.status == "recomputed"
    assert second.row.text_hash != old_hash
    assert second.row.field_updated_at == FIXED_TIME + timedelta(days=2)
    assert len(gateway.calls) == 2


def test_hit_refreshes_the_field_timestamp_without_embedding(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营")
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    later = FIXED_TIME + timedelta(hours=3)
    company.intro_updated_at = later
    session.flush()
    result = ensure_company_vector(session, company.id, gateway, config, now=later)
    assert result.status == "hit"
    assert result.row.field_updated_at == later
    assert len(gateway.calls) == 1


def test_capability_only_company_is_not_a_text_source(session, gateway, config) -> None:
    company = make_company(session, intro="", capability_line="产业空间运营与企业服务")
    with pytest.raises(NoTextSourceError, match="has no intro"):
        ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    assert session.query(CompanyTextVector).count() == 0


def test_company_with_both_fields_uses_the_latest_stamp(session, gateway, config) -> None:
    later = FIXED_TIME + timedelta(days=1)
    company = make_company(
        session,
        intro="产业空间运营",
        capability_line="企业服务与资源对接",
        intro_updated_at=FIXED_TIME,
    )
    company.capability_updated_at = later
    session.flush()
    text, field, updated = company_text(company)
    assert field == "company.intro"
    assert "企业服务与资源对接" in text
    assert updated == later


def test_supply_item_cache_uses_the_description(session, gateway, config) -> None:
    company = make_company(session)
    item = make_supply(session, company, description="产业园招商与资源对接")
    result = ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    assert result.status == "miss"
    assert isinstance(result.row, SupplyTextVector)
    assert result.row.field_used == "supply_item.description"
    second = ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    assert second.status == "hit"
    assert len(gateway.calls) == 1


def test_supply_item_without_a_description_has_no_text_source(session, gateway, config) -> None:
    company = make_company(session)
    item = make_supply(session, company, title="产业空间招商", description="")
    with pytest.raises(NoTextSourceError, match="has no description"):
        ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    assert session.query(SupplyTextVector).count() == 0


def test_a_company_without_text_raises(session, gateway, config) -> None:
    company = make_company(session, intro="", capability_line="")
    with pytest.raises(NoTextSourceError, match="has no intro"):
        ensure_company_vector(session, company.id, gateway, config)


def test_unknown_company_raises(session, gateway, config) -> None:
    import uuid

    with pytest.raises(LookupError):
        ensure_company_vector(session, uuid.uuid4(), gateway, config)


def test_width_mismatch_is_rejected_before_writing(session, config) -> None:
    company = make_company(session)
    narrow = DeterministicStubGateway(dim=64, model_version=config.model_version)
    with pytest.raises(SemanticDimensionError):
        ensure_company_vector(session, company.id, narrow, config)
    assert session.query(CompanyTextVector).count() == 0


def test_a_new_model_version_invalidates_the_cache(session, gateway, config) -> None:
    company = make_company(session)
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    upgraded = DeterministicStubGateway(dim=config.dim, model_version="stub-sem-v2")
    result = ensure_company_vector(session, company.id, upgraded, config, now=FIXED_TIME)
    assert result.status == "recomputed"
    assert result.row.model_version == "stub-sem-v2"
