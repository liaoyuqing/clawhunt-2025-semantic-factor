from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from app.semantic.cache import ensure_company_vector, ensure_supply_vector
from app.semantic.mapping import similarity_to_score
from app.semantic.models import CompanyTextVector, SupplyTextVector
from app.semantic.scoring import cosine_similarity, demand_text, score_candidates
from conftest import FIXED_TIME, make_company, make_supply

DEMAND_TITLE = "产业园招商与资源对接"
DEMAND_DESCRIPTION = "寻找产业空间运营、企业服务与商机流转的合作方"


def _seed_supplies(session, gateway, config, count: int = 3):
    company = make_company(session)
    items = []
    for index in range(count):
        item = make_supply(
            session,
            company,
            title=f"Fictional supply {index}",
            description=f"产业空间运营与企业服务 {index}",
        )
        ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
        items.append(item)
    session.commit()
    return items


def test_every_result_carries_the_evidence_keys(session, gateway, config) -> None:
    _seed_supplies(session, gateway, config)
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    assert len(results) == 3
    for result in results:
        payload = result.as_dict()["evidence"]
        assert set(payload) == {
            "field", "updated_at", "updated_at_precision", "updated_at_source", "keywords"
        }
        assert payload["field"]
        assert payload["updated_at"]
        assert payload["updated_at_precision"] == "minute"
        assert payload["updated_at_source"] == "supply_text_vectors.field_updated_at"
        assert payload["keywords"]


def test_keywords_are_shared_and_capped_at_three(session, gateway, config) -> None:
    _seed_supplies(session, gateway, config)
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    demand = demand_text(DEMAND_TITLE, DEMAND_DESCRIPTION)
    descriptions = {str(item.id): item.description for item in _all_items(session)}
    for result in results:
        keywords = result.evidence.keywords
        assert 1 <= len(keywords) <= 3
        assert len(set(keywords)) == len(keywords)
        candidate_text = descriptions[result.candidate_id].casefold()
        for keyword in keywords:
            assert keyword in demand.casefold()
            assert keyword in candidate_text


def _all_items(session):
    from app.semantic.models import SupplyItem

    return session.query(SupplyItem).all()


def test_evidence_field_name_and_update_time(session, gateway, config) -> None:
    _seed_supplies(session, gateway, config, count=1)
    result = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )[0]
    assert result.evidence.field_used == "supply_item.description"
    assert result.evidence.field_updated_at == FIXED_TIME
    assert result.evidence.as_dict()["updated_at"] == "2026-11-01T09:00:00Z"


def test_company_evidence_uses_the_intro_field(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营与企业服务")
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="company"
    )
    assert len(results) == 1
    assert results[0].candidate_kind == "company"
    assert results[0].evidence.field_used == "company.intro"
    assert results[0].evidence.field_updated_at == FIXED_TIME


def test_score_matches_the_mapping_and_results_are_sorted(session, gateway, config) -> None:
    _seed_supplies(session, gateway, config, count=4)
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    for result in results:
        assert result.score == similarity_to_score(result.cosine, config.low, config.high)


def test_results_never_expose_a_vector(session, gateway, config) -> None:
    _seed_supplies(session, gateway, config, count=1)
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    text = json.dumps([result.as_dict() for result in results], ensure_ascii=False)
    assert "embedding" not in text
    assert '"vector":' not in text


def test_empty_demand_is_rejected(session, gateway, config) -> None:
    with pytest.raises(ValueError):
        score_candidates(session, "", "", gateway, config)


def test_limit_caps_the_result_count(session, gateway, config) -> None:
    _seed_supplies(session, gateway, config, count=4)
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item", limit=2
    )
    assert len(results) == 2


def test_soft_deleted_candidates_are_excluded(session, gateway, config) -> None:
    from app.semantic.models import utcnow

    items = _seed_supplies(session, gateway, config, count=2)
    items[0].deleted_at = utcnow()
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    assert [result.candidate_id for result in results] == [str(items[1].id)]


def test_cosine_similarity_is_symmetric(session, gateway) -> None:
    left = gateway.embed(["产业空间运营"])[0]
    right = gateway.embed(["企业服务与资源对接"])[0]
    assert cosine_similarity(left, right) == pytest.approx(cosine_similarity(right, left))


def test_null_supply_vector_scores_zero_with_a_reason(session, gateway, config) -> None:
    _seed_supplies(session, gateway, config, count=1)
    row = session.query(SupplyTextVector).one()
    row.embedding = None
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    assert len(results) == 1
    result = results[0]
    assert result.cosine == 0.0
    assert result.score == 0.0
    evidence = result.as_dict()["evidence"]
    assert evidence["field"] == "supply_item.description"
    assert evidence["reason"] == "vector_missing"


def test_null_company_vector_scores_zero_with_a_reason(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营与企业服务")
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    session.commit()
    row = session.query(CompanyTextVector).one()
    row.embedding = None
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="company"
    )
    assert len(results) == 1
    assert results[0].score == 0.0
    assert results[0].as_dict()["evidence"]["reason"] == "vector_missing"


def test_capability_only_company_is_skipped_without_a_text_source(
    session, gateway, config
) -> None:
    company = make_company(session, intro="", capability_line="产业空间运营与企业服务")
    session.add(
        CompanyTextVector(
            company_id=company.id,
            text_hash="0" * 64,
            field_used="company.intro",
            field_updated_at=FIXED_TIME,
            computed_at=FIXED_TIME,
            model_version=config.model_version,
            embedding=gateway.embed(["产业空间运营"])[0],
        )
    )
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="company"
    )
    assert len(results) == 1
    result = results[0]
    assert result.score == 0.0
    evidence = result.as_dict()["evidence"]
    assert evidence["field"] == "company.intro"
    assert evidence["keywords"] == []
    assert evidence["reason"] == "no_text_source"


def test_supply_item_without_a_description_is_skipped_without_a_text_source(
    session, gateway, config
) -> None:
    company = make_company(session)
    item = make_supply(session, company, title="产业空间招商", description="")
    session.add(
        SupplyTextVector(
            supply_item_id=item.id,
            text_hash="0" * 64,
            field_used="supply_item.description",
            field_updated_at=FIXED_TIME,
            computed_at=FIXED_TIME,
            model_version=config.model_version,
            embedding=gateway.embed(["产业空间运营"])[0],
        )
    )
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    assert len(results) == 1
    result = results[0]
    assert result.score == 0.0
    evidence = result.as_dict()["evidence"]
    assert evidence["field"] == "supply_item.description"
    assert evidence["reason"] == "no_text_source"

def test_long_candidate_text_marks_truncation_in_evidence(
    session, gateway, config
) -> None:
    company = make_company(session)
    description = "产业空间运营" * 1000
    item = make_supply(session, company, title="长文本供给", description=description)
    ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )
    assert len(results) == 1
    evidence = results[0].as_dict()["evidence"]
    assert evidence["text_truncated"] is True
    assert evidence["original_chars"] == len(description)
    assert 0 <= len(evidence["keywords"]) <= 3

def test_evidence_time_is_truncated_to_minute_in_utc_but_the_column_keeps_precision(
    session, gateway, config
) -> None:
    stored_time = datetime(2026, 12, 1, 16, 5, 37, 123456, tzinfo=timezone(timedelta(hours=8)))
    company = make_company(session)
    item = make_supply(
        session,
        company,
        title="Fictional precise timestamp",
        description="产业空间运营与企业服务",
        description_updated_at=stored_time,
    )
    ensure_supply_vector(session, item.id, gateway, config, now=stored_time)
    session.commit()

    result = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item"
    )[0]
    payload = result.evidence.as_dict()
    assert payload["updated_at"] == "2026-12-01T08:05:00Z"
    assert payload["updated_at_precision"] == "minute"
    assert payload["updated_at_source"] == "supply_text_vectors.field_updated_at"

    session.expire_all()
    row = session.query(SupplyTextVector).filter_by(supply_item_id=item.id).one()
    assert row.field_updated_at.astimezone(timezone.utc) == stored_time.astimezone(timezone.utc)
    assert row.field_updated_at.microsecond == 123456
