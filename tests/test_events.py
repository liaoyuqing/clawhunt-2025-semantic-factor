from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select

from app.semantic.cache import ensure_company_vector
from app.semantic.events import (
    CompanyTextChanged,
    CompanyVectorRecomputeHandler,
    EventBus,
    update_company_intro,
)
from app.semantic.models import CompanyTextVector
from conftest import FIXED_TIME, make_company


def _bus(gateway, config) -> EventBus:
    bus = EventBus()
    bus.subscribe(CompanyTextChanged, CompanyVectorRecomputeHandler(gateway, config))
    return bus


def test_intro_edit_publishes_an_event_and_recomputes(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营", intro_updated_at=FIXED_TIME)
    first = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    old_hash = first.row.text_hash
    changed_at = FIXED_TIME + timedelta(days=1)
    result = update_company_intro(
        session, company.id, "企业服务与资源对接", _bus(gateway, config), now=changed_at
    )
    assert result is not None
    assert result.status == "recomputed"
    assert result.row.computed_at == changed_at
    assert result.row.field_updated_at == changed_at
    assert result.row.text_hash != old_hash
    assert len(gateway.calls) == 2


def test_recomputed_row_persists_after_a_reload(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营", intro_updated_at=FIXED_TIME)
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    changed_at = FIXED_TIME + timedelta(hours=5)
    update_company_intro(session, company.id, "跨境供应链金融", _bus(gateway, config), now=changed_at)
    session.commit()
    session.expire_all()
    row = session.scalar(
        select(CompanyTextVector).where(CompanyTextVector.company_id == company.id)
    )
    assert row is not None
    assert row.computed_at == changed_at
    assert row.field_updated_at == changed_at
    assert row.model_version == "stub-sem-v1"


def test_event_with_unchanged_text_does_not_call_the_gateway(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营", intro_updated_at=FIXED_TIME)
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    bus = _bus(gateway, config)
    result = bus.publish(
        session,
        CompanyTextChanged(company.id, ("intro",), FIXED_TIME + timedelta(minutes=5)),
    )
    assert result is not None
    assert result.status == "unchanged"
    assert len(gateway.calls) == 1


def test_publish_without_subscribers_returns_none(session) -> None:
    company = make_company(session)
    assert EventBus().publish(
        session, CompanyTextChanged(company.id, ("intro",), FIXED_TIME)
    ) is None


def test_every_subscriber_runs_and_the_last_result_is_returned(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营")
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    bus = EventBus()
    seen: list[str] = []

    def observer(active_session, event) -> None:
        seen.append(event.changed_fields[0])

    bus.subscribe(CompanyTextChanged, observer)
    bus.subscribe(CompanyTextChanged, CompanyVectorRecomputeHandler(gateway, config))
    result = update_company_intro(session, company.id, "企业服务与资源对接", bus, now=FIXED_TIME + timedelta(days=1))
    assert seen == ["intro"]
    assert result is not None and result.status == "recomputed"