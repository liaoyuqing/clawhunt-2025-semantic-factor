from __future__ import annotations

from app.semantic.backfill import plan_backfill, run_backfill
from app.semantic.cache import ensure_company_vector
from app.semantic.models import CompanyTextVector
from conftest import FIXED_TIME, make_company


def test_plan_marks_a_company_without_a_vector_as_missing(session) -> None:
    company = make_company(session)
    plan = plan_backfill(session)
    assert [(item.company_id, item.reason) for item in plan] == [(company.id, "missing")]


def test_backfill_computes_missing_vectors(session, gateway, config) -> None:
    company = make_company(session)
    report = run_backfill(session, gateway, config)
    assert report == {"scanned": 1, "planned": 1, "computed": 1, "failed": 0}
    row = session.query(CompanyTextVector).one()
    assert row.company_id == company.id


def test_plan_marks_a_changed_intro_as_stale(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营")
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    company.intro = "跨境供应链金融与结算"
    session.flush()
    plan = plan_backfill(session)
    assert [(item.company_id, item.reason) for item in plan] == [(company.id, "stale")]


def test_backfill_recomputes_stale_vectors(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营")
    first = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    old_hash = first.row.text_hash
    company.intro = "跨境供应链金融与结算"
    session.flush()
    report = run_backfill(session, gateway, config)
    assert report["computed"] == 1
    session.expire_all()
    row = session.query(CompanyTextVector).one()
    assert row.text_hash != old_hash


def test_backfill_skips_a_fresh_vector(session, gateway, config) -> None:
    company = make_company(session)
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    report = run_backfill(session, gateway, config)
    assert report == {"scanned": 0, "planned": 0, "computed": 0, "failed": 0}
    assert len(gateway.calls) == 1


def test_backfill_honours_the_limit(session, gateway, config) -> None:
    for index in range(3):
        make_company(session, name=f"Fictional member {index}", intro=f"产业空间运营 {index}")
    report = run_backfill(session, gateway, config, limit=2)
    assert report["scanned"] == 3
    assert report["planned"] == 2
    assert report["computed"] == 2
    assert session.query(CompanyTextVector).count() == 2


def test_plan_flags_a_model_version_change_as_stale(session, gateway, config) -> None:
    company = make_company(session)
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    plan = plan_backfill(session, model_version="stub-sem-v2")
    assert [(item.company_id, item.reason) for item in plan] == [(company.id, "stale")]


def test_company_without_text_is_skipped_by_the_plan(session) -> None:
    make_company(session, intro="", capability_line="")
    assert plan_backfill(session) == []
