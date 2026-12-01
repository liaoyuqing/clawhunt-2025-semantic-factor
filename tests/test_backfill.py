from __future__ import annotations

import json

from app.semantic.backfill import main, plan_backfill, run_backfill
from app.semantic.cache import NoTextSourceError, ensure_company_vector
from app.semantic.models import Company, CompanyTextVector
from conftest import FIXED_TIME, make_company


def test_plan_marks_a_company_without_a_vector_as_missing(session) -> None:
    company = make_company(session)
    plan = plan_backfill(session)
    assert [(item.company_id, item.reason) for item in plan.items] == [
        (company.id, "missing")
    ]
    assert plan.scanned == 1
    assert plan.skipped_no_text == 0


def test_backfill_computes_missing_vectors(session, gateway, config) -> None:
    company = make_company(session)
    report = run_backfill(session, gateway, config)
    assert report == {
        "scanned": 1,
        "recomputed": 1,
        "skipped_stale": 0,
        "skipped_no_text": 0,
        "failed": 0,
    }
    row = session.query(CompanyTextVector).one()
    assert row.company_id == company.id


def test_plan_marks_a_changed_intro_as_stale(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营")
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    company.intro = "跨境供应链金融与结算"
    session.flush()
    plan = plan_backfill(session)
    assert [(item.company_id, item.reason) for item in plan.items] == [
        (company.id, "stale")
    ]


def test_backfill_recomputes_stale_vectors(session, gateway, config) -> None:
    company = make_company(session, intro="产业空间运营")
    first = ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    old_hash = first.row.text_hash
    company.intro = "跨境供应链金融与结算"
    session.flush()
    report = run_backfill(session, gateway, config)
    assert report["recomputed"] == 1
    session.expire_all()
    row = session.query(CompanyTextVector).one()
    assert row.text_hash != old_hash


def test_backfill_skips_a_fresh_vector(session, gateway, config) -> None:
    company = make_company(session)
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    report = run_backfill(session, gateway, config)
    assert report == {
        "scanned": 1,
        "recomputed": 0,
        "skipped_stale": 0,
        "skipped_no_text": 0,
        "failed": 0,
    }
    assert len(gateway.calls) == 1


def test_backfill_honours_the_limit(session, gateway, config) -> None:
    for index in range(3):
        make_company(session, name=f"Fictional member {index}", intro=f"产业空间运营 {index}")
    report = run_backfill(session, gateway, config, limit=2)
    assert report["scanned"] == 3
    assert report["recomputed"] == 2
    assert report["skipped_stale"] == 1
    assert session.query(CompanyTextVector).count() == 2


def test_plan_flags_a_model_version_change_as_stale(session, gateway, config) -> None:
    company = make_company(session)
    ensure_company_vector(session, company.id, gateway, config, now=FIXED_TIME)
    plan = plan_backfill(session, model_version="stub-sem-v2")
    assert [(item.company_id, item.reason) for item in plan.items] == [
        (company.id, "stale")
    ]


def test_company_without_text_is_skipped_by_the_plan(session) -> None:
    make_company(session, intro="", capability_line="")
    plan = plan_backfill(session)
    assert plan.items == []
    assert plan.scanned == 1
    assert plan.skipped_no_text == 1


def test_no_text_error_is_not_a_value_error() -> None:
    # A broad "except ValueError" must not silently swallow this signal.
    assert not issubclass(NoTextSourceError, ValueError)


def test_backfill_continues_over_500_companies_with_one_without_text(
    session, gateway, config
) -> None:
    companies = [
        Company(
            name=f"Fictional member {index:03d}",
            intro=f"产业空间运营 企业服务 资源对接 {index:03d}",
            intro_updated_at=FIXED_TIME,
        )
        for index in range(499)
    ]
    companies.append(
        Company(
            name="Fictional member without intro",
            intro="   ",
            capability_line="只填写了能力标签",
            intro_updated_at=FIXED_TIME,
        )
    )
    session.add_all(companies)
    session.flush()
    report = run_backfill(session, gateway, config)
    assert report == {
        "scanned": 500,
        "recomputed": 499,
        "skipped_stale": 0,
        "skipped_no_text": 1,
        "failed": 0,
    }
    assert session.query(CompanyTextVector).count() == 499


def test_cli_exits_zero_when_every_company_lacks_text(
    session, monkeypatch, capsys
) -> None:
    session.add_all(
        [
            Company(name="Fictional no intro one", intro="", intro_updated_at=FIXED_TIME),
            Company(name="Fictional no intro two", intro="  ", intro_updated_at=FIXED_TIME),
        ]
    )
    session.commit()
    monkeypatch.setenv("SEM_DATABASE_URL", session.bind.url.render_as_string(hide_password=False))
    code = main([])
    assert code == 0
    out = capsys.readouterr().out.strip()
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    report = json.loads(lines[0])
    assert report == {
        "scanned": 2,
        "recomputed": 0,
        "skipped_stale": 0,
        "skipped_no_text": 2,
        "failed": 0,
    }
