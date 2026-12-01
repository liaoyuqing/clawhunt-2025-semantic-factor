from __future__ import annotations

import pytest
from sqlalchemy import text

from app.semantic.cache import ensure_supply_vector
from app.semantic.models import CompanyTextVector, SupplyTextVector
from app.semantic.scoring import cosine_similarity, score_candidates
from conftest import FIXED_TIME, TEST_DIM, make_company, make_supply

DEMAND_TITLE = "产业园招商与资源对接"
DEMAND_DESCRIPTION = "寻找产业空间运营与企业服务合作方"


def test_vector_columns_are_real_pgvector_columns(engine) -> None:
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT table_name, udt_name FROM information_schema.columns "
                "WHERE column_name = 'embedding' "
                "AND table_name IN ('company_text_vectors', 'supply_text_vectors')"
            )
        ).all()
    assert {row[0] for row in rows} == {"company_text_vectors", "supply_text_vectors"}
    assert all(row[1] == "vector" for row in rows)


def test_all_business_tables_carry_the_unified_fields(engine) -> None:
    expected = {
        "id",
        "org_id",
        "site_id",
        "created_at",
        "created_by",
        "updated_at",
        "deleted_at",
    }
    tables = ["companies", "supply_items", "company_text_vectors", "supply_text_vectors"]
    with engine.connect() as connection:
        for table in tables:
            rows = connection.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = :name"
                ),
                {"name": table},
            ).all()
            found = {row[0] for row in rows}
            missing = expected - found
            assert not missing, f"{table} is missing {sorted(missing)}"


def test_database_rejects_a_wrong_vector_width(session) -> None:
    from app.semantic.models import utcnow

    company = make_company(session)
    row = CompanyTextVector(
        company_id=company.id,
        text_hash="short",
        field_used="company.intro",
        field_updated_at=FIXED_TIME,
        computed_at=utcnow(),
        model_version="stub-sem-v1",
        embedding=[0.01] * 16,
    )
    session.add(row)
    with pytest.raises(Exception) as error:
        session.flush()
    assert "dimensions" in str(error.value).lower()
    session.rollback()


def test_pgvector_distance_matches_python_cosine(session, gateway, config) -> None:
    company = make_company(session)
    item = make_supply(session, company, description="产业空间运营与企业服务")
    ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    query = gateway.embed(["产业园招商与资源对接"])[0]
    distance = SupplyTextVector.embedding.cosine_distance(query)
    stored = session.query(SupplyTextVector).one()
    raw_distance = session.execute(
        text(
            "SELECT embedding <=> CAST(:query AS vector) FROM supply_text_vectors "
            "WHERE supply_item_id = :item_id"
        ),
        {"query": _vector_literal(query), "item_id": item.id},
    ).scalar_one()
    expected = cosine_similarity(query, list(stored.embedding))
    assert 1.0 - float(raw_distance) == pytest.approx(expected, abs=1e-5)
    assert float(raw_distance) == pytest.approx(1.0 - expected, abs=1e-5)


def _vector_literal(vector) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in vector) + "]"


def test_nearest_neighbour_order_matches_bruteforce(session, gateway, config) -> None:
    company = make_company(session)
    descriptions = [
        "产业空间运营与企业服务",
        "跨境供应链金融与结算",
        "园区物业管理与能耗优化",
        "企业培训与人才服务",
        "知识产权与技术转移",
        "市场推广与品牌策划",
        "法律合规与合同审查",
        "财税筹划与审计服务",
        "数字化转型与系统集成",
        "仓储物流与配送网络",
        "会议展览与活动执行",
        "投融资对接与并购顾问",
    ]
    for index, description in enumerate(descriptions):
        item = make_supply(session, company, title=f"Supply {index}", description=description)
        ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    session.commit()
    results = score_candidates(
        session, DEMAND_TITLE, DEMAND_DESCRIPTION, gateway, config, kind="supply_item", limit=5
    )
    query = gateway.embed([DEMAND_TITLE + "\n" + DEMAND_DESCRIPTION])[0]
    rows = session.query(SupplyTextVector).all()
    scored = sorted(
        ((str(row.supply_item_id), cosine_similarity(query, list(row.embedding))) for row in rows),
        key=lambda pair: (-pair[1], pair[0]),
    )
    expected_ids = [pair[0] for pair in scored[:5]]
    expected_cosines = [pair[1] for pair in scored[:5]]
    assert [result.candidate_id for result in results] == expected_ids
    assert [result.cosine for result in results] == pytest.approx(expected_cosines, abs=1e-5)


def test_pgvector_reports_the_installed_version(engine) -> None:
    with engine.connect() as connection:
        version = connection.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one()
    assert version.startswith("0.8")


def test_vector_width_matches_the_configured_dimension(engine) -> None:
    with engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'supply_text_vectors'::regclass AND attname = 'embedding'"
            )
        ).scalar_one()
    assert row == TEST_DIM
