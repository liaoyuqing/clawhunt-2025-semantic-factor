"""Shared fixtures.

The suite runs against a real PostgreSQL 16 database with pgvector, taken
from SEM_TEST_DATABASE_URL. The schema is built once per session with the
shipped Alembic migration, and every test starts from empty tables.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[1]
DSN = os.environ.get("SEM_TEST_DATABASE_URL", "").strip()
TEST_DIM = int(os.environ.get("SEM_VECTOR_DIM", "1536"))
TEST_MODEL = "stub-sem-v1"
FIXED_TIME = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)

os.environ.setdefault("SEM_VECTOR_DIM", str(TEST_DIM))
os.environ.setdefault("SEM_MODEL_VERSION", TEST_MODEL)


def pytest_configure(config) -> None:
    if not DSN.startswith("postgresql"):
        raise pytest.UsageError(
            "SEM_TEST_DATABASE_URL must point at a PostgreSQL 16 database "
            "with the pgvector extension; see README.md"
        )


@pytest.fixture(scope="session")
def pg_engine():
    engine = create_engine(DSN, future=True)
    os.environ["SEM_DATABASE_URL"] = DSN
    os.environ["SEM_VECTOR_DIM"] = str(TEST_DIM)
    with engine.begin() as connection:
        for table in (
            "supply_text_vectors",
            "company_text_vectors",
            "supply_items",
            "companies",
            "alembic_version",
        ):
            connection.execute(text(f'DROP TABLE IF EXISTS "{table}" CASCADE'))
    command.upgrade(Config(str(REPO_ROOT / "alembic.ini")), "head")
    yield engine
    engine.dispose()


@pytest.fixture()
def engine(pg_engine):
    with pg_engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE supply_text_vectors, company_text_vectors, "
                "supply_items, companies RESTART IDENTITY CASCADE"
            )
        )
    yield pg_engine


@pytest.fixture()
def session(engine):
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    with factory() as active:
        yield active


@pytest.fixture()
def gateway():
    from app.semantic.gateway import DeterministicStubGateway

    return DeterministicStubGateway(dim=TEST_DIM, model_version=TEST_MODEL)


@pytest.fixture()
def config():
    from app.semantic.config import SemanticConfig

    return SemanticConfig(low=0.30, high=0.85, dim=TEST_DIM, model_version=TEST_MODEL)


def make_company(
    session,
    *,
    name: str = "Fictional member company",
    intro: str = "产业空间运营与企业服务",
    capability_line: str = "",
    intro_updated_at: datetime | None = None,
):
    from app.semantic.models import Company

    company = Company(
        name=name,
        intro=intro,
        capability_line=capability_line,
        intro_updated_at=intro_updated_at or FIXED_TIME,
        capability_updated_at=(intro_updated_at or FIXED_TIME) if capability_line else None,
    )
    session.add(company)
    session.flush()
    return company


def make_supply(
    session,
    company,
    *,
    title: str | None = None,
    description: str = "产业园招商 企业服务 资源对接",
    description_updated_at: datetime | None = None,
):
    from app.semantic.models import SupplyItem

    item = SupplyItem(
        company_id=company.id,
        title=title or f"Fictional supply {uuid.uuid4().hex[:8]}",
        description=description,
        description_updated_at=description_updated_at or FIXED_TIME,
    )
    session.add(item)
    session.flush()
    return item
