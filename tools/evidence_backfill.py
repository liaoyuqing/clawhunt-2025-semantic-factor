"""Nightly backfill evidence: plan, recompute and no-op on a healthy corpus."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from sqlalchemy import create_engine, delete, text
from sqlalchemy.orm import sessionmaker

from app.semantic.backfill import plan_backfill, run_backfill
from app.semantic.cache import ensure_company_vector
from app.semantic.config import SemanticConfig
from app.semantic.gateway import DeterministicStubGateway
from app.semantic.models import Company, CompanyTextVector

OLD = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
NEW = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)


def main() -> int:
    engine = create_engine(os.environ["SEM_DATABASE_URL"], future=True)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    config = SemanticConfig.from_env()
    gateway = DeterministicStubGateway(dim=config.dim, model_version=config.model_version)
    with factory() as session:
        session.execute(text("TRUNCATE company_text_vectors, supply_text_vectors, supply_items, companies CASCADE"))
        missing = Company(name="虚构会员企业-缺失", intro="虚构简介：产业空间运营。", intro_updated_at=OLD)
        stale = Company(name="虚构会员企业-过期", intro="虚构简介：企业服务与资源对接。", intro_updated_at=OLD)
        fresh = Company(name="虚构会员企业-新鲜", intro="虚构简介：商机流转与招商服务。", intro_updated_at=OLD)
        session.add_all([missing, stale, fresh])
        session.flush()
        ensure_company_vector(session, stale.id, gateway, config, now=OLD)
        ensure_company_vector(session, fresh.id, gateway, config, now=OLD)
        stale.intro = "虚构简介：企业服务、资源对接与会员运营。"
        stale.intro_updated_at = NEW
        session.flush()
        session.commit()
        planned = plan_backfill(session, model_version=gateway.model_version)
        names = {missing.id: "missing", stale.id: "stale", fresh.id: "fresh"}
        print("plan_backfill count=%d" % len(planned))
        for item in planned:
            print("plan company=%s reason=%s" % (names[item.company_id], item.reason))
        first = run_backfill(session, gateway, config)
        print("run_backfill first=" + json.dumps(first, sort_keys=True))
        second = run_backfill(session, gateway, config)
        print("run_backfill second=" + json.dumps(second, sort_keys=True))
        session.execute(delete(CompanyTextVector).where(CompanyTextVector.company_id == missing.id))
        session.commit()
        third = plan_backfill(session, model_version=gateway.model_version)
        print("after deleting one cache row plan_backfill count=%d reason=%s" % (len(third), third[0].reason))
        assert first == {"scanned": 2, "planned": 2, "computed": 2, "failed": 0}
        assert second == {"scanned": 0, "planned": 0, "computed": 0, "failed": 0}
    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())