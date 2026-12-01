"""AC2 evidence: an intro change recomputes the cached company vector."""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.semantic.cache import ensure_company_vector, text_hash
from app.semantic.config import SemanticConfig
from app.semantic.events import (
    CompanyTextChanged,
    CompanyVectorRecomputeHandler,
    EventBus,
    update_company_intro,
)
from app.semantic.gateway import DeterministicStubGateway
from app.semantic.models import Company

OLD = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
NEW = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)
OLD_INTRO = "虚构会员企业，从事产业空间运营与企业服务。"
NEW_INTRO = "虚构会员企业，新增商机流转与资源对接服务。"
CAPABILITY = "产业园运营"


def main() -> int:
    engine = create_engine(os.environ["SEM_DATABASE_URL"], future=True)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    config = SemanticConfig.from_env()
    gateway = DeterministicStubGateway(dim=config.dim, model_version=config.model_version)
    with factory() as session:
        session.execute(text("TRUNCATE company_text_vectors, supply_text_vectors, supply_items, companies CASCADE"))
        company = Company(
            name="虚构会员企业甲",
            intro=OLD_INTRO,
            capability_line=CAPABILITY,
            intro_updated_at=OLD,
            capability_updated_at=OLD,
        )
        session.add(company)
        session.flush()
        first = ensure_company_vector(session, company.id, gateway, config, now=OLD)
        old_hash = first.row.text_hash
        old_computed = first.row.computed_at.isoformat()
        print("seed status=%s hash=%s computed_at=%s calls=%d" % (first.status, old_hash[:16], old_computed, len(gateway.calls)))
        bus = EventBus()
        bus.subscribe(CompanyTextChanged, CompanyVectorRecomputeHandler(gateway, config))
        result = update_company_intro(session, company.id, NEW_INTRO, bus, now=NEW)
        session.commit()
        print("after intro edit status=%s" % result.status)
        print("hash_before=%s" % old_hash[:16])
        print("hash_after =%s" % result.row.text_hash[:16])
        print("hash_changed=%s" % (old_hash != result.row.text_hash))
        print("computed_at_before=%s" % old_computed)
        print("computed_at_after =%s" % result.row.computed_at.isoformat())
        print("computed_at_advanced=%s" % (result.row.computed_at.isoformat() > old_computed))
        print("field_used=%s" % result.row.field_used)
        print("field_updated_at=%s" % result.row.field_updated_at.isoformat())
        print("field_updated_at_is_new_stamp=%s" % (result.row.field_updated_at == NEW))
        print("gateway_calls_after_edit=%d" % len(gateway.calls))
        same = bus.publish(session, CompanyTextChanged(company.id, ("intro",), NEW))
        print("republish_same_text status=%s gateway_calls=%d" % (same.status, len(gateway.calls)))
        assert result.status == "recomputed"
        assert result.row.text_hash == text_hash(NEW_INTRO + "\n" + CAPABILITY)
    engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())