from __future__ import annotations

import json

from app.semantic.cache import ensure_supply_vector
from app.semantic.review_queue import ReviewQueueStub
from app.semantic.scoring import score_candidates
from conftest import FIXED_TIME, make_company, make_supply


def test_queue_payload_is_explainable_and_vector_free(session, gateway, config) -> None:
    company = make_company(session)
    for index in range(2):
        item = make_supply(
            session, company, description=f"产业空间运营与企业服务 {index}"
        )
        ensure_supply_vector(session, item.id, gateway, config, now=FIXED_TIME)
    session.commit()
    results = score_candidates(
        session, "产业园招商", "企业服务合作", gateway, config, kind="supply_item"
    )
    queue = ReviewQueueStub()
    payload = queue.submit("demand-0001", results)
    assert payload["queue"] == "ai_review"
    assert payload["requires_human_review"] is True
    assert payload["factor"] == "semantic_similarity"
    assert len(payload["results"]) == 2
    text = json.dumps(payload, ensure_ascii=False)
    assert "embedding" not in text
    assert '"vector":' not in text
    assert queue.submitted == [payload]
