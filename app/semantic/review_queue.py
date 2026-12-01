"""AI review queue integration point (S5-GW).

The factor only produces a score and its evidence. Every result is queued
for human confirmation; the stub below records the payload in memory so the
tests can prove the queue receives no vector and never sends anything. In
production this class is replaced by the S5-GW client.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .scoring import FactorResult


@dataclass
class ReviewQueueStub:
    queue: str = "ai_review"
    submitted: list[dict] = field(default_factory=list)

    def submit(self, demand_id: str, results: list[FactorResult]) -> dict:
        payload = {
            "queue": self.queue,
            "demand_id": demand_id,
            "factor": "semantic_similarity",
            "requires_human_review": True,
            "results": [result.as_dict() for result in results],
        }
        self.submitted.append(payload)
        return payload
