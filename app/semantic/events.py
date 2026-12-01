"""Text-change events that keep the company vector cache fresh.

The CRM publishes one event when a company intro or capability line is
edited. The subscriber recomputes the cached vector inside the same
transaction, so a later scoring read never sees a stale vector. Publishing
an event for unchanged text is a no-op (no gateway call).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from sqlalchemy.orm import Session

from .cache import CacheResult, recompute_company_vector
from .config import SemanticConfig
from .gateway import EmbeddingGateway
from .models import Company, utcnow


@dataclass(frozen=True)
class CompanyTextChanged:
    company_id: uuid.UUID
    changed_fields: tuple[str, ...]
    occurred_at: datetime


Handler = Callable[[Session, CompanyTextChanged], CacheResult]


class CompanyVectorRecomputeHandler:
    """Subscriber that recomputes the cached vector for one company."""

    def __init__(self, gateway: EmbeddingGateway, config: SemanticConfig) -> None:
        self.gateway = gateway
        self.config = config

    def __call__(self, session: Session, event: CompanyTextChanged) -> CacheResult:
        return recompute_company_vector(
            session,
            event.company_id,
            self.gateway,
            self.config,
            now=event.occurred_at,
        )


class EventBus:
    """Minimal synchronous dispatcher keyed by event type."""

    def __init__(self) -> None:
        self._handlers: dict[type, list[Handler]] = {}

    def subscribe(self, event_type: type, handler: Handler) -> None:
        self._handlers.setdefault(event_type, []).append(handler)

    def publish(self, session: Session, event: CompanyTextChanged) -> CacheResult | None:
        results = [
            handler(session, event)
            for handler in self._handlers.get(type(event), [])
        ]
        return results[-1] if results else None


def update_company_intro(
    session: Session,
    company_id: uuid.UUID,
    intro: str,
    bus: EventBus,
    now: datetime | None = None,
) -> CacheResult | None:
    """Apply an intro edit and publish the change event in one transaction."""
    company = session.get(Company, company_id)
    if company is None or company.deleted_at is not None:
        raise LookupError(f"company {company_id} does not exist")
    stamp = now or utcnow()
    company.intro = intro
    company.intro_updated_at = stamp
    session.flush()
    event = CompanyTextChanged(company_id, ("intro",), stamp)
    return bus.publish(session, event)
