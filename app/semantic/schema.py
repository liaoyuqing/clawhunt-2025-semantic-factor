"""pgvector bootstrap shared by the migration and the tests."""
from __future__ import annotations

import sqlalchemy as sa

PGVECTOR_HINT = (
    "pgvector is required for the semantic factor: enable the vector "
    "extension in this PostgreSQL 16 cluster (the packaged version is 0.8) "
    "before running the migration; see the README setup section."
)


def ensure_vector_extension(connection) -> str:
    """Create the vector extension and return its version.

    Raises RuntimeError with an actionable message when the cluster cannot
    load pgvector, instead of leaving a bare driver error behind.
    """
    try:
        connection.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
    except Exception as exc:  # pragma: no cover - driver specific
        raise RuntimeError(PGVECTOR_HINT) from exc
    row = connection.execute(
        sa.text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).first()
    if row is None:
        raise RuntimeError(PGVECTOR_HINT)
    return str(row[0])
