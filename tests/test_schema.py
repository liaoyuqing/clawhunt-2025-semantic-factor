from __future__ import annotations

import pytest

from app.semantic.schema import ensure_vector_extension


class _Result:
    def __init__(self, row):
        self._row = row

    def first(self):
        return self._row


class _BrokenConnection:
    def execute(self, statement):
        raise RuntimeError("permission denied to create extension")


class _MissingExtensionConnection:
    def execute(self, statement):
        return _Result(None)


def test_missing_extension_raises_an_actionable_error() -> None:
    with pytest.raises(RuntimeError, match="pgvector"):
        ensure_vector_extension(_MissingExtensionConnection())


def test_extension_creation_failure_is_wrapped() -> None:
    with pytest.raises(RuntimeError, match="pgvector"):
        ensure_vector_extension(_BrokenConnection())


def test_real_database_reports_the_extension_version(engine) -> None:
    with engine.connect() as connection:
        version = ensure_vector_extension(connection)
    assert version.startswith("0.8")
