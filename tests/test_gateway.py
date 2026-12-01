from __future__ import annotations

import json
import math

import pytest

from app.semantic.gateway import (
    DeterministicStubGateway,
    GatewayError,
    HttpEmbeddingGateway,
)


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def test_stub_is_deterministic_across_instances() -> None:
    left = DeterministicStubGateway(dim=32, model_version="stub-sem-v1")
    right = DeterministicStubGateway(dim=32, model_version="stub-sem-v1")
    assert left.embed(["产业空间运营"]) == right.embed(["产业空间运营"])


def test_stub_normalises_whitespace_and_case() -> None:
    gateway = DeterministicStubGateway(dim=16)
    first = gateway.embed(["Semantic  Matching"])[0]
    second = gateway.embed([" semantic matching "])[0]
    assert first == second


def test_stub_vectors_are_unit_length_and_wide() -> None:
    gateway = DeterministicStubGateway(dim=64)
    vector = gateway.embed(["产业园招商与资源对接"])[0]
    assert len(vector) == 64
    assert _norm(vector) == pytest.approx(1.0, abs=1e-9)
    assert all(math.isfinite(value) for value in vector)


def test_stub_vectors_are_stable_for_the_empty_string() -> None:
    gateway = DeterministicStubGateway(dim=32)
    first = gateway.embed([""])[0]
    second = DeterministicStubGateway(dim=32).embed([""])[0]
    assert first == second
    assert len(first) == 32


def test_stub_records_each_batch() -> None:
    gateway = DeterministicStubGateway(dim=8)
    gateway.embed(["one", "two"])
    assert gateway.calls == [["one", "two"]]


def test_stub_rejects_non_positive_width() -> None:
    with pytest.raises(ValueError):
        DeterministicStubGateway(dim=0)


def test_http_gateway_sends_the_s5_contract_and_sorts_rows() -> None:
    captured: dict = {}

    def transport(url: str, payload: dict, headers: dict) -> bytes:
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        body = {
            "data": [
                {"index": 1, "embedding": [0.0, 2.0, 0.0]},
                {"index": 0, "embedding": [1.0, 0.0, 0.0]},
            ]
        }
        return json.dumps(body).encode("utf-8")

    gateway = HttpEmbeddingGateway(
        "https://gateway.example.invalid/v1",
        api_key="test-key",
        dim=3,
        transport=transport,
    )
    vectors = gateway.embed(["first", "second"])
    assert captured["url"] == "https://gateway.example.invalid/v1/embeddings"
    assert captured["payload"] == {"model": "stub-sem-v1", "input": ["first", "second"]}
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert vectors == [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]


def test_http_gateway_rejects_a_wrong_width() -> None:
    def transport(url: str, payload: dict, headers: dict) -> bytes:
        return json.dumps({"data": [{"index": 0, "embedding": [0.1, 0.2]}]}).encode("utf-8")

    gateway = HttpEmbeddingGateway("https://gateway.example.invalid", dim=3, transport=transport)
    with pytest.raises(GatewayError, match="width 2"):
        gateway.embed(["one"])


def test_http_gateway_rejects_a_malformed_body() -> None:
    def transport(url: str, payload: dict, headers: dict) -> bytes:
        return b"{\"unexpected\": true}"

    gateway = HttpEmbeddingGateway("https://gateway.example.invalid", dim=3, transport=transport)
    with pytest.raises(GatewayError, match="unexpected embedding payload"):
        gateway.embed(["one"])


def test_http_gateway_requires_a_base_url() -> None:
    with pytest.raises(ValueError):
        HttpEmbeddingGateway("   ")
