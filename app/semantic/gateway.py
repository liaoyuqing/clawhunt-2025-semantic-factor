"""Model gateway (S5-GW) adapter.

Two implementations share one contract: embed(texts) -> list of vectors.

* DeterministicStubGateway is the offline stand-in used by the tests and the
  local benchmark. A stable SHA-256 hash of the normalised text seeds a
  counter-mode expansion to the configured width; the vector is then scaled
  to unit length. Identical text always yields an identical vector, across
  processes and machines, so every number in the evidence logs repeats.
* HttpEmbeddingGateway speaks the S5-GW request shape
  {"model": ..., "input": [...]} and reads
  {"data": [{"index": n, "embedding": [...]}]}. The endpoint and key are
  read from the environment by SemanticConfig; nothing is hard-coded.
"""
from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from typing import Callable, Protocol, Sequence

Transport = Callable[[str, dict, dict], bytes]


class GatewayError(RuntimeError):
    """Raised when the model gateway answer cannot be used."""


class EmbeddingGateway(Protocol):
    dim: int
    model_version: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


def _normalise(text: str) -> str:
    return " ".join(str(text).split()).casefold()


class DeterministicStubGateway:
    """Offline gateway with the same call shape as S5-GW."""

    def __init__(self, dim: int = 1536, model_version: str = "stub-sem-v1") -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.model_version = model_version
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = [str(text) for text in texts]
        self.calls.append(batch)
        return [self._vector(text) for text in batch]

    def _vector(self, text: str) -> list[float]:
        seed = hashlib.sha256(
            f"{self.model_version}\x1f{_normalise(text)}".encode("utf-8")
        ).digest()
        values: list[float] = []
        counter = 0
        while len(values) < self.dim:
            block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
            for offset in range(0, 32, 4):
                raw = int.from_bytes(block[offset:offset + 4], "big")
                values.append(raw / 2 ** 31 - 1.0)
            counter += 1
        values = values[: self.dim]
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]


class HttpEmbeddingGateway:
    """S5-GW HTTP adapter. The transport is injectable for tests."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        dim: int = 1536,
        model_version: str = "stub-sem-v1",
        timeout: float = 10.0,
        transport: Transport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("SEM_GATEWAY_URL is required for the HTTP gateway")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.dim = dim
        self.model_version = model_version
        self.timeout = timeout
        self._transport = transport or self._post

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        payload = {"model": self.model_version, "input": [str(t) for t in texts]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = self._transport(self.base_url + "/embeddings", payload, headers)
        try:
            body = json.loads(raw.decode("utf-8"))
            rows = sorted(body["data"], key=lambda row: row.get("index", 0))
            vectors = [row["embedding"] for row in rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise GatewayError("S5-GW returned an unexpected embedding payload") from exc
        if len(vectors) != len(texts):
            raise GatewayError(
                f"S5-GW returned {len(vectors)} vectors for {len(texts)} inputs"
            )
        for vector in vectors:
            if len(vector) != self.dim:
                raise GatewayError(
                    f"S5-GW returned width {len(vector)}, expected {self.dim}"
                )
        return vectors

    def _post(self, url: str, payload: dict, headers: dict) -> bytes:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.read()
