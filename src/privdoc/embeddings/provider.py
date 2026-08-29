"""Abstract embedding provider + Ollama-backed implementation."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

import httpx

from ..config import OllamaConfig

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Minimal contract any embedding backend must satisfy."""

    dimension: int

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text."""

    def embed_one(self, text: str) -> list[float]:
        """Convenience wrapper for a single text."""
        vectors = self.embed([text])
        return vectors[0]


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Local embeddings via an Ollama server on ``localhost``."""

    def __init__(self, config: OllamaConfig, dimension: int = 768):
        self._config = config
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self._config.embed_model, "input": texts}
        resp = self._post(self._config.embed_endpoint, payload)
        raw = resp["embeddings"]
        # Ollama returns a list of embeddings; guard against a single flat vector.
        if raw and isinstance(raw[0], (int, float)):
            return [[float(x) for x in raw]]
        return [[float(x) for x in vec] for vec in raw]

    def _post(self, endpoint: str, payload: dict) -> dict:
        url = f"{self._config.base_url}{endpoint}"
        for attempt in range(2):
            try:
                with httpx.Client(timeout=self._config.timeout_seconds) as client:
                    r = client.post(url, json=payload)
                    r.raise_for_status()
                    return r.json()
            except httpx.HTTPError as exc:
                if attempt == 0:
                    logger.warning("Retrying after Ollama error: %s", exc)
                    time.sleep(1.0)
                    continue
                raise EmbeddingError(f"Ollama embedding failed at {url}: {exc}") from exc
        raise EmbeddingError("Unexpected embedding failure")  # pragma: no cover


class EmbeddingError(RuntimeError):
    """Raised when producing embeddings fails unrecoverably."""
