"""Tests for the Ollama HTTP clients using mocked transports (no server needed)."""

import httpx
import pytest

from privdoc.config import OllamaConfig
from privdoc.embeddings.provider import OllamaEmbeddingProvider
from privdoc.llm.client import OllamaClient


def _patch_client(monkeypatch, handler):
    """Make the module-level ``httpx.Client`` use a mock transport."""
    real_client = httpx.Client  # capture the genuine class before patching

    def factory(*args, **kwargs):
        kwargs.setdefault("transport", httpx.MockTransport(handler))
        return real_client(*args, **kwargs)

    monkeypatch.setattr("privdoc.embeddings.provider.httpx.Client", factory)
    monkeypatch.setattr("privdoc.llm.client.httpx.Client", factory)


def test_ollama_embedding_parses_response(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]]})

    _patch_client(monkeypatch, handler)
    provider = OllamaEmbeddingProvider(OllamaConfig(), dimension=3)
    vectors = provider.embed(["hello"])
    assert len(vectors) == 1
    assert [float(x) for x in vectors[0]] == pytest.approx([0.1, 0.2, 0.3])


def test_ollama_chat_parses_response(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.read().decode()
        return httpx.Response(200, json={"message": {"content": " 42  "}})

    _patch_client(monkeypatch, handler)
    client = OllamaClient(OllamaConfig(llm_model="testmodel"))
    reply = client.complete(system="s", user="q")
    assert reply == "42"  # stripped
    assert "testmodel" in captured["body"]


def test_ollama_error_raises(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    _patch_client(monkeypatch, handler)
    from privdoc.embeddings.provider import EmbeddingError

    with pytest.raises(EmbeddingError):
        OllamaEmbeddingProvider(OllamaConfig(), dimension=3).embed(["x"])
