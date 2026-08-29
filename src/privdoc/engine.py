"""Assembly helpers: wire a fully-configured :class:`RagEngine` from a Config."""

from __future__ import annotations

import logging

from .config import Config, OllamaConfig
from .embeddings.provider import OllamaEmbeddingProvider
from .llm.client import make_llm_client
from .rag.engine import RagEngine
from .store.vector_store import DocumentStore

logger = logging.getLogger(__name__)


def build_engine(config: Config) -> RagEngine:
    """Construct and return a fully-wired RAG engine for ``config``."""
    store = DocumentStore(config.index_dir, config.collection_name)

    # Default embedding dimension is correct for ``nomic-embed-text``.
    embeddings = OllamaEmbeddingProvider(config.ollama, dimension=768)

    try:
        llm = make_llm_client(config)
    except Exception as exc:  # surface nasty config issues early with clear context
        raise RuntimeError(f"Failed to initialize LLM client: {exc}") from exc

    return RagEngine(config=config, embeddings=embeddings, llm=llm, store=store)


def enum_local_ollama_models(ollama: OllamaConfig) -> list[str]:
    """List model names reported by a running local Ollama server."""
    import httpx

    url = f"{ollama.base_url}/api/tags"
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(url)
            r.raise_for_status()
            return sorted(m["name"] for m in r.json().get("models", []))
    except httpx.HTTPError:
        logger.warning("Could not reach Ollama at %s", ollama.base_url)
        return []
