"""Configuration for PrivDoc.

All knobs have sensible local-first defaults. The only thing most users need to
change is the model names, and even those default to widely-available Ollama tags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Default local directory that holds documents to index.
DEFAULT_DOC_DIR = Path.home() / "Documents" / "privdoc"

#: Default directory where the vector index is persisted.
DEFAULT_INDEX_DIR = Path("./.privdoc/index")

#: Primary on-disk collection inside Chroma.
DEFAULT_COLLECTION = "documents"


@dataclass
class OllamaConfig:
    """Connection settings for a local Ollama server."""

    base_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    llm_model: str = "qwen2.5:7b"
    chat_endpoint: str = "/api/chat"
    embed_endpoint: str = "/api/embeddings"
    timeout_seconds: float = 120.0


@dataclass
class Config:
    """Top-level runtime configuration for a PrivDoc session."""

    doc_dir: Path = DEFAULT_DOC_DIR
    index_dir: Path = DEFAULT_INDEX_DIR
    collection_name: str = DEFAULT_COLLECTION
    ollama: OllamaConfig = field(default_factory=OllamaConfig)

    #: If True, force a full reindex of all documents (ignore persisted index).
    force_reindex: bool = False

    #: Chunking knobs.
    chunk_size: int = 800
    chunk_overlap: int = 120

    #: RAG retrieval knobs.
    top_k: int = 5

    #: When set, queries go to this remote chat-completions-compatible endpoint
    #: instead of the local Ollama server. Leave empty for full local operation.
    remote_llm_base_url: str = ""
    remote_llm_api_key: str = ""

    @classmethod
    def from_cli(cls, doc_dir: str | None, index_dir: str | None) -> Config:
        """Build a Config, applying CLI overrides on top of defaults."""
        cfg = cls()
        if doc_dir:
            cfg.doc_dir = Path(doc_dir).expanduser().resolve()
        if index_dir:
            cfg.index_dir = Path(index_dir).expanduser().resolve()
        return cfg
