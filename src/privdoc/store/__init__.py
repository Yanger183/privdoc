"""Vector storage for embedded document chunks."""

from ..store.vector_store import (  # noqa: F401  (re-export for convenience)
    DocumentStore,
    RetrievalResult,
)

__all__ = ["DocumentStore", "RetrievalResult"]
