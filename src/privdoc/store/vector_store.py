"""Chroma-backed document store.

Persists embedded chunks so that once a corpus is indexed you can run many queries
without re-embedding anything. The index lives on local disk.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """One retrieved chunk together with its score and citation info."""

    text: str
    source: str
    score: float


class DocumentStore:
    """Thin wrapper around a persistent Chroma collection."""

    def __init__(self, index_dir: Path, collection_name: str):
        import chromadb  # optional dependency (``privdoc[store]``)

        index_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(index_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(self, vector: list[float], top_k: int) -> list[RetrievalResult]:
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        retrieved: list[RetrievalResult] = []
        for doc, meta, dist in zip(docs, metas, dists, strict=True):
            # Chroma cosine distance is in [0, 2]; convert to a similarity score.
            similarity = 1.0 - float(dist)
            retrieved.append(
                RetrievalResult(
                    text=doc,
                    source=str(meta.get("source", "unknown")),
                    score=similarity,
                )
            )
        return retrieved

    def reset(self) -> None:
        """Delete every row in the collection (used for full reindex)."""
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.create_collection(
            name=self._collection.name,
            metadata={"hnsw:space": "cosine"},
        )
