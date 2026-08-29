"""RAG engine.

Orchestrates the whole flow:

1. ``index()`` — discover+load documents, chunk, embed, persist to the vector store.
2. ``ask()``  — embed the question, retrieve top-k chunks, generate an answer that
   is grounded in those chunks and cites their sources.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..config import Config
from ..embeddings.provider import EmbeddingProvider
from ..ingest.chunker import split_text
from ..ingest.loader import Document, load_all
from ..llm.client import LLMClient
from ..store.vector_store import DocumentStore, RetrievalResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a precise assistant that answers strictly from the provided "
    "document excerpts. Base every claim on those excerpts. If the excerpts do "
    "not contain the answer, say clearly that the information is not in the "
    "documents. Cite the [source] of each fact inline (e.g. [report.pdf]). "
    "Do not invent facts or mention documents that were not provided."
)


@dataclass
class AskResult:
    """The outcome of a single Q&A."""

    answer: str
    sources: list[str]
    evidence: list[RetrievalResult] = field(default_factory=list)


class RagEngine:
    """Indexes documents and answers questions over them."""

    def __init__(
        self,
        config: Config,
        embeddings: EmbeddingProvider,
        llm: LLMClient,
        store: DocumentStore,
    ):
        self.config = config
        self._embeddings = embeddings
        self._llm = llm
        self._store = store

    # ---------------------------------------------------------------- index --
    def index(self) -> int:
        """Load, chunk, and embed every document; persist to the store.

        Returns the number of chunks inserted.
        """

        if not self.config.doc_dir.exists():
            logger.warning("Nothing to index: %s does not exist", self.config.doc_dir)
            return 0

        # Skip files whose checksum is unchanged since the last index.
        known: dict[str, str] = {}
        if not self.config.force_reindex:
            known = self._load_checksums()

        documents = [
            doc
            for doc in load_all(self.config.doc_dir)
            if self._is_new_or_changed(doc, known)
        ]

        if not documents:
            logger.info("Corpus is up to date; nothing to re-embed.")
            if self.config.force_reindex:
                self._store.reset()
            return 0

        if self.config.force_reindex:
            self._store.reset()

        ids: list[str] = []
        embeddings: list[list[float]] = []
        texts: list[str] = []
        metas: list[dict] = []
        checksums: list[tuple[str, str]] = []  # (id, md5)

        for doc in documents:
            for chunk in self._chunk_document(doc):
                cid = f"{doc.source}::{chunk.index}"
                ids.append(cid)
                texts.append(chunk.text)
                metas.append({"source": doc.source, "path": str(doc.path)})
                checksums.append((cid, self._md5(chunk.text)))

        logger.info("Embedding %d chunks...", len(ids))
        embeddings = self._embeddings.embed(texts)

        self._store.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
        self._save_checksums(checksums)
        return len(ids)

    # ---------------------------------------------------------------- ask ---
    def ask(self, question: str, top_k: int | None = None) -> AskResult:
        k = top_k or self.config.top_k
        question_embedding = self._embeddings.embed_one(question)
        evidence = self._store.query(question_embedding, top_k=k)

        if not evidence:
            return AskResult(
                answer=(
                    "I could not find anything relevant in the indexed documents. "
                    "Please index some documents first (e.g. `privdoc index`)."
                ),
                sources=[],
            )

        context = self._render_context(evidence)
        sources = self._unique_sources(evidence)
        prompt = f"""
DOCUMENTS (excerpts originating from: {", ".join(sources)}):
{context}

QUESTION (answer using the excerpts only):
{question}
""".strip()

        answer = self._llm.complete(SYSTEM_PROMPT, prompt)
        return AskResult(answer=answer, sources=sources, evidence=evidence)

    # ------------------------------------------------------------- helpers --
    def _chunk_document(self, doc: Document):
        return split_text(
            doc.text,
            doc.source,
            chunk_size=self.config.chunk_size,
            overlap=self.config.chunk_overlap,
        )

    @staticmethod
    def _render_context(evidence: list[RetrievalResult]) -> str:
        blocks = []
        for i, r in enumerate(evidence, start=1):
            blocks.append(f"[{i}] (source: {r.source})\n{r.text}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _unique_sources(evidence: list[RetrievalResult]) -> list[str]:
        seen: list[str] = []
        for r in evidence:
            if r.source not in seen:
                seen.append(r.source)
        return seen

    # ---------------------------------------------------------- change-track --
    def _checksum_path(self):
        return self.config.index_dir / "chunks.md5"

    def _load_checksums(self) -> dict[str, str]:
        path = self._checksum_path()
        if not path.exists():
            return {}
        out: dict[str, str] = {}
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    cid, md5 = line.split("\t", 1)
                    out[cid] = md5
        except OSError:  # pragma: no cover - best-effort
            pass
        return out

    def _save_checksums(self, checksums: list[tuple[str, str]]) -> None:
        path = self._checksum_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["\t".join((cid, md5)) for cid, md5 in checksums]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _md5(text: str) -> str:
        import hashlib

        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def _is_new_or_changed(self, doc: Document, known: dict[str, str]) -> bool:
        if not known:
            return True
        for chunk in self._chunk_document(doc):
            cid = f"{doc.source}::{chunk.index}"
            if known.get(cid) != self._md5(chunk.text):
                return True
        return False
