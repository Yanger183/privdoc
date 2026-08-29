"""Tests for the RAG engine using fake embeddings / LLM / store (no local server needed)."""


import pytest

from privdoc.config import Config
from privdoc.rag.engine import RagEngine


class FakeStore:
    def __init__(self):
        self.added = []  # (ids, docs, metas)
        self._docs = []
        self._metas = []

    def add(self, ids, embeddings, documents, metadatas):
        self.added.append(list(ids))
        self._docs.extend(documents)
        self._metas.extend(metadatas)

    def query(self, vector, top_k):
        return [
            type("R", (), {"text": "Alpaca count is 42.", "source": "facts.md", "score": 0.99})(),
            type("R", (), {"text": "Llamas are peaceful.", "source": "facts.md", "score": 0.90})(),
        ][:top_k]

    def count(self):
        return len(self._docs)

    def reset(self):
        self._docs = []
        self._metas = []


class EmptyStore(FakeStore):
    def query(self, vector, top_k):
        return []


class FakeEmbeddings:
    dimension = 4

    def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_one(self, text):
        return [0.1, 0.2, 0.3, 0.4]


class FakeLLM:
    def __init__(self):
        self.last_prompt = None

    def complete(self, system, user, temperature=0.2):
        self.last_prompt = user
        return "The answer is 42, per facts.md."


@pytest.fixture
def config(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "facts.md").write_text(
        "Alpaca count is 42.\n\nLlamas are peaceful and south american.\n",
        encoding="utf-8",
    )
    return Config(
        doc_dir=tmp_path / "docs",
        index_dir=tmp_path / "index",
        force_reindex=False,
        chunk_size=800,
        chunk_overlap=120,
        top_k=5,
    )


def test_index_then_up_to_date(tmp_path, config):
    store = FakeStore()
    engine = RagEngine(config, FakeEmbeddings(), FakeLLM(), store)

    assert engine.index() > 0  # first pass embeds
    assert store.added
    assert (config.index_dir / "chunks.md5").exists()

    assert engine.index() == 0  # second pass: nothing changed


def test_ask_grounds_answer_and_cites(config):
    store = FakeStore()
    llm = FakeLLM()
    engine = RagEngine(config, FakeEmbeddings(), llm, store)
    engine.index()

    result = engine.ask("How many alpacas?")
    assert "42" in result.answer
    assert "facts.md" in result.sources
    assert [e.source for e in result.evidence] == ["facts.md", "facts.md"]
    # The LLM prompt must mention the source so it can cite it.
    assert "facts.md" in llm.last_prompt


def test_ask_with_empty_store(config):
    engine = RagEngine(config, FakeEmbeddings(), FakeLLM(), EmptyStore())
    result = engine.ask("anything")
    assert result.sources == []
    assert "could not find" in result.answer.lower()
