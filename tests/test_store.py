"""Integration tests for the real Chroma-backed store (no external server needed)."""

from privdoc.store.vector_store import DocumentStore


def test_add_and_query_persist_to_disk(tmp_path):
    store = DocumentStore(tmp_path, "docs")
    assert store.count() == 0

    store.add(
        ids=["a", "b"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        documents=["cats are domesticated felines", "dogs are loyal canines"],
        metadatas=[{"source": "a.md"}, {"source": "b.md"}],
    )
    assert store.count() == 2

    # A query near the "cats" vector should surface the cat doc first.
    results = store.query([0.9, 0.0, 0.0], top_k=2)
    assert results
    assert results[0].source == "a.md"


def test_query_returns_score_and_text(tmp_path):
    store = DocumentStore(tmp_path, "docs")
    store.add(
        ids=["x"],
        embeddings=[[0.2, 0.2]],
        documents=["helmets prevent head injuries"],
        metadatas=[{"source": "safety.md"}],
    )
    result = store.query([0.2, 0.2], top_k=1)[0]
    assert "helmets" in result.text
    assert "safety.md" == result.source
    assert 0.0 <= result.score <= 1.01


def test_reset_clears_collection(tmp_path):
    store = DocumentStore(tmp_path, "docs")
    store.add(ids=["a"], embeddings=[[0.0, 0.0]], documents=["d"], metadatas=[{"source": "s"}])
    assert store.count() == 1
    store.reset()
    assert store.count() == 0
