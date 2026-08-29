"""Tests for the paragraph-aware chunker (pure stdlib, no external deps)."""

from privdoc.ingest.chunker import split_text


def test_empty_and_whitespace_only():
    assert split_text("", "a.txt", 800, 120) == []
    assert split_text("\n\n  \n", "a.txt", 800, 120) == []


def test_split_respects_chunk_size():
    text = "word " * 2000  # well over chunk_size
    chunks = split_text(text, "a.txt", 500, 100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)


def test_chunks_are_indexed_and_flagged():
    text = "\n\n".join(f"Paragraph {i} content here." for i in range(10))
    chunks = split_text(text, "notes.md", 100, 20)
    assert chunks
    assert all(c.source == "notes.md" for c in chunks)
    # Indices start at 1 and are strictly increasing.
    assert [c.index for c in chunks] == list(range(1, len(chunks) + 1))


def test_overlap_connects_paragraphs():
    big_paragraph = ("B " * 300).strip()
    small = "Ending note about topic."
    text = f"{big_paragraph}\n\n{small}"
    chunks = split_text(text, "f.txt", 400, 100)
    assert len(chunks) >= 2
    # The topic phrase must survive into a later chunk.
    assert any("topic" in c.text for c in chunks)


def test_single_short_paragraph():
    chunks = split_text("Just one line.", "x.txt", 800, 120)
    assert len(chunks) == 1
    assert chunks[0].text == "Just one line."


def test_invalid_parameters():
    import pytest

    with pytest.raises(ValueError):
        split_text("hi", "x", 0, 0)
    with pytest.raises(ValueError):
        split_text("hi", "x", 100, 100)  # overlap must be < chunk_size
