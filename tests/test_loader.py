"""Tests for document discovery and text loading (uses tmp files, no heavy deps)."""

from pathlib import Path

from privdoc.ingest.loader import (
    discover_files,
    load_all,
    load_document,
)


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def test_discover_filters_unsupported_and_hidden(tmp_path):
    _write(tmp_path, "a.md", "# hello")
    _write(tmp_path, "b.png", "not-text")  # unsupported ext
    _write(tmp_path, ".hidden.txt", "no")  # hidden file
    _write(tmp_path, "sub/c.txt", "deep")
    _write(tmp_path, ".privdoc/index/junk.bin", "junk")  # runtime dir ignored

    files = discover_files(tmp_path)
    names = {p.name for p in files}
    assert {"a.md", "c.txt"} == names


def test_load_text_multiple_encodings(tmp_path):
    p = _write(tmp_path, "hello.txt", "你好，世界")
    doc = load_document(p)
    assert "你好" in doc.text


def test_load_all_skips_broken(tmp_path):
    good = _write(tmp_path, "good.md", "fine")
    bad = tmp_path / "corrupt.pdf"
    bad.write_bytes(b"\xff\xd8not a real pdf")
    docs = load_all(tmp_path)
    assert [Path(d.path) for d in docs] == [good]
    assert not [d for d in docs if "corrupt" in d.source]
