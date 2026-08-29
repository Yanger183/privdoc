"""Document loading.

Loaders turn files into plain text plus metadata. Supported formats:

- ``.pdf``  (via ``pypdf``)
- ``.docx`` (via ``python-docx``)
- ``.txt`` / ``.md`` / ``.rst`` (plain text)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

#: Supported extensions -> loader id.
LOADER_BY_EXT: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "text",
    ".md": "text",
    ".markdown": "text",
    ".rst": "text",
}

#: Formats we know about but choose to ignore while traversing.
IGNORED_NAMES = {
    ".git",
    ".privdoc",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
}

EXCLUDED_PREFIXES = (".", "_")


@dataclass
class Document:
    """A single extracted document."""

    path: Path
    text: str
    ext: str = ""

    @property
    def source(self) -> str:
        """A stable, human-readable source id used for citation tracking."""
        try:
            return str(self.path.relative_to(self.path.anchor))
        except ValueError:
            return str(self.path)


def discover_files(root: Path) -> list[Path]:
    """Recursively yield supported document files under ``root``."""
    if not root.exists():
        logger.warning("Document directory does not exist: %s", root)
        return []

    found: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in LOADER_BY_EXT:
            continue
        if any(part in IGNORED_NAMES for part in path.parts):
            continue
        # Skip hidden / temp files.
        if path.name.startswith(EXCLUDED_PREFIXES):
            continue
        found.append(path)
    return sorted(found)


def load_document(path: Path) -> Document:
    """Load a single file into a :class:`Document`."""
    ext = path.suffix.lower()
    loader = LOADER_BY_EXT.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext}")

    if loader == "text":
        text = _load_text(path)
    elif loader == "pdf":
        text = _load_pdf(path)
    elif loader == "docx":
        text = _load_docx(path)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unhandled loader: {loader}")

    return Document(path=path, text=text, ext=ext)


def load_all(root: Path) -> list[Document]:
    """Discover and load every supported document under ``root``."""
    documents: list[Document] = []
    for file_path in discover_files(root):
        try:
            documents.append(load_document(file_path))
            logger.info("Loaded %s", file_path)
        except Exception as exc:  # keep going even if one file is broken
            logger.warning("Skipping %s: %s", file_path, exc)
    return documents


def _load_text(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    # Last resort: decode lossily rather than crash.
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    import pypdf  # installed via project deps

    reader = pypdf.PdfReader(str(path))
    chunks: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            chunks.append(text)
    return "\n\n".join(chunks)


def _load_docx(path: Path) -> str:
    import docx  # python-docx, installed via project deps

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)
