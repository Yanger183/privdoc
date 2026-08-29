"""Text chunking.

Splits a document into overlapping chunks that respect paragraph boundaries as
much as possible. Overlap preserves context across chunk seams, which materially
improves retrieval quality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PARAGRAPH_SPLIT = re.compile(r"\n{2,}")


@dataclass
class Chunk:
    """A slice of a document ready to be embedded."""

    index: int
    text: str
    source: str


def split_text(text: str, source: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Split ``text`` into overlapping chunks anchored at paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    paragraphs = [p.strip() for p in PARAGRAPH_SPLIT.split(text) if p.strip()]
    if not paragraphs:
        return []

    # 1. Group paragraphs into buffers no larger than ``chunk_size``.
    buffers: list[str] = []
    buffer = ""
    for para in paragraphs:
        # Oversized paragraph: flush the current buffer and hard-split the para.
        if len(para) > chunk_size:
            if buffer:
                buffers.append(buffer)
                buffer = ""
            buffers.extend(_hard_split(para, chunk_size, overlap))
            continue

        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            buffers.append(buffer)
            buffer = para
    if buffer:
        buffers.append(buffer)

    # 2. Reassemble into final chunks, seeding each with overlap from the tail of
    #    the previous buffer to preserve cross-boundary context.
    final_chunks: list[str] = []
    for i, body in enumerate(buffers):
        if i > 0 and overlap > 0:
            seed = buffers[i - 1][-overlap:].strip()
            text = f"{seed}\n\n{body}".strip()
            if len(text) > chunk_size:
                text = body  # overlap would blow the window; drop it.
        else:
            text = body
        final_chunks.append(text)

    return [
        Chunk(index=i, text=chunk.strip(), source=source)
        for i, chunk in enumerate(final_chunks, start=1)
    ]


def _hard_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split an oversized paragraph into fixed-size overlapping pieces."""
    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = end - overlap
    return pieces
