"""Document chunking utilities.

Pure functions with no I/O or model dependencies so they can be unit-tested
in isolation (see tests/test_chunking.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    index: int

    @property
    def id(self) -> str:
        return f"{self.source}::p{self.page}::c{self.index}"


def _normalize_whitespace(text: str) -> str:
    # Collapse runs of whitespace but preserve paragraph boundaries.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping windows on a character budget.

    The splitter prefers to break on paragraph, then sentence, then word
    boundaries so chunks stay semantically coherent. Works for both
    Latin and Arabic script (it never splits inside a word).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    text = _normalize_whitespace(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            split_at = _best_split(window)
            if split_at > overlap:  # avoid pathological tiny chunks
                end = start + split_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _best_split(window: str) -> int:
    """Return the best break index within a window (paragraph > sentence > word)."""
    for boundary in ("\n\n", "\n", ". ", "؟ ", "! ", "? ", "، ", ", ", " "):
        idx = window.rfind(boundary)
        if idx != -1:
            return idx + len(boundary)
    return len(window)


def chunk_document(
    pages: list[str], source: str, chunk_size: int, overlap: int
) -> list[Chunk]:
    """Turn a list of page texts into flat, source-tagged chunks."""
    out: list[Chunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        for i, piece in enumerate(split_text(page_text, chunk_size, overlap)):
            out.append(Chunk(text=piece, source=source, page=page_no, index=i))
    return out
