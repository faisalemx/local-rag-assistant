"""Unit tests for the chunking logic (no model / network needed)."""
from __future__ import annotations

import pytest

from src.chunking import chunk_document, split_text


def test_short_text_is_single_chunk():
    assert split_text("hello world", chunk_size=900, overlap=150) == ["hello world"]


def test_empty_text_returns_no_chunks():
    assert split_text("   \n\n  ", chunk_size=900, overlap=150) == []


def test_long_text_is_split_with_overlap():
    text = ("word " * 1000).strip()
    chunks = split_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_cover_all_words():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = split_text(text, chunk_size=120, overlap=20)
    seen = " ".join(chunks)
    for i in range(500):
        assert f"w{i}" in seen


def test_prefers_paragraph_boundary():
    para_a = "alpha " * 30
    para_b = "beta " * 30
    text = para_a.strip() + "\n\n" + para_b.strip()
    chunks = split_text(text, chunk_size=200, overlap=20)
    # The first chunk should not bleed 'beta' across the paragraph break.
    assert "beta" not in chunks[0]


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        split_text("x", chunk_size=100, overlap=100)


def test_chunk_document_tags_source_and_page():
    pages = ["first page text", "second page text"]
    chunks = chunk_document(pages, source="doc.pdf", chunk_size=900, overlap=0)
    assert chunks[0].source == "doc.pdf"
    assert chunks[0].page == 1
    assert chunks[1].page == 2
    assert chunks[0].id == "doc.pdf::p1::c0"
