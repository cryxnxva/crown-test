"""Unit tests for rag_service.chunker.

The chunker is pure logic (no vector/embedding deps), so every test runs fast
and deterministic. Sizes are passed explicitly to stay independent from the
environment's RAG_* variables.
"""

from __future__ import annotations

import pytest

from rag_service.chunker import Chunker
from rag_service.schemas import Document


def chunker(chunk_size: int = 800, chunk_overlap: int = 150) -> Chunker:
    return Chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


# --- input validation ------------------------------------------------------


def test_empty_text_raises():
    with pytest.raises(ValueError, match="empty"):
        chunker().split_text("")


def test_whitespace_only_raises():
    with pytest.raises(ValueError, match="empty"):
        chunker().split_text(" \n\t ")


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError, match="smaller"):
        Chunker(chunk_size=10, chunk_overlap=10)


def test_negative_overlap_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        Chunker(chunk_size=10, chunk_overlap=-1)


# --- basic behaviour -------------------------------------------------------


def test_single_short_paragraph_is_one_chunk():
    text = "Простое короткое предложение."
    assert chunker(chunk_size=800, chunk_overlap=150).split_text(text) == [text]


def test_short_text_ignores_overlap():
    text = "Один абзац, который целиком помещается в один чанк."
    assert chunker(chunk_size=800, chunk_overlap=150).split_text(text) == [text]


def test_max_chunk_length_respected():
    text = "абзац с разными словами, которые не повторяются." * 60
    chunks = chunker(chunk_size=100, chunk_overlap=10).split_text(text)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 100 + 10


# --- overlap ---------------------------------------------------------------


def test_overlap_repeats_previous_tail():
    text = ("слово " * 500).strip()
    chunks = chunker(chunk_size=200, chunk_overlap=20).split_text(text)
    assert len(chunks) > 1
    # Every base chunk here is >= chunk_overlap, so each overlap prefix is
    # exactly the last 20 chars of the previous (base) chunk...
    for previous, current in zip(chunks, chunks[1:]):
        assert current.startswith(previous[-20:])
    # ...and dropping that prefix reconstructs the input losslessly.
    stripped = [chunks[0]] + [c[20:] for c in chunks[1:]]
    assert " ".join(stripped) == text


def test_no_overlap_when_zero():
    text = ("слово " * 500).strip()
    chunks = chunker(chunk_size=200, chunk_overlap=0).split_text(text)
    assert len(chunks) > 1
    # Every internal chunk is a single-space word sequence, so joining with
    # one space reproduces the input exactly.
    assert " ".join(chunks) == text


def test_no_overlap_when_single_chunk():
    text = "короткий текст"
    assert chunker(chunk_size=200, chunk_overlap=20).split_text(text) == [text]


# --- boundary preferences --------------------------------------------------


def test_paragraphs_are_kept_whole():
    first = "А" * 200
    second = "Б" * 200
    text = f"{first}\n\n{second}"
    chunks = chunker(chunk_size=300, chunk_overlap=0).split_text(text)
    assert chunks == [first, second]


def test_paragraphs_kept_with_overlap():
    first = "А" * 200
    second = "Б" * 200
    text = f"{first}\n\n{second}"
    chunks = chunker(chunk_size=300, chunk_overlap=50).split_text(text)
    assert chunks[0] == first
    assert chunks[1] == first[-50:] + second


def test_oversized_word_is_raw_cut():
    # "икс" * 2000 = 6000 characters with no whitespace. The token cannot be
    # split on word boundaries, so it is raw-cut into 7x800 + 1x400 chars.
    text = "икс" * 2000
    chunks = chunker(chunk_size=800, chunk_overlap=0).split_text(text)
    assert len(chunks) == 8
    assert all(len(c) == 800 for c in chunks[:7])
    assert len(chunks[-1]) == 400
    assert "".join(chunks) == text


def test_sentence_boundaries_split_long_paragraph():
    text = "Первое предложение об интеграции. " * 40
    chunks = chunker(chunk_size=150, chunk_overlap=0).split_text(text)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 150


def test_sentence_boundary_preference():
    text = "Первое предложение об интеграции. " * 20
    chunks = chunker(chunk_size=150, chunk_overlap=0).split_text(text)
    assert len(chunks) > 1
    assert all(c.rstrip().endswith((".", "!", "?")) for c in chunks)


def test_abbreviations_are_not_split():
    text = "Принёс бумагу, ручку и т.д. и т.п. и сел."
    units = chunker(chunk_size=200, chunk_overlap=0)._normalize_units(text)
    assert units == [text]


def test_crlf_line_endings():
    text = "Первая строка.\r\n\r\nВторая строка."
    units = chunker(chunk_size=200, chunk_overlap=0)._normalize_units(text)
    assert units == ["Первая строка.", "Вторая строка."]


def test_multi_paragraph_roundtrip_no_overlap():
    text = "Первый абзац.\n\nВторой абзац, подлиннее.\n\nТретий."
    chunks = chunker(chunk_size=200, chunk_overlap=0).split_text(text)
    # Paragraphs are re-joined with a single newline (whitespace normalised).
    assert "\n".join(chunks) == text.replace("\n\n", "\n")


def test_oversized_word_with_overlap():
    text = "икс" * 2000
    chunks = chunker(chunk_size=800, chunk_overlap=150).split_text(text)
    assert len(chunks) == 8
    assert len(chunks[0]) == 800
    assert all(len(c) == 800 + 150 for c in chunks[1:-1])
    assert len(chunks[-1]) == 550
    assert "".join([chunks[0]] + [c[150:] for c in chunks[1:]]) == text


def test_max_overlap_allowed():
    text = "икс" * 1000  # 3000 chars, no whitespace -> raw-cut base chunks
    chunks = chunker(chunk_size=50, chunk_overlap=49).split_text(text)
    assert len(chunks) == 3000 // 50
    assert all(len(c) <= 50 + 49 for c in chunks)
    assert "".join([chunks[0]] + [c[49:] for c in chunks[1:]]) == text


# --- chunk_document --------------------------------------------------------


def test_chunk_document_builds_schemas():
    doc = Document(title="Тест", content=("абзац один.\n\n" + "слова "*200).strip())
    chunks = chunker(chunk_size=300, chunk_overlap=30).chunk_document(doc, "doc-1")
    assert len(chunks) > 1
    assert all(c.document_id == "doc-1" for c in chunks)
    assert all(c.metadata["title"] == "Тест" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_ids_are_sequential():
    doc = Document(title="Т", content="абзац.\n\n" + "слово " * 300)
    chunks = chunker(chunk_size=200, chunk_overlap=0).chunk_document(doc, "d")
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].chunk_id == "d#chunk0000"


def test_chunk_document_preserves_source_metadata():
    doc = Document(title="Т", content="контент", source="docs/guide.txt")
    (chunk,) = chunker().chunk_document(doc, "d")
    assert chunk.metadata["source"] == "docs/guide.txt"
    assert chunk.metadata["characters"] == len(chunk.text)
