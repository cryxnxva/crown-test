"""Text chunking for the RAG pipeline.

The chunker splits a document into overlapping pieces of roughly
``chunk_size`` characters, preferring paragraph and sentence boundaries so a
single idea is not torn apart. A small overlap between neighbouring chunks
keeps context that spans a boundary available to retrieval.

Behavioural notes:
- Effective chunk length is ``chunk_size + chunk_overlap``: every chunk after
  the first has the previous chunk's tail prepended. With the default config
  (400 + 100) that is 500 characters, about 100 tokens for the multilingual
  MiniLM model -- comfortably inside its 512-token window, while paragraph
  granularity keeps semantic retrieval scores sharp.
- A sentence boundary is only recognised after ``.!?…`` when the next word
  starts with a capital letter or quote, so abbreviations like ``т.д.`` and
  ``т.п.`` are not torn apart.
- A bare newline counts as a boundary, so hard-wrapped lines split
  mid-sentence; content is still preserved losslessly.

The module depends only on the standard library and ``rag_service.schemas``,
so it can be unit-tested without the heavy vector/embedding dependencies.
"""

from __future__ import annotations

import re

from rag_service.config import get_settings
from rag_service.schemas import Chunk, Document

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z«„])|\n+")
_WORD_SPLIT = re.compile(r"\s+")


def _split_oversize(piece: str, size: int) -> list[str]:
    """Split a piece longer than ``size``, preferring sentence boundaries."""
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(piece):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= size:
            pieces.append(sentence)
        else:
            pieces.extend(_hard_split(sentence, size))
    return pieces


def _hard_split(piece: str, size: int) -> list[str]:
    """Split on word boundaries, then raw-cut any single oversized word."""
    words = [word for word in _WORD_SPLIT.split(piece) if word]
    packed: list[str] = []
    current = ""
    for word in words:
        if current and len(current) + len(word) + 1 > size:
            packed.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        packed.append(current)

    final: list[str] = []
    for part in packed:
        if len(part) <= size:
            final.append(part)
        else:
            final.extend(part[i : i + size] for i in range(0, len(part), size))
    return final


class Chunker:
    """Splits documents into overlapping, retrievable chunks.

    All limits default to the service configuration and can be overridden per
    instance, which keeps unit tests independent from environment variables.
    """

    def __init__(
        self,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        settings = get_settings()
        self.chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    def split_text(self, text: str) -> list[str]:
        """Split raw text into overlapping chunk strings."""
        if not text.strip():
            raise ValueError("cannot chunk empty text")
        base = self._pack(self._normalize_units(text))
        return self._apply_overlap(base)

    def chunk_document(self, document: Document, document_id: str) -> list[Chunk]:
        """Split ``document`` into numbered chunks tagged with ``document_id``.

        Every chunk after the first records how many of its leading characters
        are overlap from the previous chunk (``overlap_len`` in metadata), so
        the answer builder can quote only the fresh part of the text.
        """
        texts = self.split_text(document.content)
        overlap = self._overlap_len() if len(texts) > 1 else 0
        base_metadata: dict[str, object] = {"title": document.title}
        if document.source:
            base_metadata["source"] = document.source
        chunks: list[Chunk] = []
        for index, text in enumerate(texts):
            metadata: dict[str, object] = {
                **base_metadata,
                "chunk_index": index,
                "characters": len(text),
            }
            if index > 0 and overlap:
                metadata["overlap_len"] = overlap
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}#chunk{index:04d}",
                    document_id=document_id,
                    index=index,
                    text=text,
                    metadata=metadata,
                )
            )
        return chunks

    def _normalize_units(self, text: str) -> list[str]:
        """Break text into units (paragraphs/sentences) of at most chunk_size."""
        units: list[str] = []
        for paragraph in _PARAGRAPH_SPLIT.split(text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if len(paragraph) <= self.chunk_size:
                units.append(paragraph)
            else:
                units.extend(_split_oversize(paragraph, self.chunk_size))
        return units

    def _pack(self, pieces: list[str]) -> list[str]:
        """Greedily join units into base chunks of at most chunk_size."""
        chunks: list[str] = []
        current: list[str] = []
        for piece in pieces:
            if current and len("\n".join(current)) + len(piece) + 1 > self.chunk_size:
                chunks.append("\n".join(current))
                current = [piece]
            else:
                current.append(piece)
        if current:
            chunks.append("\n".join(current))
        return chunks

    def _overlap_len(self) -> int:
        """Exact overlap length prepended to every chunk after the first."""
        return min(self.chunk_overlap, self.chunk_size - 1)

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Prepend the tail of the previous chunk for boundary context."""
        if len(chunks) < 2 or self.chunk_overlap == 0:
            return chunks
        overlap = self._overlap_len()
        final: list[str] = []
        for index, chunk in enumerate(chunks):
            if index == 0:
                final.append(chunk)
                continue
            final.append(chunks[index - 1][-overlap:] + chunk)
        return final
