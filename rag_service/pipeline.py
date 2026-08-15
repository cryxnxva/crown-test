"""Orchestration: tie chunker, embeddings, vector store and LLM together.

This module implements the two top-level flows of the service:

- ingest:  ``Document -> Chunker -> chunks -> EmbeddingProvider -> VectorStore``
- query:   ``question -> EmbeddingProvider -> VectorStore.query -> LLMProvider``

Components can be injected as keyword arguments (used by tests and reusable
callers); without them every call uses the real, lazily-initialised singletons,
so ``import rag_service.pipeline`` stays cheap -- torch, chromadb and
sentence-transformers are pulled in only when an operation actually runs.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TypedDict

from rag_service.chunker import Chunker
from rag_service.config import get_settings
from rag_service.embeddings import EmbeddingProvider
from rag_service.llm import LLMProvider, get_llm_provider
from rag_service.schemas import Answer, Document
from rag_service.vector_store import VectorStore


class IngestResult(TypedDict):
    """Outcome of indexing a single document."""

    document_id: str
    title: str
    chunks: int


def load_document(
    path: Path,
    *,
    title: str | None = None,
    source: str | None = None,
) -> Document:
    """Read a UTF-8 text file into a :class:`Document` for ingestion."""
    try:
        content = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    content = content.strip()
    if not content:
        raise ValueError(f"file is empty: {path}")
    return Document(title=title or Path(path).stem, content=content, source=source)


def ingest_document(
    document: Document,
    *,
    chunker: Chunker | None = None,
    embeddings: EmbeddingProvider | None = None,
    store: VectorStore | None = None,
) -> IngestResult:
    """Chunk, embed and store ``document``; returns a report for the caller."""
    settings = get_settings()
    chunker = chunker or Chunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    document_id = _document_id(document.title)
    try:
        chunks = chunker.chunk_document(document, document_id=document_id)
    except ValueError as exc:
        raise ValueError(
            f"document '{document.title}' has no chunkable content"
        ) from exc
    embeddings = embeddings or EmbeddingProvider.get()
    vectors = embeddings.embed([chunk.text for chunk in chunks])
    store = store or VectorStore()
    store.add_chunks(chunks, vectors)
    return IngestResult(
        document_id=document_id, title=document.title, chunks=len(chunks)
    )


def answer(
    question: str,
    *,
    top_k: int | None = None,
    embeddings: EmbeddingProvider | None = None,
    store: VectorStore | None = None,
    llm: LLMProvider | None = None,
) -> Answer:
    """Retrieve the most relevant chunks and produce an answer from them."""
    settings = get_settings()
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    top_k = top_k if top_k is not None else settings.top_k
    embeddings = embeddings or EmbeddingProvider.get()
    query_vector = embeddings.embed([question])[0]
    store = store or VectorStore()
    chunks = store.query(
        query_vector, top_k=top_k, min_score=settings.min_score
    )
    llm = llm or get_llm_provider()
    return llm.answer(question, chunks)


def _document_id(title: str) -> str:
    """A stable, collision-safe document id derived from its title.

    The slug keeps ids readable and gives cross-process idempotency (upsert
    replaces the previous chunks for the same title); a digest suffix of the
    raw title makes collisions between titles like ``"Отчёт 1"`` and
    ``"Отчёт №1"`` impossible. Falls back to a pure digest when nothing
    slugifiable remains. Length is capped so ids never bloat the index.
    """
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    slug = re.sub(
        r"[^\w.-]+", "-", title.strip().lower(), flags=re.UNICODE
    ).strip("-.")
    if not slug:
        return f"doc-{digest}"
    return f"{slug[:48]}-{digest}"
