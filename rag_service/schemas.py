"""Pydantic models shared by ingestion, retrieval and generation."""

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """An input document to index: a title and plain-text content."""

    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str | None = None


class Chunk(BaseModel):
    """A fixed-size piece of a document that gets embedded and stored."""

    chunk_id: str
    document_id: str
    index: int = Field(ge=0)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A chunk returned by the vector store together with its score."""

    chunk_id: str
    document_id: str
    text: str
    score: float = Field(ge=0.0, le=1.0)
    # Leading characters of ``text`` that are overlap from the previous chunk
    # (see Chunker); the answer builder strips them when quoting.
    overlap_len: int = Field(default=0, ge=0)


class Answer(BaseModel):
    """Final answer together with the evidence it was built from."""

    question: str = Field(min_length=1)
    answer: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    sources: list[RetrievedChunk] = Field(default_factory=list)
