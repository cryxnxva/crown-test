"""ChromaDB-backed vector store for the RAG pipeline.

Uses :class:`chromadb.PersistentClient` so the collection lives on disk
between runs (config: ``rag_service.chroma_path``). Chunk text and metadata
are stored next to the embeddings and queried with cosine distance;
similarity scores are ``1 - distance`` and can be gated by a threshold.

Like the embedding provider, this module imports ChromaDB lazily (on first
use), so importing it has no heavy-dependency cost.
"""

from __future__ import annotations

import threading

from rag_service.config import get_settings
from rag_service.schemas import Chunk, RetrievedChunk

_METADATA_SCALARS = (str, int, float, bool, type(None))


class VectorStore:
    """A small wrapper around a persistent ChromaDB collection."""

    _lock = threading.Lock()

    def __init__(
        self,
        *,
        persist_dir: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self._persist_dir = str(persist_dir or settings.chroma_path)
        self._collection_name = collection_name or settings.collection_name
        self._collection = None

    @property
    def persist_dir(self) -> str:
        return self._persist_dir

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def count(self) -> int:
        """Number of chunks currently stored."""
        return self._ensure_collection().count()

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """Insert or replace ``chunks`` together with their embeddings.

        Uses ``upsert`` keyed by ``chunk_id``, so re-ingesting a document
        updates its chunks instead of failing or duplicating them.

        ``document_id`` in each chunk's metadata is always overwritten with the
        chunk's own ``document_id`` so callers cannot spoof the owner id.
        """
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")
        collection = self._ensure_collection()
        collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[self._to_metadata(chunk) for chunk in chunks],
        )

    def query(
        self,
        embedding: list[float],
        *,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks with score >= min_score."""
        settings = get_settings()
        top_k = max(1, top_k if top_k is not None else settings.top_k)
        min_score = min_score if min_score is not None else settings.min_score
        collection = self._ensure_collection()
        if collection.count() == 0:
            return []
        result = collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            chunk
            for chunk in self._to_retrieved(result)
            if chunk.score >= min_score
        ]

    def reset(self) -> None:
        """Delete every stored chunk (used by tests and CLI cleanup)."""
        collection = self._ensure_collection()
        if collection.count():
            collection.delete(ids=collection.get(include=[])["ids"])

    def _ensure_collection(self):
        if self._collection is None:
            with self._lock:
                if self._collection is None:
                    import chromadb  # noqa: PLC0415

                    client = chromadb.PersistentClient(path=self._persist_dir)
                    self._collection = client.get_or_create_collection(
                        name=self._collection_name,
                        metadata={"hnsw:space": "cosine"},
                    )
        return self._collection

    @staticmethod
    def _to_metadata(chunk: Chunk) -> dict[str, object]:
        metadata = dict(chunk.metadata)
        for key, value in metadata.items():
            if not isinstance(value, _METADATA_SCALARS):
                raise ValueError(
                    f"metadata value for {key!r} must be a str/int/float/bool/"
                    f"None, got {type(value).__name__}"
                )
        metadata["document_id"] = chunk.document_id
        return metadata

    @staticmethod
    def _to_retrieved(result: dict) -> list[RetrievedChunk]:
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            if text is None:
                continue
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            metadata = metadata or {}
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=metadata.get("document_id", chunk_id),
                    text=text,
                    score=score,
                    overlap_len=metadata.get("overlap_len", 0),
                )
            )
        return retrieved
