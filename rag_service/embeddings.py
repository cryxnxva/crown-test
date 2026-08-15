"""Embedding provider backed by sentence-transformers.

The SentenceTransformer model is imported and loaded lazily on the first
``embed`` call: importing this module pulls in only ``rag_service.config``,
never torch or the model weights. That keeps CLI paths like ``--help`` and
``info`` fast. The loaded model is cached for the whole process.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from rag_service.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbeddingProvider:
    """Embeds text into L2-normalized dense vectors (cosine space).

    Vectors are normalized so cosine similarity equals the dot product, which
    matches the ``hnsw:space=cosine`` collection in the vector store.
    """

    _instance: "EmbeddingProvider | None" = None
    _model_cls: type["SentenceTransformer"] | None = None
    _lock = threading.Lock()

    def __init__(
        self,
        *,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        settings = get_settings()
        self._model_name = model_name or settings.embedding_model
        self._device = device or settings.embedding_device
        self._model = None
        # encode() runs on the shared model instance; sync FastAPI handlers
        # execute in the threadpool, so concurrent requests must be serialized.
        self._encode_lock = threading.Lock()

    @classmethod
    def get(cls) -> "EmbeddingProvider":
        """Return the process-wide embedding provider (singleton)."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` into a list of normalized vectors."""
        if not texts:
            return []
        model = self._ensure_model()
        with self._encode_lock:
            vectors = model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return [vector.tolist() for vector in vectors]

    def _ensure_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    if self._model_cls is None:
                        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

                        self._model_cls = SentenceTransformer
                    self._model = self._model_cls(
                        self._model_name, device=self._device
                    )
        return self._model
