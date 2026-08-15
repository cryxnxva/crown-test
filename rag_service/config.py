"""Application configuration.

Settings are read from environment variables prefixed with ``RAG_`` and/or a
``.env`` file in the working directory. Every option has a sensible default,
so the service runs out of the box without any configuration.

Settings are created lazily via :func:`get_settings` -- a malformed ``RAG_*``
variable then cannot break ``--help`` or unrelated commands: validation runs
only when a command actually reads configuration. Unknown ``RAG_*`` variables
are rejected (``extra="forbid"``) so typos surface as errors instead of being
silently ignored.

Examples:
    RAG_TOP_K=5 python -m rag_service.main query "вопрос"
    RAG_LLM_PROVIDER=openai RAG_OPENAI_API_KEY=... python -m rag_service.main query ...
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central, type-safe configuration of the RAG service."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    # --- persistence ---------------------------------------------------
    # Directory holding the ChromaDB data, anchored to the package root so the
    # location does not depend on the current working directory; matches the
    # .gitignore entry.
    chroma_path: Path = Field(default=Path(__file__).resolve().parent / ".chroma")
    # ChromaDB collection names: 3-512 chars, [a-zA-Z0-9._-], alnum start/end.
    collection_name: str = Field(
        default="knowledge_base",
        min_length=3,
        max_length=512,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*[a-zA-Z0-9]$",
    )

    # --- embeddings ----------------------------------------------------
    # Multilingual SBERT model: handles Russian and English, no API key.
    embedding_model: str = Field(default="paraphrase-multilingual-MiniLM-L12-v2")
    embedding_device: str = Field(default="cpu")

    # --- chunking ------------------------------------------------------
    # Paragraph-scale granularity keeps cosine scores sharp for retrieval;
    # the effective chunk length (400 + 100) is ~100 MiniLM tokens, well
    # inside the 512-token window.
    chunk_size: int = Field(default=400, ge=64)
    chunk_overlap: int = Field(default=100, ge=0)

    # --- retrieval -----------------------------------------------------
    top_k: int = Field(default=4, ge=1)
    min_score: float = Field(default=0.25, ge=0.0, le=1.0)

    # --- generation ----------------------------------------------------
    # "extractive": builds the answer from the retrieved chunks (default,
    # no API key). "openai": calls an OpenAI-compatible API; requires
    # RAG_OPENAI_API_KEY to be set.
    llm_provider: Literal["extractive", "openai"] = Field(default="extractive")
    openai_model: str = Field(default="gpt-4o-mini")
    openai_api_key: SecretStr | None = Field(default=None)

    @property
    def has_openai_key(self) -> bool:
        """True when an OpenAI API key is configured."""
        return bool(self.openai_api_key)

    def openai_key(self) -> str | None:
        """Plaintext key for the HTTP client. Never dump or log this."""
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings singleton (created on first call)."""
    return Settings()
