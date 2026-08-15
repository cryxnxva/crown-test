"""RAG mini-service: knowledge-base search with ChromaDB and SBERT embeddings.

Loads a text document, chunks it, embeds the chunks into a local ChromaDB
collection and answers questions by retrieving the most relevant chunks and
building an answer from them (extractive, no API key required).
"""

from rag_service.chunker import Chunker
from rag_service.config import Settings, get_settings
from rag_service.embeddings import EmbeddingProvider
from rag_service.llm import ExtractiveProvider, LLMProvider, get_llm_provider
from rag_service.schemas import Answer, Chunk, Document, RetrievedChunk
from rag_service.vector_store import VectorStore

__all__ = [
    "Settings",
    "get_settings",
    "Chunker",
    "EmbeddingProvider",
    "VectorStore",
    "LLMProvider",
    "ExtractiveProvider",
    "get_llm_provider",
    "Answer",
    "Chunk",
    "Document",
    "RetrievedChunk",
]
__version__ = "0.1.0"
