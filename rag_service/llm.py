"""LLM abstraction for answer generation.

``LLMProvider`` is the seam between retrieval and generation: it turns a
question and the retrieved chunks into a final :class:`Answer`. The bundled
``ExtractiveProvider`` needs no API key -- it composes the answer from the most
relevant passage and reports the mean cosine score of the retrieved chunks as
confidence. An OpenAI-compatible provider can be added behind the same
interface without touching the pipeline (``config.llm_provider`` already
accepts ``"openai"`` as the switch value).

The module imports only ``rag_service.config`` and ``rag_service.schemas``,
so importing it never pulls in heavy dependencies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache

from rag_service.config import get_settings
from rag_service.schemas import Answer, RetrievedChunk


class LLMProvider(ABC):
    """Generates an answer from a question and its retrieved evidence."""

    @abstractmethod
    def answer(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        """Return the final answer together with the evidence it used."""


class ExtractiveProvider(LLMProvider):
    """Extractive provider: the answer is the most relevant passage.

    Quotes the best chunk in full (minus its overlap prefix, see
    :attr:`RetrievedChunk.overlap_len`) and lists the rest as supplementary
    evidence. Confidence is the mean cosine score of the retrieved chunks
    (``0.0`` when nothing matched): it measures how well the knowledge base
    covers the question, not the linguistic quality of the answer.
    """

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        if not chunks:
            return Answer(
                question=question,
                answer=(
                    "Не найдено фрагментов базы знаний, достаточно близких "
                    "к вопросу."
                ),
                confidence=0.0,
                sources=[],
            )

        best = chunks[0]
        confidence = sum(chunk.score for chunk in chunks) / len(chunks)
        lines = [
            f"Наиболее релевантный фрагмент из базы знаний "
            f"(документ «{best.document_id}», близость {best.score:.2f}):",
            "",
            _display_text(best),
        ]
        if len(chunks) > 1:
            lines.extend(["", "Дополнительные фрагменты:", ""])
            for chunk in chunks[1:]:
                lines.append(
                    f"- [{chunk.score:.2f}] ({chunk.document_id}) "
                    f"{_preview(_display_text(chunk))}"
                )
        return Answer(
            question=question,
            answer="\n".join(lines),
            confidence=confidence,
            sources=chunks,
        )


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Return the configured LLM provider (cached per process).

    The provider is selected from ``settings.llm_provider``, which is fixed at
    process start (CLI reads it once; runtime reconfiguration is not
    supported).
    """
    settings = get_settings()
    if settings.llm_provider == "extractive":
        return ExtractiveProvider()
    if settings.llm_provider == "openai":
        raise NotImplementedError(
            "llm_provider='openai' is not implemented yet; keep the default "
            "'extractive' (no API key required) or extend rag_service.llm."
        )
    raise ValueError(f"unknown llm_provider: {settings.llm_provider!r}")


def _display_text(chunk: RetrievedChunk) -> str:
    """Return ``chunk.text`` without its overlap prefix, if any.

    A degenerate ``overlap_len`` that covers the whole text (data anomaly)
    leaves the text intact instead of quoting an empty passage.
    """
    if chunk.overlap_len >= len(chunk.text):
        return chunk.text
    return chunk.text[chunk.overlap_len:]


def _preview(text: str, limit: int = 180) -> str:
    """Flatten ``text`` to a single line, truncating with an ellipsis."""
    single = " ".join(text.split())
    if len(single) <= limit:
        return single
    return single[: limit - 1].rstrip() + "…"
