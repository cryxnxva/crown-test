"""Tests for rag_service.llm: the provider abstraction and extractive mode."""

from __future__ import annotations

import pytest

from rag_service.config import get_settings
from rag_service.llm import (
    ExtractiveProvider,
    LLMProvider,
    get_llm_provider,
)
from rag_service.schemas import RetrievedChunk


def chunk(text: str, *, chunk_id: str, document_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        text=text,
        score=score,
    )


def test_provider_is_abstract():
    with pytest.raises(TypeError):
        LLMProvider()  # type: ignore[abstract]


def test_extractive_without_chunks():
    answer = ExtractiveProvider().answer("вопрос", [])
    assert answer.confidence == 0.0
    assert answer.sources == []
    assert answer.question == "вопрос"
    assert answer.answer


def test_extractive_quotes_best_chunk_and_lists_rest():
    chunks = [
        chunk("Первый фрагмент ответа.", chunk_id="c1", document_id="doc1", score=0.9),
        chunk(
            "Второй фрагмент, гораздо более длинный и подлежащий обрезке в списке.",
            chunk_id="c2",
            document_id="doc2",
            score=0.5,
        ),
    ]
    answer = ExtractiveProvider().answer("вопрос?", chunks)
    assert "Первый фрагмент ответа." in answer.answer
    assert "doc1" in answer.answer
    assert "Дополнительные фрагменты" in answer.answer
    assert "Второй фрагмент" in answer.answer
    assert answer.confidence == pytest.approx(0.7)
    assert answer.sources == chunks


def test_extractive_single_chunk_no_supplementary_list():
    chunks = [chunk("Единственный фрагмент.", chunk_id="c1", document_id="doc1", score=0.8)]
    answer = ExtractiveProvider().answer("вопрос?", chunks)
    assert "Дополнительные фрагменты" not in answer.answer
    assert answer.confidence == pytest.approx(0.8)


def test_extractive_strips_overlap_prefix():
    chunks = [
        chunk(
            "хвост предыдущего куска.Свежая часть ответа.",
            chunk_id="c1",
            document_id="doc1",
            score=0.9,
        ).model_copy(update={"overlap_len": len("хвост предыдущего куска.")})
    ]
    answer = ExtractiveProvider().answer("вопрос?", chunks)
    assert "Свежая часть ответа." in answer.answer
    assert "хвост предыдущего куска." not in answer.answer


def test_extractive_overlap_longer_than_text_is_safe():
    chunks = [
        chunk("короткий текст", chunk_id="c1", document_id="doc1", score=0.7)
        .model_copy(update={"overlap_len": 100})
    ]
    answer = ExtractiveProvider().answer("вопрос?", chunks)
    assert "короткий текст" in answer.answer


def test_factory_returns_extractive_by_default(monkeypatch):
    monkeypatch.delenv("RAG_LLM_PROVIDER", raising=False)
    get_settings.cache_clear()
    get_llm_provider.cache_clear()
    try:
        provider = get_llm_provider()
        assert isinstance(provider, ExtractiveProvider)
        assert get_llm_provider() is provider  # cached
    finally:
        get_llm_provider.cache_clear()
        get_settings.cache_clear()


def test_factory_rejects_openai_until_implemented(monkeypatch):
    monkeypatch.setenv("RAG_LLM_PROVIDER", "openai")
    get_settings.cache_clear()
    get_llm_provider.cache_clear()
    try:
        with pytest.raises(NotImplementedError):
            get_llm_provider()
    finally:
        get_llm_provider.cache_clear()
        get_settings.cache_clear()
