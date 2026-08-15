"""Tests for rag_service.pipeline: document loading and the ingest/query flows.

All tests use injected fakes so the real embedding model is never loaded; the
vector store is a real persistent ChromaDB on a temporary directory, which
verifies the full ingest -> query -> extractive-answer path end to end.
"""

from __future__ import annotations

import hashlib

import pytest

import rag_service.pipeline as pipeline
from rag_service.config import get_settings
from rag_service.chunker import Chunker
from rag_service.llm import ExtractiveProvider
from rag_service.schemas import Answer, Document, RetrievedChunk
from rag_service.vector_store import VectorStore

PARAGRAPHS = (
    "Первый абзац содержит тему номер один и объясняет её подробно. "
    "Здесь ещё несколько предложений для надёжного чанка.\n"
    "\n"
    "Второй абзац раскрывает тему номер два совершенно иначе. "
    "Он достаточно длинный, чтобы не слиться с первым в один чанк.\n"
    "\n"
    "Третий абзац упоминает тему номер три в самом конце документа."
)


class FakeEmbeddings:
    """Deterministic one-hot vectors: chunk i maps to the i-th basis vector."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [
            [1.0 if i % self.dim == position else 0.0 for i in range(self.dim)]
            for position in range(len(texts))
        ]


def make_store(tmp_path, name: str = "pipe_coll") -> VectorStore:
    return VectorStore(persist_dir=str(tmp_path), collection_name=name)


# --- load_document -----------------------------------------------------------


def test_load_document_reads_file(tmp_path):
    path = tmp_path / "пример.txt"
    path.write_text("Привет, мир.\n\nВторой абзац.", encoding="utf-8")
    doc = pipeline.load_document(path)
    assert doc.title == "пример"
    assert doc.content == "Привет, мир.\n\nВторой абзац."
    assert doc.source is None


def test_load_document_accepts_title_and_source(tmp_path):
    path = tmp_path / "пример.txt"
    path.write_text("Содержимое.", encoding="utf-8")
    doc = pipeline.load_document(path, title="Отчёт 2026", source="wiki")
    assert doc.title == "Отчёт 2026"
    assert doc.source == "wiki"


def test_load_document_missing_file_raises(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        pipeline.load_document(tmp_path / "нет.txt")


def test_load_document_empty_file_raises(tmp_path):
    path = tmp_path / "пусто.txt"
    path.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        pipeline.load_document(path)


# --- _document_id ------------------------------------------------------------


def test_document_id_slugifies_title():
    doc_id = pipeline._document_id("Мой Документ: Отчёт №1!")
    assert doc_id.startswith("мой-документ-отчёт-1-")
    assert doc_id.endswith(("-" + hashlib.sha1("Мой Документ: Отчёт №1!".encode()).hexdigest()[:8]))


def test_document_id_is_stable_across_calls():
    assert pipeline._document_id("Тот же заголовок") == pipeline._document_id(
        "Тот же заголовок"
    )


def test_document_id_distinguishes_colliding_slugs():
    # "Отчёт 1" and "Отчёт №1" both slugify to "отчёт-1"; the digest keeps them apart.
    assert pipeline._document_id("Отчёт 1") != pipeline._document_id("Отчёт №1")
    assert pipeline._document_id("Книга") != pipeline._document_id("Книга!")


def test_document_id_is_length_bounded():
    assert len(pipeline._document_id("очень длинный " * 500)) <= 60


def test_document_id_falls_back_to_stable_digest():
    first = pipeline._document_id("!!!")
    second = pipeline._document_id("!!!")
    assert first == second
    assert first.startswith("doc-")


# --- ingest_document ---------------------------------------------------------


def test_ingest_document_embeds_and_stores(tmp_path):
    embeddings = FakeEmbeddings()
    store = make_store(tmp_path)
    result = pipeline.ingest_document(
        Document(title="Документ", content=PARAGRAPHS),
        embeddings=embeddings,
        store=store,
    )
    assert result["title"] == "Документ"
    assert result["document_id"] == pipeline._document_id("Документ")
    assert result["chunks"] == len(embeddings.calls[0])
    assert result["chunks"] == store.count()
    assert store.count() == len(embeddings.calls[0])


def test_ingest_document_whitespace_content_raises(tmp_path):
    with pytest.raises(ValueError, match="no chunkable content"):
        pipeline.ingest_document(
            Document(title="Документ", content="   \n  "),
            embeddings=FakeEmbeddings(),
            store=make_store(tmp_path),
        )


def test_ingest_document_same_title_replaces_chunks(tmp_path):
    embeddings = FakeEmbeddings()
    store = make_store(tmp_path)
    doc = Document(title="Документ", content=PARAGRAPHS)
    pipeline.ingest_document(doc, embeddings=embeddings, store=store)
    first_count = store.count()
    pipeline.ingest_document(doc, embeddings=embeddings, store=store)
    assert store.count() == first_count  # upsert, not duplication


# --- answer ------------------------------------------------------------------


def test_answer_end_to_end_extractive(tmp_path):
    embeddings = FakeEmbeddings()
    store = make_store(tmp_path)
    doc = Document(title="Документ", content=PARAGRAPHS)
    chunker = Chunker(chunk_size=100, chunk_overlap=10)
    result = pipeline.ingest_document(
        doc, chunker=chunker, embeddings=embeddings, store=store
    )
    assert result["chunks"] >= 2

    answer = pipeline.answer(
        "тема номер один?",
        embeddings=embeddings,
        store=store,
        llm=ExtractiveProvider(),
    )
    assert isinstance(answer, Answer)
    assert answer.sources
    assert answer.sources[0].chunk_id.startswith("документ")
    assert "Первый абзац" in answer.answer
    assert answer.confidence == pytest.approx(1.0, abs=0.01)


def test_answer_empty_store_reports_not_found(tmp_path):
    answer = pipeline.answer(
        "любой вопрос",
        embeddings=FakeEmbeddings(),
        store=make_store(tmp_path),
        llm=ExtractiveProvider(),
    )
    assert answer.sources == []
    assert answer.confidence == 0.0
    assert "Не найдено" in answer.answer


def test_answer_empty_question_raises(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        pipeline.answer(
            "   ", embeddings=FakeEmbeddings(), store=make_store(tmp_path)
        )


class RecordingStore:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.queries: list[dict] = []

    def query(self, embedding, *, top_k, min_score) -> list[RetrievedChunk]:
        self.queries.append(
            {"embedding": embedding, "top_k": top_k, "min_score": min_score}
        )
        return self.chunks


class StubLLM:
    def __init__(self, answer: Answer) -> None:
        self.answer_value = answer

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        return self.answer_value


def test_answer_passes_top_k_and_min_score(tmp_path):
    expected = Answer(
        question="q", answer="a", confidence=0.5,
        sources=[RetrievedChunk(chunk_id="c1", document_id="d1", text="t", score=0.5)],
    )
    store = RecordingStore(expected.sources)
    llm = StubLLM(expected)
    result = pipeline.answer(
        " вопрос  ",
        top_k=2,
        embeddings=FakeEmbeddings(),
        store=store,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
    )
    assert result is expected
    assert store.queries == [
        {
            "embedding": [1.0, 0.0, 0.0, 0.0],
            "top_k": 2,
            "min_score": get_settings().min_score,
        }
    ]


def test_answer_uses_default_top_k(tmp_path):
    expected = Answer(question="q", answer="a", confidence=0.5)
    store = RecordingStore([])
    pipeline.answer(
        "вопрос",
        embeddings=FakeEmbeddings(),
        store=store,  # type: ignore[arg-type]
        llm=StubLLM(expected),  # type: ignore[arg-type]
    )
    assert store.queries[0]["top_k"] == get_settings().top_k
