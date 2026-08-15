"""HTTP API tests for /health, /upload and /ask.

The production pipeline components are replaced via FastAPI's
``dependency_overrides`` with a fake embedder, so no model is loaded and no
network is used. The vector store is a real Chroma collection on a temp dir.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_service.chunker import Chunker
from rag_service.config import get_settings
from rag_service.embeddings import EmbeddingProvider
from rag_service.llm import ExtractiveProvider
from rag_service.main import PipelineComponents, app, get_components
from rag_service.vector_store import VectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DOC = REPO_ROOT / "data" / "company_regulation.md"


class FakeEmbeddings:
    """Duck-typed embedder: every text maps to the same basis vector.

    All vectors are identical, so every chunk scores 1.0 against any question.
    That is enough to exercise the ingest/retrieve/answer wiring without
    loading the real sentence-transformers model (the seam the production
    code uses is ``EmbeddingProvider.embed``, which would load the weights).
    """

    dimension = 8

    @property
    def model_name(self) -> str:
        return "fake-identity"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._basis() for _ in texts]

    def _basis(self) -> list[float]:
        vector = [0.0] * self.dimension
        vector[0] = 1.0
        return vector


@pytest.fixture
def client(tmp_path: Path):
    settings = get_settings()

    def _override() -> PipelineComponents:
        return PipelineComponents(
            chunker=Chunker(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            ),
            embeddings=FakeEmbeddings(),
            store=VectorStore(
                persist_dir=str(tmp_path),
                collection_name="api_collection",
            ),
            llm=ExtractiveProvider(),
        )

    app.dependency_overrides[get_components] = _override
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_reports_config(client: TestClient) -> None:
    settings = get_settings()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["embedding_model"] == settings.embedding_model
    assert body["llm_provider"] == settings.llm_provider


def test_upload_indexes_demo_document(client: TestClient) -> None:
    with DEMO_DOC.open("rb") as handle:
        response = client.post(
            "/upload",
            files={"file": ("company_regulation.md", handle, "text/markdown")},
            data={"source": "demo"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["document_id"].startswith("company_regulation-")
    assert body["title"] == "company_regulation"
    assert body["source"] == "demo"
    assert body["chunks"] > 0


def test_upload_accepts_custom_title_and_source(client: TestClient) -> None:
    content = "# Регламент\n\nТекст документа для проверки кастомного заголовка.".encode("utf-8")
    response = client.post(
        "/upload",
        files={"file": ("whatever.txt", content, "text/plain")},
        data={"title": "Регламент", "source": "internal"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "Регламент"
    assert body["source"] == "internal"
    assert body["chunks"] >= 1


def test_ask_returns_extractive_answer(client: TestClient) -> None:
    with DEMO_DOC.open("rb") as handle:
        client.post(
            "/upload",
            files={"file": ("company_regulation.md", handle, "text/markdown")},
        )
    response = client.post(
        "/ask",
        json={"question": "Какой основной язык бэкенда в компании?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["question"].startswith("Какой основной язык")
    assert body["answer"]
    assert body["confidence"] is not None
    assert body["elapsed_ms"] >= 0
    assert body["sources"], "expected at least one retrieved chunk"
    for source in body["sources"]:
        assert source["document_id"].startswith("company_regulation-")


def test_ask_respects_top_k(client: TestClient) -> None:
    with DEMO_DOC.open("rb") as handle:
        client.post(
            "/upload",
            files={"file": ("company_regulation.md", handle, "text/markdown")},
        )
    response = client.post(
        "/ask",
        json={"question": "Что-нибудь", "top_k": 1},
    )
    assert response.status_code == 200
    assert len(response.json()["sources"]) == 1


def test_ask_requires_non_empty_question(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400
    assert response.json()["detail"] == "question must not be empty"


def test_ask_rejects_missing_question(client: TestClient) -> None:
    response = client.post("/ask", json={"top_k": 4})
    assert response.status_code == 422


def test_upload_rejects_empty_file(client: TestClient) -> None:
    response = client.post(
        "/upload",
        files={"file": ("blank.txt", b"   \n\t ", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "file is empty"


def test_upload_rejects_undecodable_file(client: TestClient) -> None:
    # 0x98 is undefined in both utf-8 and cp1251.
    response = client.post(
        "/upload",
        files={"file": ("garbage.bin", b"prefix\x98suffix", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "cannot decode" in response.json()["detail"]


def test_upload_rejects_binary_file(client: TestClient) -> None:
    response = client.post(
        "/upload",
        files={"file": ("image.png", b"\x89PNG\r\n\x1a\n\x00\x01", "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "file is not a text file"


def test_upload_strips_utf8_bom(client: TestClient) -> None:
    content = b"\xef\xbb\xbf" + "# Заголовок\n\nТекст с BOM в начале.".encode("utf-8")
    response = client.post(
        "/upload",
        files={"file": ("bom.md", content, "text/markdown")},
    )
    assert response.status_code == 200
    assert response.json()["chunks"] >= 1


def test_upload_rejects_too_large_file(client: TestClient) -> None:
    from rag_service.main import MAX_UPLOAD_BYTES

    oversized = b"a" * (MAX_UPLOAD_BYTES + 1)
    response = client.post(
        "/upload",
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert response.status_code == 413
    assert response.json()["detail"] == "file too large"


def test_upload_requires_file_part(client: TestClient) -> None:
    response = client.post("/upload", data={"source": "demo"})
    assert response.status_code == 422


def test_health_degrades_on_invalid_config(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag_service.config import get_settings as cached_get_settings

    monkeypatch.setenv("RAG_CHUNK_SIZE", "notanumber")
    cached_get_settings.cache_clear()
    try:
        response = client.get("/health")
    finally:
        cached_get_settings.cache_clear()
        monkeypatch.delenv("RAG_CHUNK_SIZE")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
