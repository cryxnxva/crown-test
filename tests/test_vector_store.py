"""Tests for rag_service.vector_store against a real (persistent) ChromaDB.

No embedding model is used: ranking is verified with hand-built orthogonal
vectors and cosine similarity.
"""

from __future__ import annotations

import gc
import subprocess
import sys

import pytest

import rag_service.vector_store as vector_store_module
from rag_service.schemas import Chunk
from rag_service.vector_store import VectorStore


def make_chunk(chunk_id: str, text: str, **metadata) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        index=0,
        text=text,
        metadata={
            "title": "Документ",
            "chunk_index": 0,
            "characters": len(text),
            **metadata,
        },
    )


@pytest.fixture
def store(tmp_path):
    return VectorStore(persist_dir=str(tmp_path), collection_name="test_coll")


def test_module_import_does_not_load_chromadb():
    code = (
        "import sys, rag_service.vector_store as v; "
        "assert 'chromadb' not in sys.modules, 'chromadb loaded early'; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_round_trip_ranks_by_cosine(store):
    store.add_chunks(
        [
            make_chunk("c1", "альфа"),
            make_chunk("c2", "бета"),
            make_chunk("c3", "гамма"),
        ],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    hits = store.query([1.0, 0.1, 0.0], top_k=2, min_score=0.0)
    assert [h.chunk_id for h in hits] == ["c1", "c2"]
    assert hits[0].text == "альфа"
    assert hits[0].document_id == "doc-1"
    assert hits[0].score == pytest.approx(0.995, abs=0.005)


def test_query_clamps_top_k_to_collection_size(store):
    store.add_chunks(
        [make_chunk("c1", "a"), make_chunk("c2", "b"), make_chunk("c3", "c")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    hits = store.query([1.0, 0.0, 0.0], top_k=50, min_score=0.0)
    assert len(hits) == 3


def test_min_score_filters_weak_matches(store):
    store.add_chunks(
        [make_chunk("c1", "a"), make_chunk("c2", "b")],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    # Exact match on c1 scores 1.0 and passes a high bar.
    hits = store.query([1.0, 0.0], top_k=2, min_score=0.9)
    assert [h.chunk_id for h in hits] == ["c1"]
    # A near-but-not-identical query scores ~0.98, so a 0.99 bar is empty.
    assert store.query([1.0, 0.2], top_k=2, min_score=0.99) == []


def test_upsert_replaces_existing_chunk(store):
    store.add_chunks([make_chunk("c1", "старое")], [[1.0, 0.0]])
    store.add_chunks([make_chunk("c1", "новое")], [[1.0, 0.0]])
    assert store.count() == 1
    hits = store.query([1.0, 0.0], top_k=1, min_score=0.0)
    assert hits[0].text == "новое"


def test_upsert_replaces_embedding(store):
    store.add_chunks([make_chunk("c1", "a")], [[1.0, 0.0]])
    store.add_chunks([make_chunk("c1", "a")], [[0.0, 1.0]])
    hits = store.query([1.0, 0.0], top_k=1, min_score=0.0)
    assert hits[0].chunk_id == "c1"
    assert hits[0].score == pytest.approx(0.0, abs=0.01)


def test_persists_across_client_reopen(tmp_path):
    first = VectorStore(persist_dir=str(tmp_path), collection_name="persist_coll")
    first.add_chunks([make_chunk("c1", "альфа")], [[1.0, 0.0]])
    del first
    gc.collect()

    second = VectorStore(persist_dir=str(tmp_path), collection_name="persist_coll")
    assert second.count() == 1
    hits = second.query([1.0, 0.0], top_k=1, min_score=0.0)
    assert hits[0].chunk_id == "c1"


def test_query_empty_collection(store):
    assert store.count() == 0
    assert store.query([1.0, 0.0], top_k=5, min_score=0.0) == []


def test_add_chunks_requires_matching_lengths(store):
    with pytest.raises(ValueError, match="equal length"):
        store.add_chunks([make_chunk("c1", "a")], [])


def test_add_chunks_rejects_nested_metadata(store):
    chunk = make_chunk("c1", "a")
    chunk.metadata["nested"] = {"x": 1}
    with pytest.raises(ValueError, match="metadata value"):
        store.add_chunks([chunk], [[1.0, 0.0]])


def test_add_chunks_overwrites_document_id_from_metadata(store):
    chunk = make_chunk("c1", "a", document_id="spoofed")
    store.add_chunks([chunk], [[1.0, 0.0]])
    hits = store.query([1.0, 0.0], top_k=1, min_score=0.0)
    assert hits[0].document_id == "doc-1"


def test_to_retrieved_falls_back_to_chunk_id(store):
    result = {
        "ids": [["c1"]],
        "documents": [["текст"]],
        "metadatas": [[{}]],
        "distances": [[0.25]],
    }
    hits = VectorStore._to_retrieved(result)
    assert hits[0].document_id == "c1"
    assert hits[0].chunk_id == "c1"


def test_to_retrieved_skips_records_without_document(store):
    result = {
        "ids": [["c1", "c2"]],
        "documents": [["текст", None]],
        "metadatas": [[{"document_id": "d1"}, {}]],
        "distances": [[0.1, 0.2]],
    }
    hits = VectorStore._to_retrieved(result)
    assert [h.chunk_id for h in hits] == ["c1"]


def test_to_retrieved_clamps_score(store):
    result = {
        "ids": [["c1"]],
        "documents": [["текст"]],
        "metadatas": [[{"document_id": "d1"}]],
        "distances": [[1.7]],
    }
    assert VectorStore._to_retrieved(result)[0].score == 0.0


def test_reset_drops_all_chunks(store):
    store.add_chunks([make_chunk("c1", "a")], [[1.0, 0.0]])
    store.reset()
    assert store.count() == 0
