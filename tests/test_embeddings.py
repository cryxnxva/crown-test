"""Tests for rag_service.embeddings.

The embedding model is never downloaded in tests: correctness of the provider
logic is checked with a fake SentenceTransformer, while lazy-import behaviour
is verified in a clean subprocess.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

import rag_service.embeddings as embeddings_module
from rag_service.embeddings import EmbeddingProvider


class FakeModel:
    """Minimal stand-in for sentence_transformers.SentenceTransformer."""

    def __init__(self, model_name, device=None):
        self.model_name = model_name
        self.device = device
        self.calls: list[list[str]] = []

    def encode(self, texts, **kwargs):
        self.calls.append(texts)
        assert kwargs["normalize_embeddings"] is True
        import numpy as np

        return np.array([[1.0, 0.0]] * len(texts))


def make_provider() -> EmbeddingProvider:
    provider = EmbeddingProvider()
    provider._model_cls = FakeModel
    return provider


def test_module_import_does_not_load_torch_or_model():
    code = (
        "import sys, rag_service.embeddings as e; "
        "assert 'sentence_transformers' not in sys.modules, 'sentence_transformers loaded'; "
        "assert 'torch' not in sys.modules, 'torch loaded'; "
        "p = e.EmbeddingProvider(); "
        "assert p._model is None, 'model loaded at construction'; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_model_loaded_lazily_on_first_embed():
    provider = make_provider()
    assert provider._model is None
    provider.embed(["один текст"])
    assert provider._model is not None
    assert provider._model.calls == [["один текст"]]


def test_model_reused_across_calls():
    provider = make_provider()
    provider.embed(["a"])
    provider.embed(["b", "c"])
    assert provider._model.calls == [["a"], ["b", "c"]]


def test_embed_empty_does_not_load_model():
    provider = make_provider()
    assert provider.embed([]) == []
    assert provider._model is None


def test_embed_returns_normalized_vector_list():
    provider = make_provider()
    vectors = provider.embed(["a", "b"])
    assert vectors == [[1.0, 0.0], [1.0, 0.0]]


def test_get_returns_singleton(monkeypatch):
    monkeypatch.setattr(embeddings_module.EmbeddingProvider, "_instance", None)
    first = EmbeddingProvider.get()
    second = EmbeddingProvider.get()
    assert first is second


def test_constructor_defaults_from_config():
    provider = EmbeddingProvider()
    assert provider.model_name == "paraphrase-multilingual-MiniLM-L12-v2"
