from __future__ import annotations

import numpy as np
import pytest
from conftest import write_config

from kh.config import load_settings
from kh.embeddings import EmbeddingClient, hash_embedding
from kh.errors import PrivacyError


def test_hash_embedding_is_normalized_and_deterministic():
    first = hash_embedding("Transformer models for time series", 128)
    second = hash_embedding("Transformer models for time series", 128)
    assert first.shape == (128,)
    assert np.allclose(first, second)
    assert np.isclose(np.linalg.norm(first), 1.0, atol=1e-5)


def test_hash_embedding_prefers_related_text():
    query = hash_embedding("sparse attention for climate time series", 512)
    related = hash_embedding(
        "We design a sparse attention architecture for climate time-series forecasting.", 512
    )
    unrelated = hash_embedding(
        "Protein folding and molecular dynamics with graph neural networks.", 512
    )
    assert float(query @ related) > float(query @ unrelated)


def test_hashing_client_is_offline(offline_settings):
    client = EmbeddingClient(offline_settings)
    vectors = client.embed(["one", "two"])
    assert len(vectors) == 2
    assert all(vector.shape == (128,) for vector in vectors)
    assert client.model_name == "hashing-128"


def test_remote_embedding_is_blocked_by_default(tmp_path):
    config = write_config(tmp_path, embedding_provider="openai")
    settings = load_settings(config, cwd=tmp_path)
    with pytest.raises(PrivacyError):
        EmbeddingClient(settings)
