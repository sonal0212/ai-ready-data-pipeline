from __future__ import annotations

import numpy as np
import pytest

from aidp.config import EmbeddingSpec
from aidp.embeddings import Embedder, HashingEmbedder, build_embedder, tokenize

TEXTS = [
    "Net interest margin expanded to 3.4% as deposit costs stabilised.",
    "Bluepeak commissioned the 1.2 GW Seabright offshore wind farm.",
    "The Phase III trial of HLX-204 met its primary endpoint.",
]


def test_deterministic_across_instances() -> None:
    a = HashingEmbedder(256).embed(TEXTS)
    b = HashingEmbedder(256).embed(TEXTS)
    assert np.array_equal(a, b)


def test_shape_dtype_and_unit_norm() -> None:
    vectors = HashingEmbedder(128).embed(TEXTS)
    assert vectors.shape == (3, 128) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_empty_text_is_zero_vector() -> None:
    assert not HashingEmbedder(64).embed([""]).any()


def test_similar_text_scores_higher() -> None:
    emb = HashingEmbedder(512)
    docs = emb.embed(TEXTS)
    query = emb.embed(["offshore wind farm commissioning"])[0]
    assert int(np.argmax(docs @ query)) == 1


def test_tokenize_folds_suffixes_but_keeps_identifiers() -> None:
    assert tokenize("Risks commissioned HLX-204 FY2026 the") == [
        "risk",
        "commission",
        "hlx-204",
        "fy2026",
    ]


def test_factory_and_protocol() -> None:
    emb = build_embedder(EmbeddingSpec(provider="hashing", dim=64))
    assert isinstance(emb, Embedder) and emb.dim == 64 and emb.version == "hashing-v1"
    with pytest.raises(ValueError):
        HashingEmbedder(0)
