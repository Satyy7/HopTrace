"""Tests against the real local ONNX models (skipped when HOPTRACE_MODELS_DIR is not set)."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.retrieval.local import EMBEDDER_DIM, LocalEmbedder, LocalReranker
from app.retrieval.prefixes import BGE_QUERY_INSTRUCTION

MODELS_DIR = Settings().models_dir  # reads the repo .env, like the CLI does
pytestmark = pytest.mark.skipif(
    MODELS_DIR is None or not MODELS_DIR.is_dir(), reason="local models not available"
)

RELEVANT = "Paris is the capital and largest city of France."
IRRELEVANT = "Bananas are a good source of potassium."


def _fingerprint(root: Path) -> list[tuple[str, int, int]]:
    return sorted(
        (str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()
    )


@pytest.fixture(scope="module")
def models() -> Iterator[tuple[LocalEmbedder, LocalReranker, list[tuple[str, int, int]]]]:
    assert MODELS_DIR is not None
    before = _fingerprint(MODELS_DIR)
    yield LocalEmbedder(MODELS_DIR), LocalReranker(MODELS_DIR), before


def test_loading_leaves_models_dir_untouched(
    models: tuple[LocalEmbedder, LocalReranker, list[tuple[str, int, int]]],
) -> None:
    assert MODELS_DIR is not None
    assert _fingerprint(MODELS_DIR) == models[2]


def test_query_instruction_applied_exactly_once(
    models: tuple[LocalEmbedder, LocalReranker, list[tuple[str, int, int]]],
) -> None:
    embedder = models[0]
    query = "What is the capital of France?"
    as_query = embedder.embed_queries([query])[0]
    prefixed_once = embedder.embed_documents([BGE_QUERY_INSTRUCTION + query])[0]
    unprefixed = embedder.embed_documents([query])[0]
    prefixed_twice = embedder.embed_documents([BGE_QUERY_INSTRUCTION * 2 + query])[0]
    assert np.allclose(as_query, prefixed_once, atol=1e-5)
    assert not np.allclose(as_query, unprefixed, atol=1e-3)
    assert not np.allclose(as_query, prefixed_twice, atol=1e-3)


def test_embeddings_are_unit_vectors_and_rank_sensibly(
    models: tuple[LocalEmbedder, LocalReranker, list[tuple[str, int, int]]],
) -> None:
    embedder = models[0]
    docs = embedder.embed_documents([RELEVANT, IRRELEVANT])
    query = embedder.embed_queries(["capital of France"])[0]
    assert docs.shape == (2, EMBEDDER_DIM)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
    assert query @ docs[0] > query @ docs[1]


def test_reranker_prefers_relevant_passage(
    models: tuple[LocalEmbedder, LocalReranker, list[tuple[str, int, int]]],
) -> None:
    relevant, irrelevant = models[1].score("capital of France", [RELEVANT, IRRELEVANT])
    assert relevant > irrelevant


def test_token_counts_use_model_tokenizer(
    models: tuple[LocalEmbedder, LocalReranker, list[tuple[str, int, int]]],
) -> None:
    short, long = models[0].token_counts(["Paris", RELEVANT * 10])
    assert 0 < short < long
