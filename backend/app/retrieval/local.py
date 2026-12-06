"""Local CPU models, loaded read-only from a Hugging Face-style cache.

- ``LocalEmbedder``: bge-base-en-v1.5 (quantized ONNX, 768 dims, 512-token truncation).
- ``LocalReranker``: bge-reranker-base cross-encoder (ONNX), scores (query, passage) pairs.

``specific_model_path`` makes fastembed use the snapshot folder as-is: no network lookups and
no metadata files written into the cache.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.local_models import LOCAL_EMBEDDER, LOCAL_RERANKER, resolve_snapshot
from app.retrieval.prefixes import format_query

EMBEDDER_NAME = "BAAI/bge-base-en-v1.5"  # fastembed's name; served from LOCAL_EMBEDDER files
EMBEDDER_DIM = 768


class LocalEmbedder:
    """bge-base-en-v1.5 on CPU. Queries get the model-card instruction; documents don't."""

    def __init__(self, models_dir: Path, threads: int | None = None) -> None:
        """Load the model from ``models_dir`` without touching the network or the cache."""
        snapshot = resolve_snapshot(models_dir, LOCAL_EMBEDDER)
        self.snapshot = snapshot
        self._model = TextEmbedding(
            model_name=EMBEDDER_NAME,
            cache_dir=str(models_dir),
            threads=threads,
            specific_model_path=str(snapshot),
            local_files_only=True,
        )

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Embed passages as-is; returns an (n, 768) float32 array of unit vectors."""
        return np.asarray(list(self._model.passage_embed(list(texts), batch_size=batch_size)))

    def embed_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Embed queries with the bge retrieval instruction prepended exactly once."""
        formatted = [format_query(EMBEDDER_NAME, q) for q in queries]
        return np.asarray(list(self._model.embed(formatted, batch_size=batch_size)))

    def token_counts(self, texts: Sequence[str]) -> list[int]:
        """Return the model tokenizer's token count for each text (before truncation)."""
        return [self._model.token_count(t) for t in texts]


class LocalReranker:
    """bge-reranker-base cross-encoder on CPU; higher score means more relevant."""

    def __init__(self, models_dir: Path, threads: int | None = None) -> None:
        """Load the model from ``models_dir`` without touching the network or the cache."""
        snapshot = resolve_snapshot(models_dir, LOCAL_RERANKER)
        self.snapshot = snapshot
        self._model = TextCrossEncoder(
            model_name=LOCAL_RERANKER,
            cache_dir=str(models_dir),
            threads=threads,
            specific_model_path=str(snapshot),
            local_files_only=True,
        )

    def score(self, query: str, documents: Sequence[str], batch_size: int = 32) -> list[float]:
        """Score each document against ``query`` (raw logits, comparable within a query)."""
        return [float(s) for s in self._model.rerank(query, list(documents), batch_size=batch_size)]
