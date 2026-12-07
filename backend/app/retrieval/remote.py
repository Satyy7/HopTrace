"""Qwen3-Embedding-8B through the gateway: pinned provider, cached, budgeted, pre-flighted.

Texts are sent in fixed batches in input order, so the same texts always produce the same
request bodies: a rebuild or a repeated eval is served from the response cache at $0.
Documents are embedded as-is; queries get the model card's instruction (``prefixes``).
"""

import asyncio
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.gateway.budget import Category
from app.gateway.client import Gateway
from app.gateway.models import EMBEDDER, embedding_body
from app.retrieval.prefixes import format_query

QWEN3_NAME = "qwen3-embedding-8b"  # the config's name for this embedder
QWEN3_DIM = 4096
QWEN3_REVISION = f"openrouter {EMBEDDER.provider} {EMBEDDER.quantization}"
REQUEST_TEXTS = 64  # texts per request (~15k tokens at this corpus's chunk size)


class GatewayEmbedder:
    """Embeds documents and queries with the approved API embedder."""

    def __init__(self, gateway: Gateway) -> None:
        """Send every request through ``gateway`` under the embeddings budget."""
        self._gateway = gateway

    @staticmethod
    def _bodies(texts: Sequence[str]) -> list[dict[str, Any]]:
        return [
            embedding_body(EMBEDDER, texts[start : start + REQUEST_TEXTS])
            for start in range(0, len(texts), REQUEST_TEXTS)
        ]

    def document_bodies(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        """Request bodies ``embed_documents`` will send, for the pre-flight estimate."""
        return self._bodies(texts)

    def query_bodies(self, queries: Sequence[str]) -> list[dict[str, Any]]:
        """Request bodies ``embed_queries`` will send, for the pre-flight estimate."""
        return self._bodies([format_query(EMBEDDER.model, q) for q in queries])

    async def _embed(self, bodies: list[dict[str, Any]]) -> tuple[np.ndarray, float]:
        results = await asyncio.gather(
            *(self._gateway.embed(Category.EMBEDDINGS, body) for body in bodies)
        )
        vectors = [v for result in results for v in result.vectors]
        array = np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1)
        return array, sum(result.cost_usd for result in results)

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed passages as-is; returns an ``(n, dim)`` float32 array in input order."""
        return (await self._embed(self.document_bodies(texts)))[0]

    async def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Embed queries with the retrieval instruction; ``(n, dim)`` in input order."""
        return (await self._embed(self.query_bodies(queries)))[0]

    async def embed_queries_with_cost(self, queries: Sequence[str]) -> tuple[np.ndarray, float]:
        """Like ``embed_queries``, plus what the requests cost (cache hits cost $0)."""
        return await self._embed(self.query_bodies(queries))
