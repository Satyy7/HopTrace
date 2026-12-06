"""The pipeline interface the runner evaluates, plus the reference pipelines."""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from app.data.chunking import Chunk
from app.data.gold import GoldFact
from app.data.multihop import Query
from app.eval.config import (
    DenseRetrieval,
    NoRetrieval,
    OracleRetrieval,
    RandomRetrieval,
    RunConfig,
)
from app.gateway.budget import Category
from app.gateway.client import Gateway
from app.gateway.models import GENERATOR, chat_body
from app.gateway.tracing import Tracer
from app.generation.prompts import Prompt, get_prompt
from app.retrieval.qdrant import QdrantStore


@dataclass(frozen=True)
class QueryOutput:
    """What a pipeline returns for one query.

    ``chunk_ids`` is the ranked retrieval (None if the pipeline does not retrieve);
    ``answer`` is the short answer (None if it does not generate).
    """

    chunk_ids: tuple[str, ...] | None
    answer: str | None
    cost_usd: float = 0.0


class Pipeline(Protocol):
    """Anything that turns a query into a ``QueryOutput``."""

    def planned_bodies(self, queries: Sequence[Query]) -> list[dict[str, Any]]:
        """Request bodies of the paid calls ``run`` will make, for the pre-flight estimate."""
        ...

    async def run(self, query: Query) -> QueryOutput:
        """Process one query."""
        ...


class _Free:
    """Mixin for pipelines that make no paid calls."""

    def planned_bodies(self, queries: Sequence[Query]) -> list[dict[str, Any]]:
        """No paid calls."""
        return []


class OraclePipeline(_Free):
    """Retrieves exactly the gold chunks, in evidence order (null queries get nothing)."""

    def __init__(self, gold: Mapping[str, Sequence[GoldFact]], depth: int) -> None:
        """Serve rankings from the gold mapping, cut to ``depth``."""
        self._gold = gold
        self._depth = depth

    async def run(self, query: Query) -> QueryOutput:
        """Return the query's gold chunk IDs."""
        ranked = dict.fromkeys(cid for fact in self._gold[query.qid] for cid in fact.chunk_ids)
        return QueryOutput(tuple(ranked)[: self._depth], None)


class RandomPipeline(_Free):
    """Retrieves ``depth`` chunks uniformly at random; the draw depends only on seed and qid."""

    def __init__(self, chunk_ids: Sequence[str], depth: int, seed: int) -> None:
        """Sample from ``chunk_ids``."""
        self._chunk_ids = list(chunk_ids)
        self._depth = min(depth, len(self._chunk_ids))
        self._seed = seed

    async def run(self, query: Query) -> QueryOutput:
        """Return a seeded random ranking."""
        rng = random.Random(f"{self._seed}:{query.qid}")
        return QueryOutput(tuple(rng.sample(self._chunk_ids, self._depth)), None)


@dataclass(frozen=True)
class DenseInputs:
    """A loaded Qdrant collection and the split's query vectors (embedded up front, batched)."""

    store: QdrantStore
    collection: str
    query_vectors: Mapping[str, np.ndarray]


class DensePipeline(_Free):
    """Returns the ``depth`` chunks nearest to the query vector (exact cosine search)."""

    def __init__(self, dense: DenseInputs, depth: int) -> None:
        """Search ``dense.collection`` with the precomputed query vectors."""
        self._dense, self._depth = dense, depth

    async def run(self, query: Query) -> QueryOutput:
        """Return the nearest chunk IDs, best first."""
        vector = self._dense.query_vectors[query.qid]
        hits = await self._dense.store.search(self._dense.collection, vector.tolist(), self._depth)
        return QueryOutput(tuple(chunk_id for chunk_id, _ in hits), None)


class ClosedBookPipeline:
    """Asks the generator with no context: measures what the model already knows.

    MultiHop-RAG's articles are 2023 news a model may have seen in training, so every
    retrieval pipeline's answer accuracy is read against this baseline.
    """

    def __init__(
        self, gateway: Gateway, tracer: Tracer, prompt: Prompt, max_tokens: int, name: str
    ) -> None:
        """Generate through ``gateway``; ``name`` labels the per-query traces."""
        self._gateway, self._tracer = gateway, tracer
        self._prompt, self._max_tokens, self._name = prompt, max_tokens, name

    def _body(self, query: Query) -> dict[str, Any]:
        return chat_body(GENERATOR, self._prompt.messages(query.query), max_tokens=self._max_tokens)

    def planned_bodies(self, queries: Sequence[Query]) -> list[dict[str, Any]]:
        """One generator call per query."""
        return [self._body(q) for q in queries]

    async def run(self, query: Query) -> QueryOutput:
        """Generate the answer (cache hits cost $0)."""
        with self._tracer.root(
            self._name, kind="eval", sample_key=query.qid, inputs={"question": query.query}
        ):
            result = await self._gateway.chat(Category.GENERATION, self._body(query))
        return QueryOutput(None, result.text.strip(), result.cost_usd)


def build_pipeline(
    config: RunConfig,
    chunks: Sequence[Chunk],
    gold: Mapping[str, Sequence[GoldFact]],
    *,
    gateway: Gateway | None = None,
    tracer: Tracer | None = None,
    dense: DenseInputs | None = None,
) -> Pipeline:
    """Instantiate the pipeline a config describes.

    Generating pipelines need a gateway and tracer; dense retrieval needs ``dense``.
    """
    match config.retrieval:
        case OracleRetrieval():
            return OraclePipeline(gold, config.retrieval_depth)
        case RandomRetrieval(seed=seed):
            return RandomPipeline([c.chunk_id for c in chunks], config.retrieval_depth, seed)
        case DenseRetrieval():
            if dense is None:
                raise ValueError(f"{config.name} retrieves densely: pass the dense inputs")
            return DensePipeline(dense, config.retrieval_depth)
        case NoRetrieval():
            if config.generation is None or gateway is None or tracer is None:
                raise ValueError(f"{config.name} generates answers: pass a gateway and tracer")
            prompt = get_prompt(config.generation.prompt)
            return ClosedBookPipeline(
                gateway, tracer, prompt, config.generation.max_tokens, config.name
            )
