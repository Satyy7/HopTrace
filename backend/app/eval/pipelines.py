"""The pipeline interface the runner evaluates, plus the reference pipelines."""

import asyncio
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, zip_longest
from typing import Any, Literal, Protocol

import numpy as np

from app.data.chunking import Chunk
from app.data.gold import GoldFact
from app.data.multihop import Article, Query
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
from app.generation.prompts import Excerpt, Prompt, get_prompt
from app.retrieval.dates import find_days
from app.retrieval.outlets import OutletMatcher
from app.retrieval.qdrant import QdrantStore

_PLAN_CONCURRENCY = 16  # retrievals in flight while planning a paid run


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

    async def planned_bodies(self, queries: Sequence[Query]) -> list[dict[str, Any]]:
        """Request bodies of the paid calls ``run`` will make, for the pre-flight estimate."""
        ...

    async def run(self, query: Query) -> QueryOutput:
        """Process one query."""
        ...


class _Free:
    """Mixin for pipelines that make no paid calls."""

    async def planned_bodies(self, queries: Sequence[Query]) -> list[dict[str, Any]]:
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
    """Returns the ``depth`` chunks nearest to the query vector (exact cosine search).

    With an outlet ``mode`` or ``dates`` (see ``DenseRetrieval``), questions that name
    outlets (found by ``outlets``) or publication days also search those outlets' or days'
    chunks; every ranking is still ``depth`` long.
    """

    def __init__(
        self,
        dense: DenseInputs,
        depth: int,
        mode: Literal["filter", "quota"] | None = None,
        outlets: OutletMatcher | None = None,
        *,
        dates: bool = False,
    ) -> None:
        """Search ``dense.collection`` with the precomputed query vectors."""
        if (mode is None) != (outlets is None):
            raise ValueError("an outlet mode needs an outlet matcher, and only then")
        if dates and mode == "filter":
            raise ValueError("date rankings are interleaved: use them with the outlet quota")
        self._dense, self._depth = dense, depth
        self._mode, self._outlets, self._dates = mode, outlets, dates

    async def _search(
        self,
        vector: list[float],
        sources: Sequence[str] | None = None,
        days: Sequence[str] | None = None,
    ) -> list[str]:
        hits = await self._dense.store.search(
            self._dense.collection, vector, self._depth, sources=sources, days=days
        )
        return [chunk_id for chunk_id, _ in hits]

    async def run(self, query: Query) -> QueryOutput:
        """Return the nearest chunk IDs, best first."""
        vector = self._dense.query_vectors[query.qid].tolist()
        named = self._outlets.find(query.query) if self._outlets is not None else ()
        days = find_days(query.query) if self._dates else ()
        if not named and not days:
            return QueryOutput(tuple(await self._search(vector)), None)
        ranked: Iterable[str]
        if self._mode == "filter":
            searches = [self._search(vector, named), self._search(vector)]
            ranked = chain.from_iterable(await asyncio.gather(*searches))
        else:
            searches = [self._search(vector, named or None, [day]) for day in days]
            searches += [self._search(vector, [o]) for o in named] + [self._search(vector)]
            rounds = zip_longest(*await asyncio.gather(*searches))
            ranked = (cid for cid in chain.from_iterable(rounds) if cid is not None)
        return QueryOutput(tuple(dict.fromkeys(ranked))[: self._depth], None)


class GeneratingPipeline:
    """Optionally retrieves, then asks the generator for a short answer.

    Without a retriever this is the closed-book baseline: MultiHop-RAG's articles are 2023
    news a model may have seen in training, so every RAG pipeline's answer accuracy is read
    against it. With a retriever, the top ``context_k`` chunks (in rank order) go into the
    prompt as excerpts with source, time and title, and the full ranking is returned for
    the retrieval metrics.

    Rankings are memoized per query: the pre-flight estimate needs the exact prompts, so it
    retrieves first, and the run reuses those results instead of searching again.
    """

    def __init__(
        self,
        gateway: Gateway,
        tracer: Tracer,
        prompt: Prompt,
        max_tokens: int,
        name: str,
        retriever: Pipeline | None = None,
        context_k: int = 0,
        excerpts: Mapping[str, Excerpt] | None = None,
    ) -> None:
        """Generate through ``gateway``; ``name`` labels the per-query traces."""
        self._gateway, self._tracer = gateway, tracer
        self._prompt, self._max_tokens, self._name = prompt, max_tokens, name
        self._retriever, self._context_k = retriever, context_k
        self._excerpts = excerpts or {}
        self._rankings: dict[str, tuple[str, ...]] = {}

    async def _retrieve(self, query: Query) -> tuple[str, ...] | None:
        if self._retriever is None:
            return None
        if query.qid not in self._rankings:
            output = await self._retriever.run(query)
            self._rankings[query.qid] = output.chunk_ids or ()
        return self._rankings[query.qid]

    def _body(self, query: Query, ranking: tuple[str, ...] | None) -> dict[str, Any]:
        excerpts = [self._excerpts[cid] for cid in (ranking or ())[: self._context_k]]
        messages = self._prompt.messages(query.query, excerpts)
        return chat_body(GENERATOR, messages, max_tokens=self._max_tokens)

    async def planned_bodies(self, queries: Sequence[Query]) -> list[dict[str, Any]]:
        """One generator call per query, with its retrieved context."""
        semaphore = asyncio.Semaphore(_PLAN_CONCURRENCY)

        async def plan(query: Query) -> dict[str, Any]:
            async with semaphore:
                return self._body(query, await self._retrieve(query))

        return list(await asyncio.gather(*(plan(q) for q in queries)))

    async def run(self, query: Query) -> QueryOutput:
        """Retrieve (if configured) and generate the answer (cache hits cost $0)."""
        with self._tracer.root(
            self._name, kind="eval", sample_key=query.qid, inputs={"question": query.query}
        ):
            ranking = await self._retrieve(query)
            result = await self._gateway.chat(Category.GENERATION, self._body(query, ranking))
        return QueryOutput(ranking, result.text.strip(), result.cost_usd)


def excerpts_for(chunks: Sequence[Chunk], articles: Mapping[str, Article]) -> dict[str, Excerpt]:
    """Every chunk as a prompt excerpt, with its article's source, time and title."""
    return {
        c.chunk_id: Excerpt(
            source=articles[c.doc_id].source,
            published_at=articles[c.doc_id].published_at,
            title=articles[c.doc_id].title,
            text=c.text,
        )
        for c in chunks
    }


def _retriever(
    config: RunConfig,
    chunks: Sequence[Chunk],
    gold: Mapping[str, Sequence[GoldFact]],
    dense: DenseInputs | None,
    articles: Mapping[str, Article] | None,
) -> Pipeline | None:
    match config.retrieval:
        case OracleRetrieval():
            return OraclePipeline(gold, config.retrieval_depth)
        case RandomRetrieval(seed=seed):
            return RandomPipeline([c.chunk_id for c in chunks], config.retrieval_depth, seed)
        case DenseRetrieval(outlets=mode, dates=dates):
            if dense is None:
                raise ValueError(f"{config.name} retrieves densely: pass the dense inputs")
            matcher = None
            if mode is not None:
                if articles is None:
                    raise ValueError(f"{config.name} matches outlet names: pass the articles")
                matcher = OutletMatcher(a.source for a in articles.values())
            return DensePipeline(
                dense, config.retrieval_depth, mode, matcher, dates=dates is not None
            )
        case NoRetrieval():
            return None


def build_pipeline(
    config: RunConfig,
    chunks: Sequence[Chunk],
    gold: Mapping[str, Sequence[GoldFact]],
    *,
    gateway: Gateway | None = None,
    tracer: Tracer | None = None,
    dense: DenseInputs | None = None,
    articles: Mapping[str, Article] | None = None,
) -> Pipeline:
    """Instantiate the pipeline a config describes.

    Generating pipelines need a gateway and tracer (and ``articles`` when the prompt takes
    context); dense retrieval needs ``dense`` (and ``articles`` to match outlet names).
    """
    retriever = _retriever(config, chunks, gold, dense, articles)
    generation = config.generation
    if generation is None:
        if retriever is None:
            raise ValueError(f"{config.name} neither retrieves nor generates")
        return retriever
    if gateway is None or tracer is None:
        raise ValueError(f"{config.name} generates answers: pass a gateway and tracer")
    prompt = get_prompt(generation.prompt)
    excerpts = None
    if prompt.uses_context:
        if articles is None:
            raise ValueError(f"{config.name} puts excerpts in the prompt: pass the articles")
        excerpts = excerpts_for(chunks, articles)
    return GeneratingPipeline(
        gateway,
        tracer,
        prompt,
        generation.max_tokens,
        config.name,
        retriever=retriever,
        context_k=generation.context_k or 0,
        excerpts=excerpts,
    )
