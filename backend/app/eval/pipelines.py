"""The pipeline interface the runner evaluates, plus the reference pipelines."""

import asyncio
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC
from itertools import chain, zip_longest
from typing import Any, Literal, Protocol

import numpy as np

from app.data.chunking import Chunk
from app.data.gold import GoldFact
from app.data.multihop import Article, Query
from app.eval.config import (
    BM25,
    DenseRetrieval,
    LexicalRetrieval,
    NoRetrieval,
    OracleRetrieval,
    RandomRetrieval,
    Rerank,
    RunConfig,
)
from app.gateway.budget import Category
from app.gateway.client import Gateway
from app.gateway.models import GENERATOR, RERANKERS, chat_body, rerank_body
from app.gateway.tracing import Tracer
from app.generation.prompts import Excerpt, Prompt, get_prompt
from app.retrieval.dates import find_days
from app.retrieval.diversity import cap_per_article
from app.retrieval.lexical import BM25Index, reciprocal_rank_fusion
from app.retrieval.outlets import OutletMatcher
from app.retrieval.passages import Headers, passage_texts, with_header
from app.retrieval.qdrant import QdrantStore

_PLAN_CONCURRENCY = 16  # retrievals in flight while planning a paid run

PlannedCall = tuple[Category, dict[str, Any]]


class UpstreamNotCachedError(RuntimeError):
    """A stage's paid calls cannot be planned until an earlier stage's calls are cached."""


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

    async def planned_calls(self, queries: Sequence[Query]) -> list[PlannedCall]:
        """Category and request body of every paid call ``run`` will make (pre-flight)."""
        ...

    async def run(self, query: Query) -> QueryOutput:
        """Process one query."""
        ...


class _Free:
    """Mixin for pipelines that make no paid calls."""

    async def planned_calls(self, queries: Sequence[Query]) -> list[PlannedCall]:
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


class LexicalPipeline(_Free):
    """Returns the ``depth`` chunks with the highest BM25 score for the question."""

    def __init__(self, index: BM25Index, depth: int) -> None:
        """Search ``index``."""
        self._index, self._depth = index, depth

    async def run(self, query: Query) -> QueryOutput:
        """Return the best-matching chunk IDs, best first."""
        return QueryOutput(tuple(self._index.search(query.query, self._depth)), None)


class DensePipeline(_Free):
    """Returns the ``depth`` chunks nearest to the query vector (exact cosine search).

    With an outlet ``mode`` or ``dates`` (see ``DenseRetrieval``), questions that name
    outlets (found by ``outlets``) or publication days also search those outlets' or days'
    chunks; every ranking is still ``depth`` long. With a ``lexical`` index, every vector
    search is fused with a BM25 search under the same restriction (RRF with ``rrf_k``, the
    BM25 ranking weighted by ``bm25_weight``). With ``max_per_article``, each article's
    chunks beyond that many move behind the others (``cap_per_article``).
    """

    def __init__(
        self,
        dense: DenseInputs,
        depth: int,
        mode: Literal["filter", "quota"] | None = None,
        outlets: OutletMatcher | None = None,
        *,
        dates: bool = False,
        lexical: BM25Index | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        max_per_article: int | None = None,
    ) -> None:
        """Search ``dense.collection`` with the precomputed query vectors."""
        if (mode is None) != (outlets is None):
            raise ValueError("an outlet mode needs an outlet matcher, and only then")
        if dates and mode == "filter":
            raise ValueError("date rankings are interleaved: use them with the outlet quota")
        self._dense, self._depth = dense, depth
        self._mode, self._outlets, self._dates = mode, outlets, dates
        self._lexical, self._rrf_k, self._bm25_weight = lexical, rrf_k, bm25_weight
        self._max_per_article = max_per_article

    async def _search(
        self,
        query: Query,
        sources: Sequence[str] | None = None,
        days: Sequence[str] | None = None,
    ) -> list[str]:
        vector = self._dense.query_vectors[query.qid].tolist()
        hits = await self._dense.store.search(
            self._dense.collection, vector, self._depth, sources=sources, days=days
        )
        dense = [chunk_id for chunk_id, _ in hits]
        if self._lexical is None:
            return dense
        lexical = self._lexical.search(query.query, self._depth, sources=sources, days=days)
        fused = reciprocal_rank_fusion([dense, lexical], self._rrf_k, [1.0, self._bm25_weight])
        return fused[: self._depth]

    async def run(self, query: Query) -> QueryOutput:
        """Return the nearest chunk IDs, best first."""
        ranking = await self._rank(query)
        if self._max_per_article is not None:
            ranking = cap_per_article(ranking, self._max_per_article)
        return QueryOutput(ranking, None)

    async def _rank(self, query: Query) -> tuple[str, ...]:
        named = self._outlets.find(query.query) if self._outlets is not None else ()
        days = find_days(query.query) if self._dates else ()
        if not named and not days:
            return tuple(await self._search(query))
        ranked: Iterable[str]
        if self._mode == "filter":
            searches = [self._search(query, named), self._search(query)]
            ranked = chain.from_iterable(await asyncio.gather(*searches))
        else:
            searches = [self._search(query, named or None, [day]) for day in days]
            searches += [self._search(query, [o]) for o in named] + [self._search(query)]
            rounds = zip_longest(*await asyncio.gather(*searches))
            ranked = (cid for cid in chain.from_iterable(rounds) if cid is not None)
        return tuple(dict.fromkeys(ranked))[: self._depth]


def rerank_document(excerpt: Excerpt) -> str:
    """Render a chunk for the reranker: outlet, day and title, then the text.

    Questions name outlets, dates and stories, so the reranker gets the same metadata the
    generator sees in its excerpts.
    """
    return with_header(excerpt.source, excerpt.published_at, excerpt.title, excerpt.text)


class RerankPipeline:
    """Reorders the top ``depth`` chunks of a retriever's ranking with an API reranker.

    Chunks below ``depth`` keep their order after the reranked ones. Candidate rankings are
    memoized, so planning (the pre-flight) and the run share one retrieval.
    """

    def __init__(
        self,
        retriever: Pipeline,
        gateway: Gateway,
        rerank: Rerank,
        documents: Mapping[str, str],
    ) -> None:
        """Rerank with ``rerank.model``; ``documents`` maps chunk IDs to reranker text."""
        self._retriever, self._gateway = retriever, gateway
        self._spec, self._depth = RERANKERS[rerank.model], rerank.depth
        self._documents = documents
        self._candidates: dict[str, tuple[str, ...]] = {}

    async def _candidates_for(self, query: Query) -> tuple[str, ...]:
        if query.qid not in self._candidates:
            output = await self._retriever.run(query)
            self._candidates[query.qid] = output.chunk_ids or ()
        return self._candidates[query.qid]

    def _body(self, query: Query, candidates: tuple[str, ...]) -> dict[str, Any]:
        top = [self._documents[cid] for cid in candidates[: self._depth]]
        return rerank_body(self._spec, query.query, top)

    async def planned_calls(self, queries: Sequence[Query]) -> list[PlannedCall]:
        """One rerank call per query that retrieved anything."""
        semaphore = asyncio.Semaphore(_PLAN_CONCURRENCY)

        async def plan(query: Query) -> tuple[Query, tuple[str, ...]]:
            async with semaphore:
                return query, await self._candidates_for(query)

        planned = await asyncio.gather(*(plan(q) for q in queries))
        return [(Category.RERANK, self._body(q, c)) for q, c in planned if c]

    async def run(self, query: Query) -> QueryOutput:
        """Return the reranked top ``depth``, then the rest of the retrieved ranking."""
        candidates = await self._candidates_for(query)
        if not candidates:
            return QueryOutput(candidates, None)
        top = candidates[: self._depth]
        result = await self._gateway.rerank(Category.RERANK, self._body(query, candidates))
        order = result.ranking
        if sorted(order) != list(range(len(top))):
            raise ValueError(f"reranker returned indices {order} for {len(top)} documents")
        reranked = tuple(top[i] for i in order) + candidates[self._depth :]
        return QueryOutput(reranked, None, result.cost_usd)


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
        self._rankings: dict[str, tuple[tuple[str, ...], float]] = {}

    async def _retrieve(self, query: Query) -> tuple[tuple[str, ...] | None, float]:
        """Return the ranking and what retrieving it cost (only the first time)."""
        if self._retriever is None:
            return None, 0.0
        if query.qid in self._rankings:
            return self._rankings[query.qid][0], 0.0
        output = await self._retriever.run(query)
        self._rankings[query.qid] = (output.chunk_ids or (), output.cost_usd)
        return self._rankings[query.qid]

    def _body(self, query: Query, ranking: tuple[str, ...] | None) -> dict[str, Any]:
        excerpts = [self._excerpts[cid] for cid in (ranking or ())[: self._context_k]]
        messages = self._prompt.messages(query.query, excerpts)
        return chat_body(GENERATOR, messages, max_tokens=self._max_tokens)

    async def planned_calls(self, queries: Sequence[Query]) -> list[PlannedCall]:
        """List the retriever's paid calls, then one generator call per query with its context.

        Planning the prompts needs the final rankings, so a retriever with paid calls (a
        reranker) must have them all cached first; otherwise planning would spend money.
        """
        upstream = await self._retriever.planned_calls(queries) if self._retriever else []
        if any(not self._gateway.is_cached(body) for _, body in upstream):
            raise UpstreamNotCachedError(
                f"{self._name}: the retriever's paid calls are not cached, and the generation "
                "estimate needs their results; run the retrieval-only config on this split first"
            )
        semaphore = asyncio.Semaphore(_PLAN_CONCURRENCY)

        async def plan(query: Query) -> dict[str, Any]:
            async with semaphore:
                ranking, _ = await self._retrieve(query)
                return self._body(query, ranking)

        bodies = await asyncio.gather(*(plan(q) for q in queries))
        return upstream + [(Category.GENERATION, body) for body in bodies]

    async def run(self, query: Query) -> QueryOutput:
        """Retrieve (if configured) and generate the answer (cache hits cost $0)."""
        with self._tracer.root(
            self._name, kind="eval", sample_key=query.qid, inputs={"question": query.query}
        ):
            ranking, retrieval_cost = await self._retrieve(query)
            result = await self._gateway.chat(Category.GENERATION, self._body(query, ranking))
        return QueryOutput(ranking, result.text.strip(), result.cost_usd + retrieval_cost)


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


def chunk_metadata(
    chunks: Sequence[Chunk], articles: Mapping[str, Article]
) -> dict[str, dict[str, str]]:
    """Each chunk's outlet and UTC publication day, the fields searches can be restricted by."""
    return {
        c.chunk_id: {
            "source": articles[c.doc_id].source,
            "day": articles[c.doc_id].published_at.astimezone(UTC).date().isoformat(),
        }
        for c in chunks
    }


def bm25_index(
    chunks: Sequence[Chunk],
    articles: Mapping[str, Article],
    params: BM25,
    headers: Headers | None = None,
) -> BM25Index:
    """Build a BM25 index over the chunks' passage text, restrictable by outlet and day."""
    metadata = chunk_metadata(chunks, articles)
    return BM25Index(
        [c.chunk_id for c in chunks],
        passage_texts(chunks, articles, headers),
        [metadata[c.chunk_id] for c in chunks],
        k1=params.k1,
        b=params.b,
    )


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
        case LexicalRetrieval(bm25=params):
            if articles is None:
                raise ValueError(f"{config.name} searches by keyword: pass the articles")
            return LexicalPipeline(bm25_index(chunks, articles, params), config.retrieval_depth)
        case DenseRetrieval(
            outlets=mode, dates=dates, hybrid=hybrid, headers=headers, max_per_article=cap
        ):
            if dense is None:
                raise ValueError(f"{config.name} retrieves densely: pass the dense inputs")
            if (mode is not None or hybrid is not None) and articles is None:
                raise ValueError(f"{config.name} uses outlet names or BM25: pass the articles")
            matcher = lexical = None
            if mode is not None:
                matcher = OutletMatcher(a.source for a in articles.values())
            if hybrid is not None:
                lexical = bm25_index(chunks, articles, hybrid.bm25, headers)
            return DensePipeline(
                dense,
                config.retrieval_depth,
                mode,
                matcher,
                dates=dates is not None,
                lexical=lexical,
                rrf_k=hybrid.rrf_k if hybrid is not None else 60,
                bm25_weight=hybrid.bm25_weight if hybrid is not None else 1.0,
                max_per_article=cap,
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
    context); dense retrieval needs ``dense`` (and ``articles`` to match outlet names or
    build the BM25 index); BM25 retrieval needs ``articles``; reranking needs a gateway and
    ``articles``.
    """
    retriever = _retriever(config, chunks, gold, dense, articles)
    if config.rerank is not None and retriever is not None:
        if gateway is None or articles is None:
            raise ValueError(f"{config.name} reranks: pass a gateway and the articles")
        documents = {cid: rerank_document(e) for cid, e in excerpts_for(chunks, articles).items()}
        retriever = RerankPipeline(retriever, gateway, config.rerank, documents)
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
