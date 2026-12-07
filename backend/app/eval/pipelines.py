"""The pipeline interface the runner evaluates, plus the reference pipelines."""

import asyncio
import random
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC
from itertools import chain, zip_longest
from typing import Any, Literal, Protocol

import numpy as np
from openai import PermissionDeniedError

from app.agent.decompose import Decomposer
from app.agent.graph import build_graph
from app.agent.prompts import get_decompose_prompt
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
from app.retrieval.remote import GatewayEmbedder

_PLAN_CONCURRENCY = 16  # retrievals in flight while planning a paid run

PlannedCall = tuple[Category, dict[str, Any]]


class UpstreamNotCachedError(RuntimeError):
    """A stage's paid calls cannot be planned until an earlier stage's calls are cached."""


class StagePendingError(RuntimeError):
    """Planning needs a stage's results first: pre-flight ``calls``, then await ``send()``.

    Raised by ``planned_calls`` when later paid calls depend on the outputs of earlier ones
    that are not cached yet; after ``send()`` the pipeline can plan the rest.
    """

    def __init__(
        self, stage: str, calls: list[PlannedCall], send: Callable[[], Awaitable[None]]
    ) -> None:
        """Describe the pending ``stage``, its paid ``calls`` and how to ``send`` them."""
        super().__init__(f"{stage}: {len(calls)} calls must be sent before planning the rest")
        self.stage, self.calls, self.send = stage, calls, send


@dataclass(frozen=True)
class QueryOutput:
    """What a pipeline returns for one query.

    ``chunk_ids`` is the ranked retrieval (None if the pipeline does not retrieve);
    ``answer`` is the short answer (None if it does not generate); ``details`` holds
    intermediate results worth keeping per query (an agent's search queries, say).
    """

    chunk_ids: tuple[str, ...] | None
    answer: str | None
    cost_usd: float = 0.0
    details: Mapping[str, Any] | None = None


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
        text: str,
        vector: list[float],
        sources: Sequence[str] | None = None,
        days: Sequence[str] | None = None,
    ) -> list[str]:
        hits = await self._dense.store.search(
            self._dense.collection, vector, self._depth, sources=sources, days=days
        )
        dense = [chunk_id for chunk_id, _ in hits]
        if self._lexical is None:
            return dense
        lexical = self._lexical.search(text, self._depth, sources=sources, days=days)
        fused = reciprocal_rank_fusion([dense, lexical], self._rrf_k, [1.0, self._bm25_weight])
        return fused[: self._depth]

    async def run(self, query: Query) -> QueryOutput:
        """Return the nearest chunk IDs, best first."""
        return QueryOutput(
            await self.ranking(query.query, self._dense.query_vectors[query.qid]), None
        )

    async def ranking(self, text: str, vector: np.ndarray) -> tuple[str, ...]:
        """Rank chunks for ``text`` embedded as ``vector`` (outlets and days read from text)."""
        ranking = await self._rank(text, vector.tolist())
        if self._max_per_article is not None:
            ranking = cap_per_article(ranking, self._max_per_article)
        return ranking

    async def _rank(self, text: str, vector: list[float]) -> tuple[str, ...]:
        named = self._outlets.find(text) if self._outlets is not None else ()
        days = find_days(text) if self._dates else ()
        if not named and not days:
            return tuple(await self._search(text, vector))
        ranked: Iterable[str]
        if self._mode == "filter":
            searches = [self._search(text, vector, named), self._search(text, vector)]
            ranked = chain.from_iterable(await asyncio.gather(*searches))
        else:
            searches = [self._search(text, vector, named or None, [day]) for day in days]
            searches += [self._search(text, vector, [o]) for o in named]
            searches.append(self._search(text, vector))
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


@dataclass(frozen=True)
class Answerer:
    """Asks the generator for a short answer, given the top ``context_k`` chunks.

    With ``context_k = 0`` the prompt gets no excerpts (the closed-book baseline).
    """

    gateway: Gateway
    prompt: Prompt
    max_tokens: int
    context_k: int = 0
    excerpts: Mapping[str, Excerpt] = field(default_factory=dict)

    def body(self, question: str, ranking: Sequence[str]) -> dict[str, Any]:
        """Build the chat request for ``question`` with the first ``context_k`` chunks."""
        excerpts = [self.excerpts[cid] for cid in ranking[: self.context_k]]
        messages = self.prompt.messages(question, excerpts)
        return chat_body(GENERATOR, messages, max_tokens=self.max_tokens)

    async def answer(self, question: str, ranking: Sequence[str]) -> tuple[str, float]:
        """Return the stripped answer and its cost (cache hits cost $0)."""
        result = await self.gateway.chat(Category.GENERATION, self.body(question, ranking))
        return result.text.strip(), result.cost_usd


class AgentPipeline:
    """The agent: decompose the question, retrieve for each search query, then answer.

    Runs the agent graph (decompose -> retrieve, then -> answer when an ``answerer`` is
    given). Every search query, and the question itself if ``include_question``, is
    embedded in one request and gets the full dense retrieval; the rankings are interleaved
    round-robin (question first), deduplicated and cut to ``depth``. The question's top
    ``question_lead`` chunks, if set, come before the interleaving.

    Planning is staged, because later calls depend on earlier results: until every
    decomposition is cached, ``planned_calls`` raises ``StagePendingError`` with those
    calls; when answering, it does the same for the embedding calls, whose results decide
    the answer prompts. Decompositions and rankings are memoized per question, so planning
    and the run share them; each query's cost counts every stage once.

    A question the provider's content filter refuses to decompose (HTTP 403) is searched
    as-is; the refusal is kept in the query's ``details``.
    """

    def __init__(
        self,
        dense: DensePipeline,
        depth: int,
        decomposer: Decomposer,
        embedder: GatewayEmbedder,
        *,
        include_question: bool = True,
        question_lead: int = 0,
        answerer: Answerer | None = None,
        tracer: Tracer | None = None,
        name: str = "agent",
    ) -> None:
        """Retrieve with ``dense``; split questions with ``decomposer``; embed with ``embedder``.

        ``tracer`` and ``name`` label one root trace per query (sampled, quota-checked).
        """
        self._dense, self._depth = dense, depth
        self._decomposer, self._embedder = decomposer, embedder
        self._include_question, self._answerer = include_question, answerer
        self._question_lead = question_lead
        self._tracer, self._name = tracer, name
        self._claims: dict[str, tuple[tuple[str, ...], float]] = {}
        self._refused: dict[str, str] = {}
        self._rankings: dict[str, tuple[tuple[str, ...], float]] = {}
        answer = answerer.answer if answerer is not None else None
        self._graph = build_graph(self._decompose, self._retrieve, answer)

    async def _decompose(self, question: str) -> tuple[tuple[str, ...], float]:
        if question not in self._claims:
            try:
                self._claims[question] = await self._decomposer.claims(question)
            except PermissionDeniedError as error:
                self._claims[question], self._refused[question] = ((), 0.0), error.message
        return self._claims[question]

    def _texts(self, question: str, claims: Sequence[str]) -> list[str]:
        texts = [question] if self._include_question or not claims else []
        return list(dict.fromkeys([*texts, *claims]))

    async def _retrieve(
        self, question: str, claims: tuple[str, ...]
    ) -> tuple[tuple[str, ...], float]:
        if question not in self._rankings:
            texts = self._texts(question, claims)
            vectors, cost = await self._embedder.embed_queries_with_cost(texts)
            rankings = await asyncio.gather(
                *(self._dense.ranking(t, v) for t, v in zip(texts, vectors, strict=True))
            )
            lead = rankings[0][: self._question_lead] if texts[0] == question else ()
            rounds = (cid for cid in chain.from_iterable(zip_longest(*rankings)) if cid)
            merged = dict.fromkeys(chain(lead, rounds))
            self._rankings[question] = (tuple(merged)[: self._depth], cost)
        return self._rankings[question]

    async def _each(self, queries: Sequence[Query], step: Callable[[str], Awaitable[Any]]) -> None:
        semaphore = asyncio.Semaphore(_PLAN_CONCURRENCY)

        async def one(question: str) -> None:
            async with semaphore:
                await step(question)

        await asyncio.gather(*(one(q.query) for q in queries))

    async def _retrieve_question(self, question: str) -> None:
        await self._retrieve(question, (await self._decompose(question))[0])

    async def planned_calls(self, queries: Sequence[Query]) -> list[PlannedCall]:
        """List every paid call, raising ``StagePendingError`` for an uncached stage."""
        gateway = self._decomposer.gateway
        decompositions = [(Category.GENERATION, self._decomposer.body(q.query)) for q in queries]
        if not all(
            q.query in self._claims or gateway.is_cached(body)
            for q, (_, body) in zip(queries, decompositions, strict=True)
        ):
            raise StagePendingError(
                "question decomposition",
                decompositions,
                lambda: self._each(queries, self._decompose),
            )
        await self._each(queries, self._decompose)
        sent = [
            c for q, c in zip(queries, decompositions, strict=True) if q.query not in self._refused
        ]
        per_query = {
            q.query: self._embedder.query_bodies(self._texts(q.query, self._claims[q.query][0]))
            for q in queries
        }
        embeddings = [(Category.EMBEDDINGS, b) for bodies in per_query.values() for b in bodies]
        if self._answerer is None:
            return sent + embeddings
        if not all(
            question in self._rankings or all(gateway.is_cached(b) for b in bodies)
            for question, bodies in per_query.items()
        ):
            raise StagePendingError(
                "search-query embeddings",
                embeddings,
                lambda: self._each(queries, self._retrieve_question),
            )
        await self._each(queries, self._retrieve_question)
        answers = [
            (Category.GENERATION, self._answerer.body(q.query, self._rankings[q.query][0]))
            for q in queries
        ]
        return sent + embeddings + answers

    async def run(self, query: Query) -> QueryOutput:
        """Return the merged ranking and, with an answerer, the answer.

        ``details`` holds the search queries (and a content-filter refusal, if any).
        """
        trace = (
            self._tracer.root(
                self._name, kind="eval", sample_key=query.qid, inputs={"question": query.query}
            )
            if self._tracer is not None
            else nullcontext()
        )
        with trace:
            state = await self._graph.ainvoke({"question": query.query, "cost_usd": 0.0})
        details: dict[str, Any] = {"claims": list(state["claims"])}
        if query.query in self._refused:
            details["decompose_refused"] = self._refused[query.query]
        return QueryOutput(state["ranking"], state.get("answer"), state["cost_usd"], details)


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
        self._gateway, self._tracer, self._name = gateway, tracer, name
        self._answerer = Answerer(gateway, prompt, max_tokens, context_k, excerpts or {})
        self._retriever = retriever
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
                return self._answerer.body(query.query, ranking or ())

        bodies = await asyncio.gather(*(plan(q) for q in queries))
        return upstream + [(Category.GENERATION, body) for body in bodies]

    async def run(self, query: Query) -> QueryOutput:
        """Retrieve (if configured) and generate the answer (cache hits cost $0)."""
        with self._tracer.root(
            self._name, kind="eval", sample_key=query.qid, inputs={"question": query.query}
        ):
            ranking, retrieval_cost = await self._retrieve(query)
            answer, cost = await self._answerer.answer(query.query, ranking or ())
        return QueryOutput(ranking, answer, cost + retrieval_cost)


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


def _agent_pipeline(
    config: RunConfig,
    retriever: Pipeline | None,
    gateway: Gateway | None,
    tracer: Tracer | None,
    chunks: Sequence[Chunk],
    articles: Mapping[str, Article] | None,
) -> AgentPipeline:
    agent, generation = config.agent, config.generation
    if agent is None or gateway is None or not isinstance(retriever, DensePipeline):
        raise ValueError(f"{config.name} runs the agent: pass a gateway and dense inputs")
    answerer = None
    if generation is not None:
        if tracer is None or articles is None:
            raise ValueError(f"{config.name} answers with the agent: pass a tracer and articles")
        prompt = get_prompt(generation.prompt)
        excerpts = excerpts_for(chunks, articles)
        answerer = Answerer(
            gateway, prompt, generation.max_tokens, generation.context_k or 0, excerpts
        )
    decomposer = Decomposer(
        gateway, get_decompose_prompt(agent.decompose_prompt), agent.max_tokens, agent.max_claims
    )
    return AgentPipeline(
        retriever,
        config.retrieval_depth,
        decomposer,
        GatewayEmbedder(gateway),
        include_question=agent.include_question,
        question_lead=agent.question_lead or 0,
        answerer=answerer,
        tracer=tracer,
        name=config.name,
    )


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
    ``articles``; the agent needs a gateway and dense inputs.
    """
    retriever = _retriever(config, chunks, gold, dense, articles)
    if config.rerank is not None and retriever is not None:
        if gateway is None or articles is None:
            raise ValueError(f"{config.name} reranks: pass a gateway and the articles")
        documents = {cid: rerank_document(e) for cid, e in excerpts_for(chunks, articles).items()}
        retriever = RerankPipeline(retriever, gateway, config.rerank, documents)
    generation = config.generation
    if config.agent is not None:
        return _agent_pipeline(config, retriever, gateway, tracer, chunks, articles)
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
