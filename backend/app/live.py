"""Answer any question with one of the evaluated systems, one step at a time.

The systems are the evaluated configs themselves: the same retrievers, agent graph, prompts
and gateway as ``hoptrace eval``, so what a visitor sees is what was measured. The router is
the evaluated one too: it reads the question's shape and hands it to the path that shape
names (see ``app.agent.router``).

A ``Corpus`` holds what does not depend on the gateway (chunks, articles, search indexes)
and is loaded once. ``LiveAnswerer`` ties it to a gateway: a normal one answers anything
and pays for what is not cached; a replay gateway answers recorded questions only, offline
and for $0, and reports what each step cost when it was first paid for. ``LiveSystems``
opens both over one corpus. Live questions share one daily spending limit, however they
are asked.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from langsmith.run_trees import RunTree
from openai import PermissionDeniedError

from app.agent.router import Shape, classify
from app.config import REPO_ROOT, Settings
from app.data.chunkset import chunkset_dir, load_chunks
from app.data.multihop import NULL_ANSWER, load_dataset
from app.data.splits import Split, load_split
from app.eval.answers import is_abstention
from app.eval.config import DenseRetrieval, RunConfig, load_config
from app.eval.indexes import ModelsDirNotSetError, load_config_index, models_dir
from app.eval.pipelines import (
    Answerer,
    DenseInputs,
    DensePipeline,
    build_agent,
    build_retriever,
    excerpts_for,
)
from app.eval.routed import RouterConfig, load_router
from app.gateway.client import ApiKeyNotSetError, Gateway, UncachedCallError, build_gateway
from app.gateway.models import EMBEDDER
from app.gateway.recording import ModelCall, current_calls, recording
from app.gateway.tracing import Tracer, build_tracer
from app.generation.prompts import Excerpt, get_prompt
from app.retrieval.local import LocalEmbedder
from app.retrieval.qdrant import QdrantError, QdrantStore, collection_name
from app.retrieval.remote import QWEN3_NAME, GatewayEmbedder

CONFIGS = REPO_ROOT / "configs"
ROUTER = "router"
ROUTER_FILE = "routers/rag-routed.toml"
# What a visitor can choose besides the router, and the evaluated config behind each name.
SYSTEMS = {
    "hybrid": "rag-qwen3-odq-hybrid",
    "agent": "rag-agent-decompose-hybrid-lead8",
    "naive": "rag-dense-bge",
}
LIVE_RUN_ID = "live"  # the ledger's run ID for live questions
LIVE_DAILY_USD = 0.10  # about 900 new questions
TRACE_LINK_SECONDS = 5.0  # how long to wait for LangSmith to say where a trace is

StepName = Literal["route", "decompose", "retrieve", "answer"]
Embed = Callable[[str], Awaitable[tuple[np.ndarray, float]]]


class LiveUnavailableError(RuntimeError):
    """Live questions need something that is missing or not running."""


class UnknownSystemError(ValueError):
    """The requested system is not one of those on offer."""


@dataclass(frozen=True)
class Step:
    """One finished step: its result, what it cost, how long it took and its model calls.

    ``latency_ms`` is the time taken now; a cached call still lists its original time.
    """

    name: StepName
    data: dict[str, Any]
    cost_usd: float
    latency_ms: float
    calls: tuple[ModelCall, ...] = ()


class AnswerPath(Protocol):
    """A system that answers a question in named steps (an agent graph, or one search)."""

    def steps(self, question: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield each step's name and result; ``cost_usd`` in it is that step's cost."""
        ...


class SearchPath:
    """One search, then the answer: the evaluated single-search RAG, for any question."""

    def __init__(self, embed: Embed, retriever: DensePipeline, answerer: Answerer) -> None:
        """Embed with ``embed``, rank with ``retriever``, answer with ``answerer``."""
        self._embed, self._retriever, self._answerer = embed, retriever, answerer

    async def steps(self, question: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield the ``retrieve`` and ``answer`` steps."""
        vector, cost = await self._embed(question)
        ranking = await self._retriever.ranking(question, vector)
        yield "retrieve", {"ranking": ranking, "cost_usd": cost}
        try:
            answer, cost = await self._answerer.answer(question, ranking)
        except PermissionDeniedError as error:  # the provider's content filter
            refusal = {"answer": NULL_ANSWER, "cost_usd": 0.0, "answer_refused": error.message}
            yield "answer", refusal
            return
        yield "answer", {"answer": answer, "cost_usd": cost}


@dataclass(frozen=True)
class RecordedQueries:
    """The dev questions' API embeddings, made in one batch by the evals (cached)."""

    vectors: Mapping[str, np.ndarray] = field(default_factory=dict)  # by question text
    cost_each: float = 0.0


@dataclass(frozen=True)
class Corpus:
    """The loaded configs, their retrievers and the excerpts shown to the generator."""

    router: RouterConfig
    configs: Mapping[str, RunConfig]  # by config name
    retrievers: Mapping[str, DensePipeline]  # by config name; equal settings share one
    excerpts: Mapping[str, Excerpt]  # by chunk ID
    local_embedder: LocalEmbedder | None


def _dense(config: RunConfig) -> DenseRetrieval:
    if not isinstance(config.retrieval, DenseRetrieval) or config.generation is None:
        raise ValueError(f"{config.name} cannot answer live: it must retrieve densely and generate")
    return config.retrieval


async def load_corpus(
    settings: Settings,
    store: QdrantStore,
    *,
    configs_dir: Path = CONFIGS,
    systems: Mapping[str, str] = SYSTEMS,
) -> Corpus:
    """Load every offered config's chunks and index, and make sure Qdrant holds them."""
    router = load_router(configs_dir / ROUTER_FILE)
    names = dict.fromkeys([*systems.values(), *router.routes.values()])
    configs = {name: load_config(configs_dir / f"{name}.toml") for name in names}
    dataset = load_dataset(settings.data_dir / "raw" / "multihop-rag")
    articles = {a.doc_id: a for a in dataset.articles}
    excerpts: dict[str, Excerpt] = {}
    shared: dict[str, DensePipeline] = {}
    retrievers: dict[str, DensePipeline] = {}
    local = False
    for name, config in configs.items():
        retrieval = _dense(config)
        key = json.dumps(
            [config.chunkset, config.retrieval_depth, retrieval.model_dump(mode="json")]
        )
        if key not in shared:
            chunks = load_chunks(chunkset_dir(settings.data_dir / "processed", config.chunkset))
            excerpts |= excerpts_for(chunks, articles)
            index = await load_config_index(
                store, settings, config.chunkset, retrieval, chunks, articles
            )
            dense = DenseInputs(store, collection_name(index.index_id), {})
            retriever = build_retriever(config, chunks, {}, dense, articles)
            assert isinstance(retriever, DensePipeline)
            shared[key] = retriever
        retrievers[name] = shared[key]
        local = local or retrieval.embedder != QWEN3_NAME
    embedder = LocalEmbedder(models_dir(settings)) if local else None
    return Corpus(router, configs, retrievers, excerpts, embedder)


async def recorded_queries(settings: Settings, gateway: Gateway) -> RecordedQueries:
    """Read the dev questions' vectors from the cache, in the batches the evals sent.

    ``gateway`` must be a replay gateway: it raises if the batches are not cached, rather
    than paying for them. The test split is never read.
    """
    qids = set(load_split(Split.DEV, settings.data_dir / "splits"))
    dataset = load_dataset(settings.data_dir / "raw" / "multihop-rag")
    questions = [q.query for q in dataset.queries if q.qid in qids]
    vectors, cost = await GatewayEmbedder(gateway).embed_queries_with_cost(questions)
    return RecordedQueries(dict(zip(questions, vectors, strict=True)), cost / len(questions))


async def _trace_link(run: RunTree) -> str | None:
    """Return the LangSmith page of ``run``, or ``None`` if it cannot be had in time."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(run.get_url), TRACE_LINK_SECONDS)
    except Exception:  # a missing link must never cost the visitor the answer
        return None


class LiveAnswerer:
    """The offered systems behind one gateway."""

    def __init__(
        self,
        corpus: Corpus,
        gateway: Gateway,
        tracer: Tracer,
        *,
        recorded: RecordedQueries | None = None,
        systems: Mapping[str, str] = SYSTEMS,
    ) -> None:
        """Build every path; ``recorded`` questions reuse their evaluated embedding."""
        self._corpus, self._tracer, self._systems = corpus, tracer, dict(systems)
        self._embedder = GatewayEmbedder(gateway)
        self._recorded = recorded or RecordedQueries()
        self._paths = {n: self._path(c, gateway) for n, c in corpus.configs.items()}

    @property
    def systems(self) -> tuple[str, ...]:
        """The names ``ask`` accepts, the router first."""
        return (ROUTER, *self._systems)

    def _path(self, config: RunConfig, gateway: Gateway) -> AnswerPath:
        retriever, generation = self._corpus.retrievers[config.name], config.generation
        if config.agent is not None:
            return build_agent(config, retriever, gateway, self._tracer, self._corpus.excerpts)
        assert generation is not None  # checked when the corpus was loaded
        prompt = get_prompt(generation.prompt)
        context_k = generation.context_k or 0
        answerer = Answerer(
            gateway, prompt, generation.max_tokens, context_k, self._corpus.excerpts
        )
        api = _dense(config).embedder == QWEN3_NAME
        return SearchPath(self._embed_api if api else self._embed_local, retriever, answerer)

    async def _embed_api(self, question: str) -> tuple[np.ndarray, float]:
        vector = self._recorded.vectors.get(question)
        if vector is not None:
            cost = self._recorded.cost_each
            if (calls := current_calls()) is not None:
                provider, model = EMBEDDER.provider, EMBEDDER.model
                calls.append(
                    ModelCall("embedding", model, provider, None, None, cost, None, cached=True)
                )
            return vector, cost
        vectors, cost = await self._embedder.embed_queries_with_cost([question])
        return vectors[0], cost

    async def _embed_local(self, question: str) -> tuple[np.ndarray, float]:
        assert self._corpus.local_embedder is not None
        vectors = await asyncio.to_thread(self._corpus.local_embedder.embed_queries, [question])
        return vectors[0], 0.0

    def _sources(self, ranking: Sequence[str], context_k: int) -> list[dict[str, Any]]:
        sources = []
        for rank, chunk_id in enumerate(ranking[:context_k], start=1):
            excerpt = self._corpus.excerpts[chunk_id]
            sources.append(
                {
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "source": excerpt.source,
                    "published_at": excerpt.published_at.isoformat(),
                    "title": excerpt.title,
                    "text": excerpt.text,
                }
            )
        return sources

    def _data(self, name: str, result: dict[str, Any], context_k: int) -> dict[str, Any]:
        """Turn a step's raw result into what is shown, with excerpts for chunk IDs."""
        kept = {k: v for k, v in result.items() if k.endswith(("_refused", "_notes"))}
        if name == "decompose":
            return {"queries": list(result["claims"]), **kept}
        if name == "retrieve":
            ranking = list(result["ranking"])
            return {"ranking": ranking, "sources": self._sources(ranking, context_k)}
        return {"answer": result["answer"], "abstained": is_abstention(result["answer"]), **kept}

    async def _produce(
        self,
        question: str,
        system: str,
        queue: asyncio.Queue,
        on_trace: Callable[[str], None] | None,
    ) -> None:
        started = time.perf_counter()

        def lap() -> float:
            nonlocal started
            now = time.perf_counter()
            elapsed, started = (now - started) * 1000, now
            return elapsed

        root = self._tracer.root(
            f"live:{system}", kind="live", sample_key=question, inputs={"question": question}
        )
        with root as run, recording() as calls:
            link = asyncio.create_task(_trace_link(run)) if run and on_trace else None
            if system == ROUTER:
                shape: Shape = classify(question)
                config = self._corpus.configs[self._corpus.router.routes[shape]]
                data = {"shape": str(shape), "config": config.name}
                await queue.put(Step("route", data, 0.0, lap()))
            else:
                config = self._corpus.configs[self._systems[system]]
            context_k = config.generation.context_k or 0 if config.generation else 0
            async for name, result in self._paths[config.name].steps(question):
                data = self._data(name, result, context_k)
                await queue.put(Step(name, data, result["cost_usd"], lap(), tuple(calls)))
                calls.clear()
            if link and on_trace and (url := await link):
                on_trace(url)

    async def ask(
        self,
        question: str,
        system: str = ROUTER,
        on_trace: Callable[[str], None] | None = None,
    ) -> AsyncIterator[Step]:
        """Answer ``question`` with ``system``, yielding each step as it finishes.

        ``on_trace`` gets the address of the question's LangSmith trace, if it was traced.

        The work runs in its own task, so the trace around it opens and closes in one
        context; closing the iterator early cancels it and no further call is sent.
        """
        if system not in self.systems:
            raise UnknownSystemError(f"no system {system!r}; choose {', '.join(self.systems)}")
        queue: asyncio.Queue[Step | None] = asyncio.Queue()
        task = asyncio.create_task(self._produce(question, system, queue, on_trace))
        task.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (step := await queue.get()) is not None:
                yield step
            await task  # re-raise what stopped it
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task


class LiveSystems:
    """The live systems of one process: opened on first use, then kept open.

    A failed opening (Qdrant not running, say) is reported and tried again on the next use.
    """

    def __init__(self, settings: Settings) -> None:
        """Open nothing yet."""
        self._settings = settings
        self._lock = asyncio.Lock()
        self._open: tuple[Corpus, dict[bool, LiveAnswerer]] | None = None
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> "LiveSystems":
        """Use as an async context manager."""
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close everything that was opened."""
        await self._stack.aclose()

    async def _load(self) -> tuple[Corpus, dict[bool, LiveAnswerer]]:
        settings = self._settings
        async with AsyncExitStack() as stack:
            store = await stack.enter_async_context(QdrantStore(settings.qdrant_url))
            paid = await stack.enter_async_context(
                build_gateway(settings, run_id=LIVE_RUN_ID, daily_limit_usd=LIVE_DAILY_USD)
            )
            free = await stack.enter_async_context(
                build_gateway(settings, run_id=LIVE_RUN_ID, replay=True)
            )
            tracer = build_tracer(settings)
            stack.callback(tracer.close)
            corpus = await load_corpus(settings, store)
            try:
                recorded = await recorded_queries(settings, free)
            except UncachedCallError:  # no eval has recorded them here
                recorded = RecordedQueries()
            cached = replace(recorded, cost_each=0.0)  # a live question pays only for new calls
            answerers = {
                False: LiveAnswerer(corpus, paid, tracer, recorded=cached),
                True: LiveAnswerer(corpus, free, Tracer(None, None, "replay"), recorded=recorded),
            }
            self._stack = stack.pop_all()
        return corpus, answerers

    async def _opened(self) -> tuple[Corpus, dict[bool, LiveAnswerer]]:
        async with self._lock:
            if self._open is None:
                try:
                    self._open = await self._load()
                except (
                    ApiKeyNotSetError,
                    FileNotFoundError,  # a chunk set, index, model or price snapshot
                    ModelsDirNotSetError,
                    QdrantError,
                ) as exc:
                    raise LiveUnavailableError(f"cannot answer live questions: {exc}") from exc
            return self._open

    async def corpus(self) -> Corpus:
        """Return the loaded corpus."""
        return (await self._opened())[0]

    async def answerer(self, *, replay: bool) -> LiveAnswerer:
        """Return the systems; with ``replay`` they answer from the cache only, for $0."""
        return (await self._opened())[1][replay]


def system_of(config_name: str, corpus: Corpus, systems: Mapping[str, str] = SYSTEMS) -> str:
    """Return the offered system that answers like an eval run of ``config_name``."""
    offered = {corpus.router.name: ROUTER, **{name: system for system, name in systems.items()}}
    if config_name not in offered:
        raise UnknownSystemError(
            f"{config_name} is not offered live; choose a run of one of: {', '.join(offered)}"
        )
    return offered[config_name]


async def check_run(
    answerer: LiveAnswerer,
    system: str,
    rows: Sequence[dict[str, Any]],
    questions: Mapping[str, str],
    concurrency: int = 8,
) -> dict[str, Any]:
    """Answer every question of an eval run live and count the rows that differ.

    Compares the route, the whole ranking and the answer. Meant for a replay gateway, so it
    proves at $0 that the live system is the evaluated one.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def differs(row: dict[str, Any]) -> list[str]:
        async with semaphore:
            steps = {s.name: s.data async for s in answerer.ask(questions[row["qid"]], system)}
        live = {
            "route": steps["route"]["shape"] if "route" in steps else None,
            "retrieved": steps["retrieve"]["ranking"],
            "answer": steps["answer"]["answer"],
        }
        return [key for key, value in live.items() if value != row.get(key)]

    found = await asyncio.gather(*(differs(row) for row in rows))
    different = {row["qid"]: keys for row, keys in zip(rows, found, strict=True) if keys}
    return {
        "system": system,
        "questions": len(rows),
        "identical": len(rows) - len(different),
        "different": different,
    }
