import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import httpx2
import numpy as np
import pytest
from openai import AsyncOpenAI

from app.agent.check import Checker
from app.agent.decompose import Decomposer
from app.agent.prompts import CHECK_V1, DECOMPOSE_V2
from app.data.chunking import Chunk
from app.data.multihop import NULL_ANSWER, Query, load_dataset
from app.eval.config import (
    BM25,
    Agent,
    DenseRetrieval,
    Generation,
    Hybrid,
    LexicalRetrieval,
    NoRetrieval,
    OracleRetrieval,
    Rerank,
    RunConfig,
)
from app.eval.pipelines import (
    AgentPipeline,
    Answerer,
    DenseInputs,
    DensePipeline,
    GeneratingPipeline,
    LexicalPipeline,
    QueryOutput,
    RerankPipeline,
    StagePendingError,
    UpstreamNotCachedError,
    bm25_index,
    build_pipeline,
    chunk_metadata,
    excerpts_for,
    rerank_document,
)
from app.gateway.budget import BudgetGuard, Category
from app.gateway.cache import ResponseCache
from app.gateway.client import CallResult, Gateway
from app.gateway.ledger import Ledger
from app.gateway.models import EMBEDDER, GENERATOR
from app.gateway.pricing import Price, PriceSnapshot
from app.gateway.tracing import Tracer
from app.generation.prompts import CLOSED_BOOK_V1, RAG_V1, RAG_V3, Excerpt
from app.retrieval.index import DenseIndex
from app.retrieval.lexical import BM25Index
from app.retrieval.outlets import OutletMatcher
from app.retrieval.qdrant import QdrantStore, collection_name
from app.retrieval.remote import GatewayEmbedder

OFF = Tracer(client=None, quota=None, project="test")


class _FakeGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[Category, dict[str, Any]]] = []

    async def chat(self, category: Category, body: dict[str, Any]) -> CallResult:
        self.calls.append((category, body))
        response = {"choices": [{"message": {"content": "  Sam Bankman-Fried\n"}}]}
        return CallResult(response, 2e-6, cache_hit=False, latency_ms=1.0)


def _config(**generation: Any) -> RunConfig:
    return RunConfig(
        name="cb",
        chunkset="chunks-0123456789ab",
        retrieval=NoRetrieval(kind="none"),
        generation=Generation(prompt="closed-book-v1", **generation),
    )


def test_closed_book_asks_the_generator_without_context(toy_raw: Path) -> None:
    query = load_dataset(toy_raw).queries[0]
    gateway = _FakeGateway()
    pipeline = build_pipeline(_config(max_tokens=32), [], {}, gateway=gateway, tracer=OFF)
    assert isinstance(pipeline, GeneratingPipeline)

    output = asyncio.run(pipeline.run(query))
    assert output.chunk_ids is None
    assert output.answer == "Sam Bankman-Fried" and output.cost_usd == 2e-6
    [(category, body)] = gateway.calls
    assert category is Category.GENERATION
    assert body["model"] == GENERATOR.model and body["max_tokens"] == 32
    assert body["reasoning"] == {"enabled": False}
    assert body["provider"] == {"only": [GENERATOR.provider], "allow_fallbacks": False}
    assert body["messages"] == CLOSED_BOOK_V1.messages(query.query)


def test_planned_calls_match_the_calls_made(toy_raw: Path) -> None:
    queries = load_dataset(toy_raw).queries
    gateway = _FakeGateway()
    pipeline = build_pipeline(_config(), [], {}, gateway=gateway, tracer=OFF)
    planned = asyncio.run(pipeline.planned_calls(queries))
    for query in queries:
        asyncio.run(pipeline.run(query))
    assert planned == gateway.calls


def test_free_pipelines_plan_no_paid_calls(toy_raw: Path) -> None:
    oracle = RunConfig(
        name="o", chunkset="chunks-0123456789ab", retrieval=OracleRetrieval(kind="oracle")
    )
    queries = load_dataset(toy_raw).queries
    assert asyncio.run(build_pipeline(oracle, [], {}).planned_calls(queries)) == []


def test_generating_pipeline_needs_a_gateway() -> None:
    with pytest.raises(ValueError, match="pass a gateway and tracer"):
        build_pipeline(_config(), [], {})


def test_dense_pipeline_returns_nearest_chunks(toy_raw: Path, fake_qdrant, hash_embedder) -> None:
    query = load_dataset(toy_raw).queries[0]
    chunk_ids = [f"d-a:{i:03d}" for i in range(6)]
    vectors = hash_embedder.embed_documents([f"t{i}" for i in range(6)])
    index = DenseIndex("idx-0123456789ab", Path("unused"), chunk_ids, vectors, {})
    config = RunConfig(
        name="dense",
        chunkset="chunks-0123456789ab",
        retrieval_depth=3,
        retrieval=DenseRetrieval(kind="dense"),
    )

    async def scenario() -> tuple[str, ...] | None:
        async with QdrantStore("http://q.test", transport=httpx2.MockTransport(fake_qdrant)) as s:
            await s.load(index, [{"source": "Wired", "day": "2023-10-01"}] * 6)
            dense = DenseInputs(s, collection_name(index.index_id), {query.qid: vectors[4]})
            pipeline = build_pipeline(config, [], {}, dense=dense)
            assert await pipeline.planned_calls([query]) == []
            return (await pipeline.run(query)).chunk_ids

    ranked = asyncio.run(scenario())
    assert ranked is not None and len(ranked) == 3 and ranked[0] == "d-a:004"
    with pytest.raises(ValueError, match="pass the dense inputs"):
        build_pipeline(config, [], {})


UNFILTERED = ["u1", "w1", "u2", "f1", "u3"]
FILTERED = {
    ("Wired",): ["w1", "w2", "w3"],
    ("Fortune",): ["f1", "f2"],
    ("Wired", "Fortune"): ["f1", "w1", "w2"],
    ("Wired", "Fortune", "2023-10-02"): ["f2"],
    ("Wired", "Fortune", "2023-10-07"): ["w3", "w2"],
    ("2023-10-07",): ["x1", "w3"],
}


class _StubStore:
    """Fixed rankings per outlet and day filter; records the filters searched."""

    def __init__(self) -> None:
        self.filters: list[tuple[str, ...] | None] = []

    async def search(
        self, name, vector, limit, *, sources=None, days=None
    ) -> list[tuple[str, float]]:
        key = None if sources is None and days is None else (*(sources or ()), *(days or ()))
        self.filters.append(key)
        ranking = UNFILTERED if key is None else FILTERED[key]
        return [(cid, 0.0) for cid in ranking[:limit]]


def _outlet_run(
    toy_raw: Path, mode, question: str, depth: int, *, dates: bool = False
) -> tuple[list, tuple]:
    query = load_dataset(toy_raw).queries[0].model_copy(update={"query": question})
    store = _StubStore()
    dense = DenseInputs(store, "c", {query.qid: np.zeros(3)})  # type: ignore[arg-type]
    matcher = OutletMatcher(["Wired", "Fortune", "The Age"]) if mode else None
    output = asyncio.run(DensePipeline(dense, depth, mode, matcher, dates=dates).run(query))
    return store.filters, output.chunk_ids


def test_date_quota_puts_named_days_first(toy_raw: Path) -> None:
    question = "Did Wired on October 7, 2023 and Fortune on 2023-10-02 agree?"
    filters, ranked = _outlet_run(toy_raw, "quota", question, 8, dates=True)
    assert filters == [
        ("Wired", "Fortune", "2023-10-07"),
        ("Wired", "Fortune", "2023-10-02"),
        ("Wired",),
        ("Fortune",),
        None,
    ]
    assert ranked == ("w3", "f2", "w1", "f1", "u1", "w2", "u2", "u3")
    # Days without named outlets: day rankings unrestricted by outlet, then unfiltered.
    filters, ranked = _outlet_run(toy_raw, None, "What happened on October 7, 2023?", 3, dates=True)
    assert filters == [("2023-10-07",), None]
    assert ranked == ("x1", "u1", "w3")


@pytest.mark.parametrize(
    ("mode", "question", "depth", "filters", "ranked"),
    [
        (None, "Did Wired and Fortune agree?", 4, [None], ("u1", "w1", "u2", "f1")),
        ("filter", "Did anyone report it?", 4, [None], ("u1", "w1", "u2", "f1")),
        # Named outlets' chunks first, then the unfiltered ranking (deduplicated) fills depth.
        (
            "filter",
            "Did Wired and Fortune agree?",
            5,
            [("Wired", "Fortune"), None],
            ("f1", "w1", "w2", "u1", "u2"),
        ),
        # One ranking per outlet plus the unfiltered one, interleaved round-robin.
        (
            "quota",
            "Did Wired and Fortune agree?",
            7,
            [("Wired",), ("Fortune",), None],
            ("w1", "f1", "u1", "w2", "f2", "w3", "u2"),
        ),
    ],
)
def test_outlet_modes(toy_raw: Path, mode, question, depth, filters, ranked) -> None:
    assert _outlet_run(toy_raw, mode, question, depth) == (filters, ranked)


def _hybrid_run(toy_raw: Path, question: str, depth: int, mode=None) -> tuple:
    # Only u3 (Fortune) and w2 (Wired) mention rates; u3 twice, so it ranks first.
    texts = {"u1": "a", "w1": "b", "u2": "c", "f1": "d", "u3": "rates rates", "w2": "rates"}
    sources = {"w1": "Wired", "w2": "Wired"}
    lexical = BM25Index(
        list(texts),
        list(texts.values()),
        [{"source": sources.get(cid, "Fortune"), "day": "2023-10-01"} for cid in texts],
    )
    query = load_dataset(toy_raw).queries[0].model_copy(update={"query": question})
    store = _StubStore()
    dense = DenseInputs(store, "c", {query.qid: np.zeros(3)})  # type: ignore[arg-type]
    matcher = OutletMatcher(["Wired", "Fortune"]) if mode else None
    pipeline = DensePipeline(dense, depth, mode, matcher, lexical=lexical)
    return store.filters, asyncio.run(pipeline.run(query)).chunk_ids


def test_hybrid_fuses_each_vector_search_with_a_keyword_search(toy_raw: Path) -> None:
    # Dense u1, w1, u2, f1; BM25 u3, w2. RRF ties keep the dense ranking first.
    filters, ranked = _hybrid_run(toy_raw, "Who expects rates to rise?", 4)
    assert (filters, ranked) == ([None], ("u1", "u3", "w1", "w2"))
    # Per outlet, BM25 is restricted like the vector search (u3 is Fortune's, so it drops):
    # Wired fuses to w2, w1, w3; unfiltered to u1, u3, w1, w2; then round-robin.
    filters, ranked = _hybrid_run(toy_raw, "Did Wired expect rates to rise?", 4, "quota")
    assert (filters, ranked) == ([("Wired",), None], ("w2", "u1", "w1", "u3"))


def _chunks_of(toy_raw: Path) -> tuple[list[Chunk], dict]:
    articles = {a.doc_id: a for a in load_dataset(toy_raw).articles}
    first, second = list(articles)[:2]
    chunks = [
        Chunk(f"{first}:000", first, 0, 0, 1, 2, "interest rates rose"),
        Chunk(f"{second}:000", second, 0, 0, 1, 2, "a merger was announced"),
    ]
    return chunks, articles


def test_bm25_config_ranks_chunks_by_keyword(toy_raw: Path) -> None:
    chunks, articles = _chunks_of(toy_raw)
    config = RunConfig(
        name="bm25", chunkset="chunks-0123456789ab", retrieval=LexicalRetrieval(kind="bm25")
    )
    with pytest.raises(ValueError, match="pass the articles"):
        build_pipeline(config, chunks, {})
    pipeline = build_pipeline(config, chunks, {}, articles=articles)
    assert isinstance(pipeline, LexicalPipeline)
    query = load_dataset(toy_raw).queries[0].model_copy(update={"query": "Who announced a merger?"})
    assert asyncio.run(pipeline.run(query)).chunk_ids == (chunks[1].chunk_id,)


def test_hybrid_config_needs_the_articles_for_its_bm25_index(toy_raw: Path) -> None:
    chunks, articles = _chunks_of(toy_raw)
    config = RunConfig(
        name="hybrid",
        chunkset="chunks-0123456789ab",
        retrieval=DenseRetrieval(kind="dense", hybrid=Hybrid(bm25_weight=0.25)),
    )
    dense = DenseInputs(_StubStore(), "c", {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pass the articles"):
        build_pipeline(config, chunks, {}, dense=dense)
    pipeline = build_pipeline(config, chunks, {}, dense=dense, articles=articles)
    assert isinstance(pipeline, DensePipeline)


class _OneRankingStore:
    async def search(self, name, vector, limit, *, sources=None, days=None) -> list:
        return [(cid, 0.0) for cid in ["d-a:000", "d-a:001", "d-b:000", "d-a:002"][:limit]]


def test_dense_config_caps_chunks_per_article(toy_raw: Path) -> None:
    query = load_dataset(toy_raw).queries[0]
    dense = DenseInputs(_OneRankingStore(), "c", {query.qid: np.zeros(3)})  # type: ignore[arg-type]
    config = RunConfig(
        name="capped",
        chunkset="chunks-0123456789ab",
        retrieval=DenseRetrieval(kind="dense", max_per_article=1),
    )
    pipeline = build_pipeline(config, [], {}, dense=dense)
    assert asyncio.run(pipeline.run(query)).chunk_ids == (
        "d-a:000",
        "d-b:000",
        "d-a:001",
        "d-a:002",
    )


def test_bm25_can_index_headed_passages(toy_raw: Path) -> None:
    chunks, articles = _chunks_of(toy_raw)
    title = articles[chunks[1].doc_id].title  # appears only in the header, not the chunk text
    plain = bm25_index(chunks, articles, BM25())
    headed = bm25_index(chunks, articles, BM25(), "outlet-day-title")
    assert plain.search(title, 5) == []
    assert headed.search(title, 5)[0] == chunks[1].chunk_id


class _AgentAPI:
    """OpenRouter stand-in behind a real ``Gateway`` (cache, ledger, planning mode).

    Decomposition replies with two queries (or refuses, for "forbidden" questions); the
    evidence check replies with ``checks`` in order (then "all found"); answers are "Yes".
    Embeddings are one-dimensional. Each chat call costs 2e-6, each embedding call 1e-7.
    """

    def __init__(self, tmp_path: Path, checks: Sequence[str] = ()) -> None:
        self.sent: list[dict[str, Any]] = []
        self.checks = list(checks)
        self._tmp = tmp_path

    def _chat(self, body: dict[str, Any]) -> httpx2.Response:
        system, user = (m["content"] for m in body["messages"])
        refused = (system == DECOMPOSE_V2.system and "forbidden" in user) or (
            system == RAG_V1.system and "unsayable" in user
        )
        if refused:
            error = {"error": {"message": "Output data may contain inappropriate content"}}
            return httpx2.Response(403, json=error)
        if system == DECOMPOSE_V2.system:
            reply = "Wired on rates\nFortune on rates"
        elif system == CHECK_V1.system:
            reply = self.checks.pop(0) if self.checks else "1: FOUND 1\n2: FOUND 2"
        elif system == RAG_V3.system:
            reply = "1: Wired rates rose\nAnswer: No"
        else:
            reply = "Yes"
        choice = {"index": 0, "message": {"role": "assistant", "content": reply}}
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "cost": 2e-6}
        payload = {"id": "g", "object": "chat.completion", "created": 1, "model": body["model"]}
        return httpx2.Response(
            200, json=payload | {"provider": "Alibaba", "choices": [choice], "usage": usage}
        )

    def _reply(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.sent.append(body)
        if request.url.path.endswith("/chat/completions"):
            return self._chat(body)
        data = [
            {"object": "embedding", "index": i, "embedding": [1.0]}
            for i in range(len(body["input"]))
        ]
        usage = {"prompt_tokens": 1, "total_tokens": 1, "cost": 1e-7}
        payload = {"object": "list", "data": data, "model": body["model"], "provider": "Nebius"}
        return httpx2.Response(200, json=payload | {"usage": usage})

    def gateway(self) -> Gateway:
        client = AsyncOpenAI(
            api_key="test",
            base_url="https://openrouter.test/api/v1",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self._reply)),
        )
        prices = PriceSnapshot(
            "t",
            {
                GENERATOR.model: Price(3e-8, 1.3e-7, 0.0, "alibaba"),
                EMBEDDER.model: Price(1e-8, 0.0, 0.0, "nebius"),
            },
        )
        return Gateway(
            client=client,
            cache=ResponseCache(self._tmp / "agent-cache.sqlite"),
            ledger=Ledger(self._tmp / "agent-ledger.sqlite"),
            guard=BudgetGuard(),
            prices=prices,
        )

    def chats(self, system: str) -> int:
        """How many chat requests with ``system`` were sent."""
        return sum(b.get("messages", [{}])[0].get("content") == system for b in self.sent)


class _TextRankings:
    """Stands in for the dense pipeline: a fixed ranking per search text."""

    RANKINGS: ClassVar[dict[str, tuple[str, ...]]] = {
        "question": ("d-q:000", "d-a:000", "d-q:001"),
        "Wired on rates": ("d-a:000", "d-w:000"),
        "Fortune on rates": ("d-f:000",),
        "Fortune rates report October": ("d-f:001", "d-f:000"),
    }

    async def ranking(self, text: str, vector: np.ndarray) -> tuple[str, ...]:
        key = "question" if text.startswith("Did") else text
        return self.RANKINGS[key]


_EXCERPTS = {
    cid: Excerpt("Wired", datetime(2023, 10, 1, tzinfo=UTC), "Rates", f"Chunk {cid}.")
    for ranking in _TextRankings.RANKINGS.values()
    for cid in ranking
}


def _query(toy_raw: Path, text: str = "Did Wired and Fortune agree?") -> Query:
    return load_dataset(toy_raw).queries[0].model_copy(update={"query": text})


def _agent(gateway: Gateway, depth: int = 10, **options: Any) -> AgentPipeline:
    return AgentPipeline(
        _TextRankings(),  # type: ignore[arg-type]
        depth,
        Decomposer(gateway, DECOMPOSE_V2, max_tokens=160, max_claims=4),
        GatewayEmbedder(gateway),
        **options,
    )


async def _plan(agent: AgentPipeline, queries: list[Query]) -> tuple[list[str], list]:
    """Send every stage the way the CLI does; return the stage names and the final plan."""
    stages = []
    while True:
        try:
            return stages, await agent.planned_calls(queries)
        except StagePendingError as pending:
            stages.append(pending.stage)
            await pending.send()


def test_agent_plans_in_stages_then_merges_rankings_round_robin(
    toy_raw: Path, tmp_path: Path
) -> None:
    query, api = _query(toy_raw), _AgentAPI(tmp_path)

    async def scenario() -> tuple[list[str], list, QueryOutput]:
        async with api.gateway() as gateway:
            agent = _agent(gateway)
            stages, planned = await _plan(agent, [query])
            return stages, planned, await agent.run(query)

    stages, planned, output = asyncio.run(scenario())
    assert stages == [
        "agent stage 1 (question decomposition)",
        "agent stage 2 (search-query embeddings)",
    ]
    assert [c for c, _ in planned] == [Category.GENERATION, Category.EMBEDDINGS]
    embedded = planned[1][1]["input"]
    assert len(embedded) == 3 and embedded[0].endswith("Did Wired and Fortune agree?")
    # Round-robin over question, Wired and Fortune rankings, deduplicated.
    assert output.chunk_ids == ("d-q:000", "d-a:000", "d-f:000", "d-w:000", "d-q:001")
    assert output.details == {"claims": ["Wired on rates", "Fortune on rates"]}
    assert output.cost_usd == pytest.approx(2e-6 + 1e-7)  # paid while planning, counted once
    assert api.chats(DECOMPOSE_V2.system) == 1


def test_agent_runs_live_without_planning(toy_raw: Path, tmp_path: Path) -> None:
    query = _query(toy_raw)

    async def scenario() -> tuple[QueryOutput, QueryOutput]:
        async with _AgentAPI(tmp_path).gateway() as gateway:
            question_free = _agent(gateway, depth=2, include_question=False)
            led = _agent(gateway, question_lead=3)
            return await question_free.run(query), await led.run(query)

    question_free, led = asyncio.run(scenario())
    assert question_free.chunk_ids == ("d-a:000", "d-f:000")
    assert question_free.cost_usd == pytest.approx(2e-6 + 1e-7)
    # The question's top 3 first, then the round-robin.
    assert led.chunk_ids == ("d-q:000", "d-a:000", "d-q:001", "d-f:000", "d-w:000")


def test_refused_decomposition_falls_back_to_the_question(toy_raw: Path, tmp_path: Path) -> None:
    query, api = _query(toy_raw, "Did forbidden things happen?"), _AgentAPI(tmp_path)

    async def scenario() -> tuple[list[str], list, QueryOutput]:
        async with api.gateway() as gateway:
            agent = _agent(gateway)
            stages, planned = await _plan(agent, [query])
            return stages, planned, await agent.run(query)

    stages, planned, output = asyncio.run(scenario())
    assert len(stages) == 2
    assert [c for c, _ in planned] == [Category.EMBEDDINGS]  # the refused call is not planned
    assert output.chunk_ids == _TextRankings.RANKINGS["question"]
    assert output.details is not None and output.details["claims"] == []
    assert "inappropriate content" in output.details["decompose_refused"]
    assert api.chats(DECOMPOSE_V2.system) == 1  # refused once, never sent again


def test_agent_with_an_answerer_plans_three_stages_then_answers(
    toy_raw: Path, tmp_path: Path
) -> None:
    query, api = _query(toy_raw, "Did Wired agree?"), _AgentAPI(tmp_path)

    async def scenario() -> tuple[list[str], list, QueryOutput, Answerer]:
        async with api.gateway() as gateway:
            answerer = Answerer(gateway, RAG_V1, 64, 2, _EXCERPTS)
            agent = _agent(gateway, answerer=answerer, tracer=OFF, name="agent-rag")
            stages, planned = await _plan(agent, [query])
            return stages, planned, await agent.run(query), answerer

    stages, planned, output, answerer = asyncio.run(scenario())
    assert [s.split(" (")[1] for s in stages] == [
        "question decomposition)",
        "search-query embeddings)",
        "answers)",
    ]
    assert [c for c, _ in planned] == [
        Category.GENERATION,
        Category.EMBEDDINGS,
        Category.GENERATION,
    ]
    assert planned[2][1] == answerer.body(query.query, output.chunk_ids or ())
    assert output.answer == "Yes"
    assert output.cost_usd == pytest.approx(2e-6 + 1e-7 + 2e-6)  # each stage counted once
    assert api.chats(RAG_V1.system) == 1


def test_evidence_loop_searches_again_for_a_missing_report(toy_raw: Path, tmp_path: Path) -> None:
    query = _query(toy_raw)
    api = _AgentAPI(
        tmp_path,
        checks=["1: FOUND 2\n2: MISSING Fortune rates report October", "1: FOUND 2\n2: FOUND 3"],
    )

    async def scenario() -> tuple[list[str], QueryOutput, Answerer]:
        async with api.gateway() as gateway:
            answerer = Answerer(gateway, RAG_V1, 64, 3, _EXCERPTS)
            checker = Checker(gateway, CHECK_V1, 96, 3, _EXCERPTS)
            agent = _agent(gateway, answerer=answerer, checker=checker, tracer=OFF)
            stages, _ = await _plan(agent, [query])
            return stages, await agent.run(query), answerer

    stages, output, answerer = asyncio.run(scenario())
    assert [s.split(" (")[1].rstrip(")") for s in stages] == [
        "question decomposition",
        "search-query embeddings",
        "evidence check",
        "search-query embeddings",
        "evidence check",
        "answers",
    ]
    # Top 3 was q0, a0, f0; the check cited a0 (2) only, so the new Fortune chunk f1 takes
    # the place of the lowest-ranked uncited chunk (f0), which moves down.
    assert output.chunk_ids == ("d-q:000", "d-a:000", "d-f:001", "d-f:000", "d-w:000", "d-q:001")
    assert output.details is not None
    assert output.details["trail"] == [
        {"missing": ["Fortune rates report October"]},
        {"ranking_changed": True},
        {"missing": []},
    ]
    assert output.cost_usd == pytest.approx(4 * 2e-6 + 2 * 1e-7)
    assert api.chats(CHECK_V1.system) == 2
    assert api.sent[-1] == answerer.body(query.query, output.chunk_ids or ())


def test_agent_config_needs_a_gateway_and_dense_retrieval(toy_raw: Path) -> None:
    config = RunConfig(
        name="agent",
        chunkset="chunks-0123456789ab",
        retrieval=DenseRetrieval(kind="dense", embedder="qwen3-embedding-8b"),
        agent=Agent(),
    )
    dense = DenseInputs(_StubStore(), "c", {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pass a gateway and dense inputs"):
        build_pipeline(config, [], {}, dense=dense)
    pipeline = build_pipeline(config, [], {}, dense=dense, gateway=_FakeGateway())  # type: ignore[arg-type]
    assert isinstance(pipeline, AgentPipeline)

    answering = config.model_copy(
        update={"generation": Generation(prompt="rag-v1", context_k=10), "name": "agent-rag"}
    )
    with pytest.raises(ValueError, match="pass a tracer and articles"):
        build_pipeline(answering, [], {}, dense=dense, gateway=_FakeGateway())  # type: ignore[arg-type]
    articles = {a.doc_id: a for a in load_dataset(toy_raw).articles}
    pipeline = build_pipeline(
        answering,
        [],
        {},
        dense=dense,
        gateway=_FakeGateway(),
        tracer=OFF,
        articles=articles,  # type: ignore[arg-type]
    )
    assert isinstance(pipeline, AgentPipeline)


def test_chunk_metadata_is_outlet_and_utc_day(toy_raw: Path) -> None:
    chunks, articles = _chunks_of(toy_raw)
    metadata = chunk_metadata(chunks, articles)
    article = articles[chunks[0].doc_id]
    assert metadata[chunks[0].chunk_id] == {
        "source": article.source,
        "day": article.published_at.astimezone(UTC).date().isoformat(),
    }


def test_outlet_mode_needs_matcher_and_articles(toy_raw: Path) -> None:
    dense = DenseInputs(_StubStore(), "c", {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="outlet matcher"):
        DensePipeline(dense, 3, "quota")
    with pytest.raises(ValueError, match="outlet quota"):
        DensePipeline(dense, 3, "filter", OutletMatcher(["Wired"]), dates=True)
    config = RunConfig(
        name="dense-quota",
        chunkset="chunks-0123456789ab",
        retrieval=DenseRetrieval(kind="dense", outlets="quota"),
    )
    with pytest.raises(ValueError, match="pass the articles"):
        build_pipeline(config, [], {}, dense=dense)
    articles = {a.doc_id: a for a in load_dataset(toy_raw).articles}
    assert isinstance(build_pipeline(config, [], {}, dense=dense, articles=articles), DensePipeline)


class _CountingOracle:
    """Serves fixed rankings and counts how often retrieval runs."""

    def __init__(self, ranking: tuple[str, ...]) -> None:
        self.ranking, self.calls = ranking, 0

    async def planned_calls(self, queries) -> list:
        return []

    async def run(self, query) -> QueryOutput:
        self.calls += 1
        return QueryOutput(self.ranking, None)


def test_rag_puts_top_k_excerpts_in_rank_order_and_retrieves_once(toy_raw: Path) -> None:
    dataset = load_dataset(toy_raw)
    query = dataset.queries[0]
    article = dataset.articles[0]
    chunks = [
        Chunk(f"{article.doc_id}:{i:03d}", article.doc_id, i, 0, 1, 1, f"text {i}")
        for i in range(4)
    ]
    excerpts = excerpts_for(chunks, {article.doc_id: article})
    ranking = tuple(c.chunk_id for c in reversed(chunks))
    retriever = _CountingOracle(ranking)
    gateway = _FakeGateway()
    pipeline = GeneratingPipeline(
        gateway, OFF, RAG_V1, 64, "rag", retriever=retriever, context_k=2, excerpts=excerpts
    )

    [(category, planned)] = asyncio.run(pipeline.planned_calls([query]))
    assert category is Category.GENERATION
    output = asyncio.run(pipeline.run(query))
    assert retriever.calls == 1  # the run reused the pre-flight retrieval
    assert output.chunk_ids == ranking  # full ranking for retrieval metrics
    [(_, body)] = gateway.calls
    assert body == planned
    user = body["messages"][1]["content"]
    assert user.index("[1]") < user.index("text 3") < user.index("[2]") < user.index("text 2")
    assert "text 1" not in user  # only the top context_k chunks
    assert output.answer == "Sam Bankman-Fried" and output.details is None
    assert f"{article.source} | {article.published_at:%Y-%m-%d %H:%M} UTC | {article.title}" in user


def test_rag_config_builds_from_articles(toy_raw: Path) -> None:
    dataset = load_dataset(toy_raw)
    config = RunConfig(
        name="rag",
        chunkset="chunks-0123456789ab",
        retrieval=OracleRetrieval(kind="oracle"),
        generation=Generation(prompt="rag-v1", context_k=5),
    )
    with pytest.raises(ValueError, match="pass the articles"):
        build_pipeline(config, [], {}, gateway=_FakeGateway(), tracer=OFF)
    articles = {a.doc_id: a for a in dataset.articles}
    pipeline = build_pipeline(config, [], {}, gateway=_FakeGateway(), tracer=OFF, articles=articles)
    assert isinstance(pipeline, GeneratingPipeline)


def test_unvalidated_config_that_does_nothing_is_refused() -> None:
    config = RunConfig.model_construct(
        name="x", retrieval=NoRetrieval(kind="none"), generation=None, retrieval_depth=50
    )
    with pytest.raises(ValueError, match="neither retrieves nor generates"):
        build_pipeline(config, [], {})


RANKING = ("c-a", "c-b", "c-c", "c-d", "c-e")
DOCUMENTS = {"c-a": "aaa", "c-b": "b", "c-c": "cc", "c-d": "d", "c-e": "e"}
COHERE = Rerank(model="cohere/rerank-5-fast", depth=3)


def test_rerank_reorders_the_top_depth_and_keeps_the_rest(toy_raw: Path, openrouter_api) -> None:
    query = load_dataset(toy_raw).queries[0]
    retriever = _CountingOracle(RANKING)

    async def scenario() -> tuple:
        async with openrouter_api.gateway() as gateway:
            pipeline = RerankPipeline(retriever, gateway, COHERE, DOCUMENTS)
            planned = await pipeline.planned_calls([query])
            return planned, await pipeline.run(query)

    [(category, body)], output = asyncio.run(scenario())
    assert category is Category.RERANK and body["documents"] == ["aaa", "b", "cc"]
    assert output.chunk_ids == ("c-b", "c-c", "c-a", "c-d", "c-e")  # fake: shorter first
    assert output.cost_usd == 1e-7
    assert retriever.calls == 1  # planning and the run shared one retrieval


def test_rerank_rejects_a_ranking_that_is_not_a_permutation(toy_raw: Path) -> None:
    query = load_dataset(toy_raw).queries[0]

    class _Broken:
        async def rerank(self, category, body) -> CallResult:
            results = [{"index": 0, "relevance_score": 1.0}]
            return CallResult({"results": results}, 0.0, cache_hit=False, latency_ms=1.0)

    pipeline = RerankPipeline(_CountingOracle(RANKING), _Broken(), COHERE, DOCUMENTS)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="for 3 documents"):
        asyncio.run(pipeline.run(query))
    empty = RerankPipeline(_CountingOracle(()), _Broken(), COHERE, DOCUMENTS)  # type: ignore[arg-type]
    assert asyncio.run(empty.run(query)).chunk_ids == ()
    assert asyncio.run(empty.planned_calls([query])) == []


def test_generation_is_planned_only_once_the_rerank_calls_are_cached(
    toy_raw: Path, openrouter_api
) -> None:
    dataset = load_dataset(toy_raw)
    query = dataset.queries[0]
    excerpt = excerpts_for(
        [Chunk("c-a", dataset.articles[0].doc_id, 0, 0, 1, 1, "aaa")],
        {a.doc_id: a for a in dataset.articles},
    )["c-a"]
    excerpts = dict.fromkeys(RANKING, excerpt)

    async def scenario() -> list:
        async with openrouter_api.gateway() as gateway:
            reranker = RerankPipeline(_CountingOracle(RANKING), gateway, COHERE, DOCUMENTS)
            pipeline = GeneratingPipeline(
                gateway,
                OFF,
                RAG_V1,
                64,
                "rag",
                retriever=reranker,
                context_k=2,
                excerpts=excerpts,
            )
            with pytest.raises(UpstreamNotCachedError, match="run the retrieval-only config"):
                await pipeline.planned_calls([query])
            await reranker.run(query)  # what the retrieval-only run does: fills the cache
            return await pipeline.planned_calls([query])

    planned = asyncio.run(scenario())
    assert [c for c, _ in planned] == [Category.RERANK, Category.GENERATION]
    assert len(openrouter_api.sent) == 1  # planning sent nothing


def test_rerank_document_carries_outlet_day_and_title(toy_raw: Path) -> None:
    dataset = load_dataset(toy_raw)
    article = dataset.articles[0]
    chunk = Chunk("c-a", article.doc_id, 0, 0, 1, 1, "body text")
    excerpt = excerpts_for([chunk], {article.doc_id: article})["c-a"]
    day = article.published_at.date().isoformat()
    assert rerank_document(excerpt) == f"{article.source} | {day} | {article.title}\nbody text"


def test_reranking_configs_need_a_gateway_and_articles(toy_raw: Path) -> None:
    config = RunConfig(
        name="o",
        chunkset="chunks-0123456789ab",
        retrieval=OracleRetrieval(kind="oracle"),
        rerank=COHERE,
    )
    with pytest.raises(ValueError, match="reranks: pass a gateway and the articles"):
        build_pipeline(config, [], {})
    articles = {a.doc_id: a for a in load_dataset(toy_raw).articles}
    pipeline = build_pipeline(config, [], {}, gateway=_FakeGateway(), articles=articles)  # type: ignore[arg-type]
    assert isinstance(pipeline, RerankPipeline)


class _NotesGateway(_FakeGateway):
    async def chat(self, category: Category, body: dict[str, Any]) -> CallResult:
        self.calls.append((category, body))
        reply = "[1] Wired: rates rose on Oct 1\n[2] not found\n**Answer:** Yes\n"
        return CallResult({"choices": [{"message": {"content": reply}}]}, 3e-6, False, 1.0)


def test_a_notes_prompt_scores_the_answer_line_and_keeps_the_notes(toy_raw: Path) -> None:
    dataset = load_dataset(toy_raw)
    query, article = dataset.queries[0], dataset.articles[0]
    chunk = Chunk(f"{article.doc_id}:000", article.doc_id, 0, 0, 1, 1, "text 0")
    excerpts = excerpts_for([chunk], {article.doc_id: article})
    gateway = _NotesGateway()
    pipeline = GeneratingPipeline(
        gateway,
        OFF,
        RAG_V3,
        256,
        "rag",
        retriever=_CountingOracle((chunk.chunk_id,)),
        context_k=1,
        excerpts=excerpts,
    )
    output = asyncio.run(pipeline.run(query))
    assert output.answer == "Yes"
    assert output.details == {
        "answer_notes": "[1] Wired: rates rose on Oct 1\n[2] not found\n**Answer:** Yes"
    }
    assert gateway.calls[0][1]["messages"][1]["content"].endswith("Notes:")


def test_agent_keeps_the_answer_notes(toy_raw: Path, tmp_path: Path) -> None:
    query, api = _query(toy_raw, "Did Wired agree?"), _AgentAPI(tmp_path)

    async def scenario() -> QueryOutput:
        async with api.gateway() as gateway:
            answerer = Answerer(gateway, RAG_V3, 256, 2, _EXCERPTS)
            return await _agent(gateway, answerer=answerer).run(query)

    output = asyncio.run(scenario())
    assert output.answer == "No"
    assert output.details is not None
    assert output.details["answer_notes"] == "1: Wired rates rose\nAnswer: No"


def test_a_refused_answer_is_an_abstention(toy_raw: Path, tmp_path: Path) -> None:
    query, api = _query(toy_raw, "Did the unsayable happen?"), _AgentAPI(tmp_path)

    async def scenario() -> tuple[list[str], QueryOutput]:
        async with api.gateway() as gateway:
            answerer = Answerer(gateway, RAG_V1, 64, 2, _EXCERPTS)
            agent = _agent(gateway, answerer=answerer)
            stages, _ = await _plan(agent, [query])
            return stages, await agent.run(query)

    stages, output = asyncio.run(scenario())
    assert len(stages) == 3  # planning goes on past the refused answer
    assert output.answer == NULL_ANSWER and output.details is not None
    assert "inappropriate content" in output.details["answer_refused"]
    assert api.chats(RAG_V1.system) == 1
