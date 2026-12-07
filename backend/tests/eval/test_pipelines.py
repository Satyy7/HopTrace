import asyncio
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest

from app.data.chunking import Chunk
from app.data.multihop import load_dataset
from app.eval.config import DenseRetrieval, Generation, NoRetrieval, OracleRetrieval, RunConfig
from app.eval.pipelines import (
    DenseInputs,
    DensePipeline,
    GeneratingPipeline,
    QueryOutput,
    build_pipeline,
    excerpts_for,
)
from app.gateway.budget import Category
from app.gateway.client import CallResult
from app.gateway.models import GENERATOR
from app.gateway.tracing import Tracer
from app.generation.prompts import CLOSED_BOOK_V1, RAG_V1
from app.retrieval.index import DenseIndex
from app.retrieval.outlets import OutletMatcher
from app.retrieval.qdrant import QdrantStore, collection_name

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


def test_planned_bodies_match_the_calls_made(toy_raw: Path) -> None:
    queries = load_dataset(toy_raw).queries
    gateway = _FakeGateway()
    pipeline = build_pipeline(_config(), [], {}, gateway=gateway, tracer=OFF)
    planned = asyncio.run(pipeline.planned_bodies(queries))
    for query in queries:
        asyncio.run(pipeline.run(query))
    assert planned == [body for _, body in gateway.calls]


def test_free_pipelines_plan_no_paid_calls(toy_raw: Path) -> None:
    oracle = RunConfig(
        name="o", chunkset="chunks-0123456789ab", retrieval=OracleRetrieval(kind="oracle")
    )
    queries = load_dataset(toy_raw).queries
    assert asyncio.run(build_pipeline(oracle, [], {}).planned_bodies(queries)) == []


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
            assert await pipeline.planned_bodies([query]) == []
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

    async def planned_bodies(self, queries) -> list:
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

    [planned] = asyncio.run(pipeline.planned_bodies([query]))
    output = asyncio.run(pipeline.run(query))
    assert retriever.calls == 1  # the run reused the pre-flight retrieval
    assert output.chunk_ids == ranking  # full ranking for retrieval metrics
    [(_, body)] = gateway.calls
    assert body == planned
    user = body["messages"][1]["content"]
    assert user.index("[1]") < user.index("text 3") < user.index("[2]") < user.index("text 2")
    assert "text 1" not in user  # only the top context_k chunks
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
