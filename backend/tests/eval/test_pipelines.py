import asyncio
from pathlib import Path
from typing import Any

import httpx2
import pytest

from app.data.chunking import Chunk
from app.data.multihop import load_dataset
from app.eval.config import DenseRetrieval, Generation, NoRetrieval, OracleRetrieval, RunConfig
from app.eval.pipelines import (
    DenseInputs,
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
from app.retrieval.qdrant import QdrantStore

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
            await s.load(index)
            dense = DenseInputs(s, index.index_id, {query.qid: vectors[4]})
            pipeline = build_pipeline(config, [], {}, dense=dense)
            assert await pipeline.planned_bodies([query]) == []
            return (await pipeline.run(query)).chunk_ids

    ranked = asyncio.run(scenario())
    assert ranked is not None and len(ranked) == 3 and ranked[0] == "d-a:004"
    with pytest.raises(ValueError, match="pass the dense inputs"):
        build_pipeline(config, [], {})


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
