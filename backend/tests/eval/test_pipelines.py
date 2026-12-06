import asyncio
from pathlib import Path
from typing import Any

import httpx2
import pytest

from app.data.multihop import load_dataset
from app.eval.config import DenseRetrieval, Generation, NoRetrieval, OracleRetrieval, RunConfig
from app.eval.pipelines import ClosedBookPipeline, DenseInputs, build_pipeline
from app.gateway.budget import Category
from app.gateway.client import CallResult
from app.gateway.models import GENERATOR
from app.gateway.tracing import Tracer
from app.generation.prompts import CLOSED_BOOK_V1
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
    assert isinstance(pipeline, ClosedBookPipeline)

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
    planned = pipeline.planned_bodies(queries)
    for query in queries:
        asyncio.run(pipeline.run(query))
    assert planned == [body for _, body in gateway.calls]


def test_free_pipelines_plan_no_paid_calls(toy_raw: Path) -> None:
    oracle = RunConfig(
        name="o", chunkset="chunks-0123456789ab", retrieval=OracleRetrieval(kind="oracle")
    )
    assert build_pipeline(oracle, [], {}).planned_bodies(load_dataset(toy_raw).queries) == []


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
            assert pipeline.planned_bodies([query]) == []
            return (await pipeline.run(query)).chunk_ids

    ranked = asyncio.run(scenario())
    assert ranked is not None and len(ranked) == 3 and ranked[0] == "d-a:004"
    with pytest.raises(ValueError, match="pass the dense inputs"):
        build_pipeline(config, [], {})
