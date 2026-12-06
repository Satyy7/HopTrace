import asyncio
import json
from pathlib import Path

import pytest

from app.data.chunking import Chunk
from app.data.gold import GoldFact
from app.data.multihop import Query, load_dataset
from app.eval.config import OracleRetrieval, RandomRetrieval, RunConfig
from app.eval.pipelines import OraclePipeline, QueryOutput, RandomPipeline, build_pipeline
from app.eval.runner import RunInputs, aggregate, run_eval, score_row, start_run


@pytest.fixture
def toy(toy_raw: Path) -> tuple[list[Query], dict[str, list[GoldFact]]]:
    queries = list(load_dataset(toy_raw).queries)
    gold = {}
    for q in queries:
        gold[q.qid] = [
            GoldFact(i, "d-x", (f"d-x:{i:03d}", f"d-x:{i + 10:03d}"))
            for i, _ in enumerate(q.evidence_list)
        ]
    return queries, gold


def _config(retrieval: OracleRetrieval | RandomRetrieval) -> RunConfig:
    return RunConfig(name="t", chunkset="chunks-0123456789ab", retrieval=retrieval)


def _inputs(queries: list[Query], gold: dict[str, list[GoldFact]]) -> RunInputs:
    return RunInputs(queries, gold, "dev", "h" * 64, {"corpus.json": "c"})


def test_oracle_returns_deduplicated_gold_and_respects_depth(toy: tuple) -> None:
    queries, gold = toy
    temporal = queries[2]  # three facts
    out = asyncio.run(OraclePipeline(gold, depth=4).run(temporal))
    assert out.chunk_ids == ("d-x:000", "d-x:010", "d-x:001", "d-x:011")
    assert asyncio.run(OraclePipeline(gold, 50).run(queries[3])).chunk_ids == ()


def test_random_is_seeded_per_query_and_capped_by_corpus(toy: tuple) -> None:
    queries, _ = toy
    ids = [f"d-{i}:000" for i in range(30)]
    first = asyncio.run(RandomPipeline(ids, 5, seed=1).run(queries[0]))
    assert first == asyncio.run(RandomPipeline(ids, 5, seed=1).run(queries[0]))  # repeatable
    assert first != asyncio.run(RandomPipeline(ids, 5, seed=1).run(queries[1]))  # per query
    assert first != asyncio.run(RandomPipeline(ids, 5, seed=2).run(queries[0]))
    assert len(asyncio.run(RandomPipeline(ids[:3], 5, 0).run(queries[0])).chunk_ids) == 3


def test_build_pipeline_dispatches_on_kind(toy: tuple) -> None:
    _, gold = toy
    chunks = [Chunk("d-a:000", "d-a", 0, 0, 1, 1, "x")]
    assert isinstance(
        build_pipeline(_config(OracleRetrieval(kind="oracle")), chunks, gold), OraclePipeline
    )
    assert isinstance(
        build_pipeline(_config(RandomRetrieval(kind="random")), chunks, gold), RandomPipeline
    )


def test_score_row_covers_retrieval_answers_nulls_and_errors(toy: tuple) -> None:
    queries, gold = toy
    inference, *_, null = queries
    row = score_row(
        inference, gold[inference.qid], QueryOutput(("d-x:000",), "Alpha", 0.01), None, 5
    )
    assert row["retrieval"]["chunk_recall@10"] == 0.5
    assert row["answer_score"]["verdict"] == "correct"
    assert row["cost_usd"] == 0.01
    null_row = score_row(null, [], QueryOutput(("d-x:000",), "Insufficient information."), None, 1)
    assert null_row["retrieval"] is None and null_row["answer_score"]["verdict"] == "correct"
    failed = score_row(inference, gold[inference.qid], None, "TimeoutError: slow", 9)
    assert failed["error"] == "TimeoutError: slow" and failed["retrieval"] is None


def test_aggregate_means_by_type_and_answers(toy: tuple) -> None:
    queries, gold = toy
    rows = [
        score_row(q, gold[q.qid], QueryOutput(("d-x:000", "d-x:001", "d-x:002"), q.answer), None, i)
        for i, q in enumerate(queries)
    ]
    rows.append(score_row(queries[0], gold[queries[0].qid], None, "boom", 1))
    metrics = aggregate(rows)
    assert (metrics["queries"], metrics["errors"]) == (5, 1)
    assert metrics["retrieval"]["n"] == 3
    temporal = metrics["retrieval"]["by_type"]["temporal_query"]
    assert temporal["chunk_complete@10"] == {"mean": 1.0, "ci95": [1.0, 1.0], "n": 1}
    assert metrics["retrieval"]["overall"]["doc_complete@10"]["mean"] == 1.0
    assert metrics["answers"]["accuracy_lower"] == 1.0
    assert metrics["answers"]["accuracy_lower_ci95"] == [1.0, 1.0]
    assert metrics["answers"]["abstention_recall"] == 1.0
    by_type = metrics["answers"]["by_type"]
    assert sorted(by_type) == [
        "comparison_query",
        "inference_query",
        "null_query",
        "temporal_query",
    ]
    assert by_type["temporal_query"]["accuracy_lower"] == 1.0
    assert by_type["null_query"]["answerable"] == 0
    assert by_type["null_query"]["abstention_recall"] == 1.0
    assert "accuracy_lower_ci95" not in by_type["null_query"]
    assert metrics["latency_ms"]["p50"] == 1.5


def test_aggregate_without_retrieval_or_answers() -> None:
    metrics = aggregate(
        [
            {
                "error": "x",
                "retrieval": None,
                "answer_score": None,
                "cost_usd": 0.0,
                "latency_ms": 1.0,
                "question_type": "null_query",
            }
        ]
    )
    assert metrics["retrieval"]["overall"] is None
    assert metrics["answers"] is None
    assert metrics["latency_ms"] == {"p50": None, "p95": None}


class _Flaky:
    async def run(self, query: Query) -> QueryOutput:
        if query.question_type == "comparison_query":
            raise RuntimeError("provider down")
        return QueryOutput((), None)


def test_run_eval_writes_folder_and_marks_partial_runs(toy: tuple, tmp_path: Path) -> None:
    queries, gold = toy
    config = _config(OracleRetrieval(kind="oracle"))
    run_id, run_dir = start_run(tmp_path, config)
    metrics = asyncio.run(
        run_eval(
            config,
            Path("configs/t.toml"),
            _inputs(queries, gold),
            _Flaky(),
            run_dir,
            2,
            {"generation": {"prompt": "p"}},
        )
    )
    assert run_dir == tmp_path / "eval" / run_id and run_id.startswith("t-")
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    assert manifest["status"] == "partial"
    assert manifest["config_sha256"] == config.sha256()
    assert manifest["split"] == "dev" and manifest["config_path"] == "configs/t.toml"
    assert manifest["generation"] == {"prompt": "p"}
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text("utf-8").splitlines()]
    assert [r["qid"] for r in rows] == sorted(q.qid for q in queries)
    assert sum(r["error"] is not None for r in rows) == 1 == metrics["errors"]
    assert json.loads((run_dir / "metrics.json").read_text("utf-8")) == metrics
