import asyncio
from pathlib import Path

import pytest

from app.data.gold import GoldFact
from app.data.multihop import Query, load_dataset
from app.eval.config import OracleRetrieval, RunConfig
from app.eval.pipelines import QueryOutput
from app.eval.retrieval import metric_names, query_metrics
from app.eval.runner import RunInputs, run_eval, start_run
from app.eval.store import RunStore


class _Fixed:
    def __init__(self, ranking: tuple[str, ...], answer: bool, fail_type: str = "") -> None:
        self.ranking, self.answer, self.fail_type = ranking, answer, fail_type

    async def run(self, query: Query) -> QueryOutput:
        if query.question_type == self.fail_type:
            raise RuntimeError("boom")
        return QueryOutput(self.ranking, query.answer if self.answer else None)


def _write_run(
    toy_raw: Path, runs_dir: Path, pipeline: _Fixed, name: str, split: str = "dev"
) -> str:
    queries = list(load_dataset(toy_raw).queries)
    gold = {
        q.qid: [GoldFact(i, f"d-{i}", (f"d-{i}:000",)) for i, _ in enumerate(q.evidence_list)]
        for q in queries
    }
    config = RunConfig(
        name=name, chunkset="chunks-0123456789ab", retrieval=OracleRetrieval(kind="oracle")
    )
    inputs = RunInputs(queries, gold, split, "s" * 64, {"corpus.json": "c"})
    run_id, run_dir = start_run(runs_dir, config)
    asyncio.run(run_eval(config, Path("c.toml"), inputs, pipeline, run_dir, 2))
    return run_id


def test_metric_names_match_query_metrics_keys() -> None:
    facts = [GoldFact(0, "d", ("d:000",))]
    assert metric_names() == list(query_metrics(["d:000"], facts))


def test_empty_runs_dir_returns_nothing(tmp_path: Path) -> None:
    with RunStore(tmp_path) as store:
        assert store.runs() == []
        assert store.by_type("x") == []
        assert store.results("x") == []


def test_runs_by_type_and_results(toy_raw: Path, tmp_path: Path) -> None:
    # Odd characters in the path must not break the SQL (paths are quoted, not interpolated raw).
    runs_dir = tmp_path / "it's runs"
    good = _write_run(toy_raw, runs_dir, _Fixed(("d-0:000", "d-1:000", "d-2:000"), True), "good")
    flaky = _write_run(
        toy_raw, runs_dir, _Fixed(("d-9:000",), False, "comparison_query"), "flaky", "smoke"
    )
    with RunStore(runs_dir) as store:
        rows = {r["run_id"]: r for r in store.runs()}
        assert rows[good]["mean"] == 1.0 and rows[good]["queries"] == 4
        assert rows[flaky]["errors"] == 1 and rows[flaky]["mean"] == 0.0
        assert [r["run_id"] for r in store.runs(split="smoke")] == [flaky]
        assert store.runs(metric="doc_recall@10")[0]["mean"] is not None

        types = store.by_type(good, "doc_recall@1")
        assert [t["question_type"] for t in types] == [
            "comparison_query",
            "inference_query",
            "temporal_query",
        ]
        assert all(t["n"] == 1 for t in types)

        results = store.results(good)
        assert [r["qid"] for r in results] == sorted(r["qid"] for r in results)
        assert results[0]["retrieved"][0] == "d-0:000"
        # The flaky run has no answers at all; its columns are still typed, not inferred NULL.
        flaky_rows = store.results(flaky)
        assert all(r["answer_score"] is None for r in flaky_rows)
        assert any(r["error"] == "RuntimeError: boom" for r in flaky_rows)
        assert any(r["answer_score"] and r["answer_score"]["verdict"] for r in results)


def test_unknown_metric_is_rejected(toy_raw: Path, tmp_path: Path) -> None:
    _write_run(toy_raw, tmp_path, _Fixed((), True), "x")
    with RunStore(tmp_path) as store, pytest.raises(ValueError, match="unknown metric"):
        store.runs(metric='doc_mrr"; drop table x; --')
