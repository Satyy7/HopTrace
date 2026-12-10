import asyncio
import json
from pathlib import Path

import pytest

from app.data.gold import GoldFact
from app.data.multihop import Query, load_dataset
from app.eval.compare import (
    IncomparableRunsError,
    RunNotFoundError,
    compare_runs,
    find_run,
    load_run,
)
from app.eval.config import OracleRetrieval, RunConfig
from app.eval.pipelines import QueryOutput
from app.eval.runner import RunInputs, run_eval, start_run


class _Fixed:
    """Returns a fixed ranking and echoes the gold answer (or a wrong one)."""

    def __init__(self, ranking: tuple[str, ...], correct: bool, fail_type: str = "") -> None:
        self.ranking, self.correct, self.fail_type = ranking, correct, fail_type

    async def run(self, query: Query) -> QueryOutput:
        if query.question_type == self.fail_type:
            raise RuntimeError("boom")
        return QueryOutput(self.ranking, query.answer if self.correct else "Nobody")


@pytest.fixture
def make_run(toy_raw: Path, tmp_path: Path):
    queries = list(load_dataset(toy_raw).queries)
    gold = {
        q.qid: [GoldFact(i, f"d-{i}", (f"d-{i}:000",)) for i, _ in enumerate(q.evidence_list)]
        for q in queries
    }
    config = RunConfig(
        name="t", chunkset="chunks-0123456789ab", retrieval=OracleRetrieval(kind="oracle")
    )

    def make(pipeline: _Fixed, split_sha: str = "s" * 64, subset: int | None = None) -> Path:
        inputs = RunInputs(queries[:subset], gold, "dev", split_sha, {"corpus.json": "c"})
        _, run_dir = start_run(tmp_path / "runs", config)
        asyncio.run(run_eval(config, Path("c.toml"), inputs, pipeline, run_dir, 2))
        return run_dir

    return make


def test_compare_reports_paired_diffs_and_mcnemar(make_run) -> None:
    weak = make_run(_Fixed(("d-9:000",), correct=False))
    strong = make_run(_Fixed(("d-0:000", "d-1:000", "d-2:000"), correct=True))
    result = compare_runs(weak, strong)
    assert (result["queries"], result["excluded_errors"]) == (4, 0)
    headline = result["retrieval"]["doc_complete@10"]
    assert (headline["a"], headline["b"], headline["diff"]) == (0.0, 1.0, 1.0)
    assert (headline["only_a"], headline["only_b"]) == (0, 3)
    assert headline["mcnemar_p"] == pytest.approx(0.25)  # 2 * (1/2)^3
    assert "mcnemar_p" not in result["retrieval"]["doc_mrr"]
    assert set(result["retrieval_by_type"]) == {
        "inference_query",
        "comparison_query",
        "temporal_query",
    }
    # Answers include the null query: the strong run abstains correctly, the weak one does not.
    assert (result["answers"]["a"], result["answers"]["b"]) == (0.0, 1.0)
    assert result["answers"]["n"] == 4
    # "Nobody" waits for the judge on answerable queries: wrong in "answers", right here.
    upper = result["answers_upper"]
    assert upper["b"] == 1.0 and upper["a"] == 0.75 and upper["n"] == 4 and "mcnemar_p" in upper


def test_errored_queries_are_excluded_from_both_sides(make_run) -> None:
    a = make_run(_Fixed(("d-0:000",), correct=True))
    b = make_run(_Fixed(("d-0:000",), correct=True, fail_type="comparison_query"))
    result = compare_runs(a, b)
    assert result["excluded_errors"] == 1
    assert result["retrieval"]["doc_recall@10"]["n"] == 2


def test_a_half_compares_only_its_queries(make_run) -> None:
    weak = make_run(_Fixed(("d-9:000",), correct=False))
    strong = make_run(_Fixed(("d-0:000", "d-1:000", "d-2:000"), correct=True))
    kept = [row["qid"] for row in load_run(weak)[1]][:2]
    result = compare_runs(weak, strong, half="held-out", qids=kept)
    assert (result["half"], result["queries"], result["answers"]["n"]) == ("held-out", 2, 2)
    assert compare_runs(weak, strong)["half"] is None


def test_runs_on_different_splits_or_queries_are_refused(make_run) -> None:
    base = make_run(_Fixed((), correct=True))
    with pytest.raises(IncomparableRunsError, match="split_sha256"):
        compare_runs(base, make_run(_Fixed((), correct=True), split_sha="t" * 64))
    with pytest.raises(IncomparableRunsError, match="different queries"):
        compare_runs(base, make_run(_Fixed((), correct=True), subset=2))


def test_runs_without_retrieval_or_answers_compare_to_none(make_run, tmp_path: Path) -> None:
    class Silent:
        async def run(self, query: Query) -> QueryOutput:
            return QueryOutput(None, None)

    result = compare_runs(make_run(Silent()), make_run(Silent()))
    assert result["retrieval"] is None and result["answers"] is None


def test_find_and_load_run(make_run, tmp_path: Path) -> None:
    run_dir = make_run(_Fixed((), correct=True))
    assert find_run(tmp_path / "runs", run_dir.name) == run_dir
    manifest, rows = load_run(run_dir)
    assert manifest["run_id"] == run_dir.name and len(rows) == 4
    assert json.loads((run_dir / "manifest.json").read_text("utf-8"))["status"] == "complete"
    with pytest.raises(RunNotFoundError, match="no eval run"):
        find_run(tmp_path / "runs", "missing-run")
