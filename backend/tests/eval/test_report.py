import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.data.gold import GoldFact
from app.data.multihop import Query, load_dataset
from app.eval.compare import IncomparableRunsError, RunNotFoundError
from app.eval.config import OracleRetrieval, RunConfig
from app.eval.pipelines import QueryOutput
from app.eval.report import DIRTY, PARTIAL, render_report, select_runs
from app.eval.runner import RunInputs, run_eval, start_run

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


class _Fixed:
    """Returns a fixed ranking and the gold answer (or none), optionally failing one type."""

    def __init__(self, ranking: tuple[str, ...], answer: bool, fail_type: str = "") -> None:
        self.ranking, self.answer, self.fail_type = ranking, answer, fail_type

    async def run(self, query: Query) -> QueryOutput:
        if query.question_type == self.fail_type:
            raise RuntimeError("boom")
        return QueryOutput(self.ranking, query.answer if self.answer else None)


GOOD = _Fixed(("d-0:000", "d-1:000", "d-2:000"), True)
BAD = _Fixed(("d-9:000",), False)


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def make_run(toy_raw: Path, runs_dir: Path):
    queries = list(load_dataset(toy_raw).queries)
    gold = {
        q.qid: [GoldFact(i, f"d-{i}", (f"d-{i}:000",)) for i, _ in enumerate(q.evidence_list)]
        for q in queries
    }

    def make(
        pipeline: _Fixed,
        name: str,
        *,
        split: str = "dev",
        split_sha: str = "s" * 64,
        started_at: str | None = None,
        description: str = "",
        dirty: bool = False,
    ) -> str:
        config = RunConfig(
            name=name,
            description=description,
            chunkset="chunks-0123456789ab",
            retrieval=OracleRetrieval(kind="oracle"),
        )
        inputs = RunInputs(queries, gold, split, split_sha, {"corpus.json": "c"})
        run_id, run_dir = start_run(runs_dir, config)
        asyncio.run(run_eval(config, Path("c.toml"), inputs, pipeline, run_dir, 2))
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["git_dirty"] = dirty
        if started_at:
            manifest["started_at"] = started_at
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return run_id

    return make


def test_selects_runs_by_split_in_manifest_start_order(make_run, runs_dir: Path) -> None:
    # Started later but created first: order must follow the manifest, not the folder name.
    late = make_run(GOOD, "late", started_at="2026-01-02T00:00:00+00:00")
    early = make_run(BAD, "early", started_at="2026-01-01T00:00:00+00:00")
    make_run(GOOD, "other", split="smoke")
    assert [r.run_id for r in select_runs(runs_dir, split="dev")] == [early, late]


def test_explicit_run_ids_and_refusals(make_run, runs_dir: Path) -> None:
    a = make_run(GOOD, "a")
    b = make_run(BAD, "b")
    c = make_run(GOOD, "c", split_sha="t" * 64)
    assert {r.run_id for r in select_runs(runs_dir, run_ids=[b, a, b])} == {a, b}
    with pytest.raises(IncomparableRunsError, match="split_sha256"):
        select_runs(runs_dir, run_ids=[a, c])
    with pytest.raises(RunNotFoundError, match="no eval run 'nope'"):
        select_runs(runs_dir, run_ids=["nope"])
    with pytest.raises(RunNotFoundError, match="no eval runs on split 'test'"):
        select_runs(runs_dir, split="test")


def test_metrics_are_recomputed_from_result_rows(make_run, runs_dir: Path) -> None:
    run_id = make_run(GOOD, "good")
    # A stale or older-format metrics.json must not leak into the report.
    (runs_dir / "eval" / run_id / "metrics.json").write_text("{}", encoding="utf-8")
    [record] = select_runs(runs_dir, split="dev")
    assert record.metrics["retrieval"]["overall"]["doc_complete@10"]["mean"] == 1.0


def test_report_lists_every_run_with_markers_and_provenance(make_run, runs_dir: Path) -> None:
    good = make_run(GOOD, "good", description="pipes | stay in one cell")
    flaky = make_run(_Fixed(("d-9:000",), False, "comparison_query"), "flaky", dirty=True)
    text = render_report(select_runs(runs_dir, split="dev"), generated_at=NOW)
    assert "# HopTrace eval report: dev split" in text
    assert f"| good | `{good}` | 4 | 0 | 1.000 [1.000, 1.000] |" in text
    assert f"| flaky{DIRTY}{PARTIAL} | `{flaky}` | 4 | 1 | 0.000 [0.000, 0.000] |" in text
    # The good run answers everything correctly; the flaky one never answers.
    assert "| 1.000 (0 pending) |" in text
    assert "comparison_query | inference_query | temporal_query" in text
    assert "1.000 [1.000, 1.000] (n=1)" in text
    assert f"- `{good}`: pipes \\| stay in one cell" in text
    assert f"- `{flaky}`: - (config sha256" in text
    assert "- split: `dev` sha256 `" + "s" * 64 + "`" in text
    assert "- corpus.json: sha256 `c`" in text
    assert "- generated: 2026-01-02T03:04:05+00:00" in text
    assert "Paired comparison" not in text
    assert text.endswith("\n")


class _Broken:
    async def run(self, query: Query) -> QueryOutput:
        raise RuntimeError("down")


def test_run_where_every_query_failed_still_appears(make_run, runs_dir: Path) -> None:
    broken = make_run(_Broken(), "broken")
    text = render_report(select_runs(runs_dir, split="dev"), generated_at=NOW)
    assert f"| broken{PARTIAL} | `{broken}` | 4 | 4 | - | - | - | - | - | 0.000000 | - |" in text
    assert "No retrieval metrics in the selected runs." in text


def test_baseline_adds_paired_comparisons(make_run, runs_dir: Path) -> None:
    base = make_run(BAD, "base")
    good = make_run(GOOD, "good")
    records = select_runs(runs_dir, split="dev")
    text = render_report(records, generated_at=NOW, baseline=base)
    assert f"## Paired comparison against `{base}`" in text
    assert f"| good | `{good}` | 0 | +1.000 [+1.000, +1.000] | 0.25 | - | - |" in text
    assert "uncorrected for multiple comparisons" in text

    alone = select_runs(runs_dir, run_ids=[base])
    assert "No other runs to compare" in render_report(alone, generated_at=NOW, baseline=base)
    with pytest.raises(IncomparableRunsError, match="not among the selected runs"):
        render_report(alone, generated_at=NOW, baseline=good)
