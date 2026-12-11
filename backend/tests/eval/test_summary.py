import json
from pathlib import Path
from typing import Any

import pytest

from app.eval.compare import HEADLINE, load_run
from app.eval.pareto import ParetoConfig, System, pareto_table
from app.eval.retrieval import metric_names
from app.eval.runner import aggregate
from app.eval.summary import run_summaries

MANIFEST = {
    "split": "dev",
    "split_sha256": "s",
    "dataset_sha256": {},
    "status": "complete",
    "git_dirty": False,
    "started_at": "2026-01-01T00:00:00+00:00",
}


def _row(n: int, verdict: str | None, evidence: float | None, **over: Any) -> dict[str, Any]:
    metrics = None if evidence is None else dict.fromkeys(metric_names(), evidence)
    score = verdict and {"verdict": verdict, "decided_by": "rule", "reason": ""}
    row = {
        "qid": f"q-{n}",
        "question_type": "null_query" if evidence is None else "inference_query",
        "latency_ms": 1.0,
        "cost_usd": 0.001,
        "error": None,
        "retrieved": ["d:000"],
        "retrieval": metrics,
        "answer": "x",
        "answer_score": score,
    }
    return row | over


ROWS = [
    _row(0, "correct", 1.0),
    _row(1, "judge", 1.0),
    _row(2, "wrong", 0.0),
    _row(3, "correct", None),  # abstained on a question without an answer
    _row(4, None, None, question_type="inference_query", error="boom", cost_usd=0.0),
]


def _write(runs: Path, run_id: str, rows: list[dict[str, Any]], **manifest: Any) -> None:
    run_dir = runs / "eval" / run_id
    run_dir.mkdir(parents=True)
    payload = {"run_id": run_id, "config": {"name": run_id}, **MANIFEST, **manifest}
    (run_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (run_dir / "results.jsonl").write_text(text, encoding="utf-8")


def test_no_runs_is_an_empty_list(tmp_path: Path) -> None:
    assert run_summaries(tmp_path) == []


def test_a_summary_agrees_with_the_one_run_metrics(tmp_path: Path) -> None:
    _write(tmp_path, "a", ROWS)
    [summary] = run_summaries(tmp_path)
    assert (summary["queries"], summary["errors"], summary["pending"]) == (5, 1, 1)
    # Over every question that did not error: two of four right, a third if the judge agrees.
    assert summary["correct"]["mean"] == 0.5 and summary["correct"]["n"] == 4
    assert summary["correct_if_pending_right"] == 0.75
    metrics = aggregate(load_run(tmp_path / "eval" / "a")[1])
    assert summary["evidence"] == metrics["retrieval"]["overall"][HEADLINE]


def test_runs_are_listed_in_start_order_without_the_test_split(tmp_path: Path) -> None:
    _write(tmp_path, "late", ROWS, started_at="2026-01-03T00:00:00+00:00")
    _write(tmp_path, "early", ROWS[:2], started_at="2026-01-02T00:00:00+00:00", split="smoke")
    _write(tmp_path, "locked", ROWS, split="test")
    assert [s["run_id"] for s in run_summaries(tmp_path)] == ["early", "late"]


def test_a_run_without_answers_has_no_accuracy(tmp_path: Path) -> None:
    _write(tmp_path, "search", [_row(0, None, 1.0, answer=None)])
    [summary] = run_summaries(tmp_path)
    assert summary["correct"] is None and summary["correct_if_pending_right"] is None
    assert summary["evidence"]["mean"] == 1.0


def test_cost_is_the_pareto_cost_and_absent_when_not_at_list_price(tmp_path: Path) -> None:
    priced = {"cost_basis": "replay", "query_embeddings": {"cost_usd": 0.004}}
    rows = ROWS[:4]
    for name in ("x", "y"):
        _write(tmp_path, name, rows, **priced)
        _write(tmp_path, f"{name}-judged", rows, **priced, judged_from=name)
    _write(tmp_path, "cached", rows)
    _write(tmp_path, "old", rows, cost_basis="replay", query_embeddings={"preflight": {}})
    _write(tmp_path, "local", rows, cost_basis="replay")
    costs = {s["run_id"]: s["cost_per_1k_usd"] for s in run_summaries(tmp_path)}
    assert costs["cached"] is None and costs["old"] is None
    assert costs["local"] == pytest.approx(1.0)
    systems = [System(run=f"{n}-judged", label=n) for n in ("x", "y")]
    config = ParetoConfig(name="p", cost_range=(0, 1), accuracy_range=(0, 1), system=systems)
    table = pareto_table(tmp_path, config)
    assert costs["x-judged"] == pytest.approx(table["systems"][0]["cost_per_1k_usd"])
    assert costs["x-judged"] == pytest.approx(2.0)
