"""Paired comparison of two eval runs on the same queries.

Both runs must use the same split (same hash) and the same dataset. Queries that errored in
either run are excluded and counted. For each metric the result is the mean difference
``b - a`` with a paired bootstrap 95% interval. Pass/fail metrics (``*complete@k`` and
answer correctness, where a correct abstention on a null query counts as correct) also get
an exact McNemar p-value. Answers still waiting for the judge count as wrong in
``answers``; ``answers_upper`` repeats the test with them counted as correct, so the two
bracket any verdict the judge could give. p-values are reported uncorrected;
when many comparisons are read together, that has to be kept in mind.

A comparison can be restricted to one half of the dev split (``halve``): a system whose
rules were written on the design half is judged on the held-out half.
"""

import json
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path
from typing import Any

from app.eval.stats import mcnemar_exact, paired_diff_ci

RETRIEVAL_METRICS = (
    "doc_complete@10",
    "doc_recall@10",
    "chunk_complete@10",
    "chunk_recall@10",
    "doc_mrr",
    "doc_ndcg@10",
)
HEADLINE = "doc_complete@10"


class IncomparableRunsError(RuntimeError):
    """The two runs were not evaluated on the same queries and data."""


class RunNotFoundError(FileNotFoundError):
    """No eval run folder with the given ID."""


def find_run(runs_dir: Path, run_id: str) -> Path:
    """Return ``runs/eval/<run_id>``, or raise if it is not a complete run folder."""
    path = runs_dir / "eval" / run_id
    if not (path / "manifest.json").is_file():
        raise RunNotFoundError(f"no eval run {run_id!r} in {runs_dir / 'eval'}")
    return path


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a run folder's manifest and result rows."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    with (run_dir / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return manifest, rows


def format_p_value(p_value: float) -> str:
    """Format a p-value; one that underflowed to 0.0 (below ~1e-308) prints as ``<1e-300``."""
    return f"{p_value:.3g}" if p_value > 0 else "<1e-300"


def _is_binary(metric: str) -> bool:
    return "complete@" in metric


def _paired(a: list[float], b: list[float], binary: bool) -> dict[str, Any]:
    diff = paired_diff_ci(a, b)
    out: dict[str, Any] = {
        "a": sum(a) / len(a),
        "b": sum(b) / len(b),
        "diff": diff.mean,
        "diff_ci95": [diff.low, diff.high],
        "n": diff.n,
    }
    if binary:
        test = mcnemar_exact([x == 1.0 for x in a], [y == 1.0 for y in b])
        out |= {"only_a": test.only_a, "only_b": test.only_b, "mcnemar_p": test.p_value}
    return out


def compare_runs(
    dir_a: Path, dir_b: Path, *, half: str | None = None, qids: Collection[str] | None = None
) -> dict[str, Any]:
    """Compare run ``b`` against run ``a`` (positive diff means ``b`` is better).

    With ``qids``, only those queries count; ``half`` names them in the result.
    """
    manifest_a, rows_a = load_run(dir_a)
    manifest_b, rows_b = load_run(dir_b)
    for key in ("split", "split_sha256", "dataset_sha256"):
        if manifest_a[key] != manifest_b[key]:
            raise IncomparableRunsError(f"runs differ in {key}; compare runs on the same split")

    by_qid_b = {row["qid"]: row for row in rows_b}
    pairs = [(ra, by_qid_b[ra["qid"]]) for ra in rows_a if ra["qid"] in by_qid_b]
    if len(pairs) != len(rows_a) or len(pairs) != len(rows_b):
        raise IncomparableRunsError("runs cover different queries")
    if qids is not None:
        pairs = [(ra, rb) for ra, rb in pairs if ra["qid"] in qids]
    clean = [(ra, rb) for ra, rb in pairs if ra["error"] is None and rb["error"] is None]

    result: dict[str, Any] = {
        "a": manifest_a["run_id"],
        "b": manifest_b["run_id"],
        "split": manifest_a["split"],
        "half": half,
        "queries": len(pairs),
        "excluded_errors": len(pairs) - len(clean),
        "retrieval": None,
        "retrieval_by_type": None,
        "answers": None,
        "answers_upper": None,
    }

    retrieved = [(ra, rb) for ra, rb in clean if ra["retrieval"] and rb["retrieval"]]
    if retrieved:
        result["retrieval"] = {
            m: _paired(
                [ra["retrieval"][m] for ra, _ in retrieved],
                [rb["retrieval"][m] for _, rb in retrieved],
                _is_binary(m),
            )
            for m in RETRIEVAL_METRICS
        }
        by_type: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for ra, rb in retrieved:
            by_type[ra["question_type"]].append((ra, rb))
        result["retrieval_by_type"] = {
            t: _paired(
                [ra["retrieval"][HEADLINE] for ra, _ in ps],
                [rb["retrieval"][HEADLINE] for _, rb in ps],
                True,
            )
            for t, ps in sorted(by_type.items())
        }

    answered = [(ra, rb) for ra, rb in clean if ra["answer_score"] and rb["answer_score"]]
    for key, counted in (("answers", {"correct"}), ("answers_upper", {"correct", "judge"})):
        if answered:
            result[key] = _paired(
                [float(ra["answer_score"]["verdict"] in counted) for ra, _ in answered],
                [float(rb["answer_score"]["verdict"] in counted) for _, rb in answered],
                True,
            )
    return result
