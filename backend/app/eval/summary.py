"""One line per eval run: what it is, how well it did and what it costs.

Reading every run and bootstrapping each one separately takes minutes. Here DuckDB reads
the result rows of all runs at once, and runs of equal size share one bootstrap pass, so
the whole list takes seconds. The numbers are those of the one-run commands:

- ``evidence`` is the mean of ``doc_complete@10`` over answerable questions;
- ``correct`` is the share of *all* questions answered correctly, where abstaining is the
  correct answer to a question without one. It is the accuracy ``hoptrace compare``,
  ``holm`` and ``pareto`` use. Answers still waiting for the judge count as wrong;
  ``correct_if_pending_right`` counts them as right.

A run states a cost only if its calls were priced in full. One that reused cached calls
paid less than it costs, so its cost is left out rather than shown too low.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.data.splits import Split
from app.eval.compare import HEADLINE
from app.eval.stats import mean_cis
from app.eval.store import RunStore


def _cost_per_1k(manifest: dict[str, Any], rows_usd: float, queries: int) -> float | None:
    """List price of 1,000 queries, with their share of the batched query embeddings."""
    embeddings = manifest.get("query_embeddings")
    if not manifest.get("cost_basis") or (embeddings and "cost_usd" not in embeddings):
        return None
    return (rows_usd + (embeddings["cost_usd"] if embeddings else 0.0)) / queries * 1000


def _estimates(samples: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
    """Means with intervals; samples of equal size go through one bootstrap pass."""
    by_size: dict[int, dict[str, list[float]]] = defaultdict(dict)
    for name, values in samples.items():
        by_size[len(values)][name] = values
    return {
        name: estimate.as_dict()
        for columns in by_size.values()
        for name, estimate in mean_cis(columns).items()
    }


def run_summaries(runs_dir: Path) -> list[dict[str, Any]]:
    """Summarize every eval run in start order, leaving out runs on the test split."""
    paths = (runs_dir / "eval").glob("*/manifest.json")
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    manifests = [m for m in manifests if m["split"] != Split.TEST]
    manifests.sort(key=lambda m: (m["started_at"], m["run_id"]))
    with RunStore(runs_dir) as store:
        results = store.samples([m["run_id"] for m in manifests], HEADLINE)
    estimates = _estimates(
        {
            f"{run_id} {name}": result[name]
            for run_id, result in results.items()
            for name in ("evidence", "correct")
            if result[name]
        }
    )
    summaries = []
    for manifest in manifests:
        run_id = manifest["run_id"]
        result = results[run_id]
        correct = estimates.get(f"{run_id} correct")
        pending = result["pending"]
        summaries.append(
            {
                "run_id": run_id,
                "config": manifest["config"]["name"],
                "description": manifest["config"].get("description", ""),
                "split": manifest["split"],
                "status": manifest["status"],
                "git_dirty": manifest["git_dirty"],
                "started_at": manifest["started_at"],
                "judged_from": manifest.get("judged_from"),
                "queries": result["queries"],
                "errors": result["errors"],
                "evidence": estimates.get(f"{run_id} evidence"),
                "correct": correct,
                "correct_if_pending_right": correct and correct["mean"] + pending / correct["n"],
                "pending": pending,
                "cost_per_1k_usd": _cost_per_1k(manifest, result["cost_usd"], result["queries"]),
            }
        )
    return summaries
