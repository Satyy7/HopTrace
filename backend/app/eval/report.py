"""Markdown ablation report over the eval runs of one split.

The report is rendered from run folders only, so every number in it traces to a ``run_id``.
Aggregates are recomputed from each run's ``results.jsonl`` (the per-query record) with the
current, seeded aggregation code, so runs written by older versions are summarized exactly
like new ones. Selection is either every run whose manifest names the split, or an explicit
list of run IDs; all selected runs must share the split hash and dataset hashes. Runs are
ordered by their manifest's ``started_at``. Every selected run is listed, whether or not it
helped. Runs made from a dirty working tree and runs with errored queries are marked.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.eval.compare import (
    HEADLINE,
    IncomparableRunsError,
    RunNotFoundError,
    compare_runs,
    find_run,
    format_p_value,
    load_run,
)
from app.eval.runner import aggregate

TABLE_METRICS = ("doc_complete@10", "doc_recall@10", "chunk_complete@10", "doc_mrr")
DIRTY = "\N{DAGGER}"
PARTIAL = "\N{DOUBLE DAGGER}"
_DASH = "-"


@dataclass(frozen=True)
class RunRecord:
    """One run's folder, manifest and metrics aggregated from its result rows."""

    path: Path
    manifest: dict[str, Any]
    metrics: dict[str, Any]

    @property
    def run_id(self) -> str:
        """The run's ID (its folder name)."""
        return str(self.manifest["run_id"])


def _load(path: Path) -> RunRecord:
    manifest, rows = load_run(path)
    return RunRecord(path, manifest, aggregate(rows))


def select_runs(
    runs_dir: Path, *, split: str | None = None, run_ids: list[str] | None = None
) -> list[RunRecord]:
    """Return the selected runs in start order.

    With ``run_ids``, exactly those runs are used (a missing one raises). Otherwise every run
    under ``runs/eval`` whose manifest split equals ``split`` is used.
    """
    if run_ids:
        folders = [find_run(runs_dir, run_id) for run_id in dict.fromkeys(run_ids)]
    else:
        folders = [
            path.parent
            for path in sorted((runs_dir / "eval").glob("*/manifest.json"))
            if json.loads(path.read_text(encoding="utf-8"))["split"] == split
        ]
    records = [_load(folder) for folder in folders]
    if not records:
        raise RunNotFoundError(
            f"no eval runs on split {split!r}; run: uv run hoptrace eval <config> --split {split}"
        )
    first = records[0].manifest
    for record in records[1:]:
        for key in ("split", "split_sha256", "dataset_sha256"):
            if record.manifest[key] != first[key]:
                raise IncomparableRunsError(
                    f"{record.run_id} differs from {records[0].run_id} in {key}; "
                    "report runs from one split"
                )
    records.sort(key=lambda r: (r.manifest["started_at"], r.run_id))
    return records


def _ci(estimate: dict[str, Any] | None) -> str:
    if estimate is None:
        return _DASH
    low, high = estimate["ci95"]
    return f"{estimate['mean']:.3f} [{low:.3f}, {high:.3f}]"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _label(record: RunRecord) -> str:
    marks = (DIRTY if record.manifest["git_dirty"] else "") + (
        PARTIAL if record.manifest["status"] != "complete" else ""
    )
    return f"{record.manifest['config']['name']}{marks}"


def format_accuracy(answers: dict[str, Any] | None) -> str:
    """Accuracy bounds over answerable queries, e.g. ``0.412-0.455 (12 pending)``."""
    if not answers or answers["accuracy_lower"] is None:
        return _DASH
    lower, upper = answers["accuracy_lower"], answers["accuracy_upper"]
    bounds = f"{lower:.3f}" if lower == upper else f"{lower:.3f}-{upper:.3f}"
    return f"{bounds} ({answers['judge_pending']} pending)"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


def _main_table(records: list[RunRecord]) -> list[str]:
    header = ["Config", "run_id", "n", "errors", *TABLE_METRICS, "answer acc.", "cost $", "p50 ms"]
    rows = []
    for r in records:
        overall = r.metrics["retrieval"]["overall"] or {}
        p50 = r.metrics["latency_ms"]["p50"]
        rows.append(
            [
                _label(r),
                f"`{r.run_id}`",
                str(r.metrics["queries"]),
                str(r.metrics["errors"]),
                *(_ci(overall.get(m)) for m in TABLE_METRICS),
                format_accuracy(r.metrics["answers"]),
                f"{r.metrics['cost_usd']:.6f}",
                _DASH if p50 is None else f"{p50:.1f}",
            ]
        )
    return _table(header, rows)


def _type_table(records: list[RunRecord]) -> list[str]:
    types = sorted({t for r in records for t in r.metrics["retrieval"]["by_type"]})
    if not types:
        return ["No retrieval metrics in the selected runs."]
    rows = []
    for r in records:
        by_type = r.metrics["retrieval"]["by_type"]
        cells = [
            f"{_ci(by_type[t][HEADLINE])} (n={by_type[t]['n']})" if t in by_type else _DASH
            for t in types
        ]
        rows.append([_label(r), *cells])
    return _table(["Config", *types], rows)


def _diff(entry: dict[str, Any] | None) -> tuple[str, str]:
    if entry is None:
        return _DASH, _DASH
    low, high = entry["diff_ci95"]
    diff = f"{entry['diff']:+.3f} [{low:+.3f}, {high:+.3f}]"
    return diff, format_p_value(entry["mcnemar_p"])


def _baseline_table(records: list[RunRecord], baseline: RunRecord) -> list[str]:
    rows = []
    for r in records:
        if r.run_id == baseline.run_id:
            continue
        result = compare_runs(baseline.path, r.path)
        headline = (result["retrieval"] or {}).get(HEADLINE)
        rows.append(
            [
                _label(r),
                f"`{r.run_id}`",
                str(result["excluded_errors"]),
                *_diff(headline),
                *_diff(result["answers"]),
            ]
        )
    if not rows:
        return ["No other runs to compare against the baseline."]
    header = [
        "Config",
        "run_id",
        "excluded",
        f"diff {HEADLINE}",
        "McNemar p",
        "diff answer correct",
        "McNemar p",
    ]
    return _table(header, rows)


def _config_line(record: RunRecord) -> str:
    manifest = record.manifest
    description = _cell(manifest["config"].get("description") or _DASH)
    git = (manifest["git_sha"] or "unknown")[:12]
    return (
        f"- `{record.run_id}`: {description} "
        f"(config sha256 `{manifest['config_sha256'][:12]}`, git `{git}`)"
    )


def render_report(
    records: list[RunRecord],
    *,
    generated_at: datetime,
    baseline: str | None = None,
) -> str:
    """Render the markdown report for ``records`` (all on one split, already ordered)."""
    first = records[0].manifest
    lines = [
        f"# HopTrace eval report: {first['split']} split",
        "",
        f"{len(records)} runs, listed in start order. Every run on the split is included, "
        "including ones that did not improve on the baseline. Retrieval metrics cover "
        "answerable queries only; values are mean [95% bootstrap interval].",
        "",
        f"Markers: {DIRTY} run from a working tree with uncommitted changes; "
        f"{PARTIAL} some queries errored and are excluded from the metrics.",
        "",
        "## Runs",
        "",
        *_main_table(records),
        "",
        "Answer accuracy is shown as lower-upper bounds: the upper bound counts answers still "
        "waiting for the judge as correct.",
        "",
        f"## {HEADLINE} by question type",
        "",
        *_type_table(records),
    ]
    if baseline is not None:
        base = next((r for r in records if r.run_id == baseline), None)
        if base is None:
            raise IncomparableRunsError(f"baseline {baseline!r} is not among the selected runs")
        lines += [
            "",
            f"## Paired comparison against `{baseline}`",
            "",
            *_baseline_table(records, base),
            "",
            "Differences are candidate minus baseline with a paired bootstrap 95% interval; "
            "McNemar p-values are exact and uncorrected for multiple comparisons.",
        ]
    lines += ["", "## Configs", ""]
    lines += [_config_line(r) for r in records]
    lines += [
        "",
        "## Provenance",
        "",
        f"- split: `{first['split']}` sha256 `{first['split_sha256']}`",
        *(f"- {name}: sha256 `{sha}`" for name, sha in sorted(first["dataset_sha256"].items())),
        f"- generated: {generated_at.isoformat(timespec='seconds')}",
    ]
    return "\n".join(lines) + "\n"
