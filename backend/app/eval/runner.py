"""Run a pipeline over a split, score every query, and write the run folder.

``runs/eval/<run_id>/`` holds:

- ``manifest.json``: config and its hash, split and its hash, dataset and chunk set IDs,
  git commit (and whether the tree was dirty), package versions, status;
- ``results.jsonl``: one row per query with the ranking, metrics, answer verdict, cost,
  latency and any error;
- ``metrics.json``: per metric ``{mean, ci95, n}`` overall and per query type (bootstrap 95%
  intervals), answer summary with accuracy intervals, cost and latency.

A query whose pipeline call raises is recorded with its error, excluded from the metrics,
and counted; the run's status is then ``partial``.
"""

import asyncio
import json
import platform
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from app.artifacts import create_run_dir, git_dirty, git_sha
from app.data import download
from app.data.chunkset import chunkset_dir, load_gold
from app.data.gold import GoldFact
from app.data.multihop import Article, Query, QueryType, load_dataset
from app.data.splits import Split, load_split
from app.eval.answers import AnswerScore, Verdict, score_answer, summarize
from app.eval.config import RunConfig
from app.eval.pipelines import Pipeline, QueryOutput
from app.eval.retrieval import query_metrics
from app.eval.stats import mean_ci, mean_cis

_PACKAGES = ("pydantic", "openai", "fastembed", "tokenizers")


@dataclass(frozen=True)
class RunInputs:
    """The resolved data a run evaluates on."""

    queries: list[Query]
    gold: dict[str, list[GoldFact]]
    split: str
    split_sha256: str
    dataset_sha256: dict[str, str]
    articles: dict[str, Article] = field(default_factory=dict)  # by doc_id, for prompt excerpts


async def _execute(
    pipeline: Pipeline, queries: Sequence[Query], concurrency: int
) -> list[tuple[QueryOutput | None, str | None, float]]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(query: Query) -> tuple[QueryOutput | None, str | None, float]:
        async with semaphore:
            start = time.perf_counter()
            try:
                output = await pipeline.run(query)
            except Exception as exc:  # recorded per query; the run continues
                return None, f"{type(exc).__name__}: {exc}", (time.perf_counter() - start) * 1e3
            return output, None, (time.perf_counter() - start) * 1e3

    return await asyncio.gather(*(one(q) for q in queries))


def score_row(
    query: Query,
    facts: Sequence[GoldFact],
    output: QueryOutput | None,
    error: str | None,
    latency_ms: float,
) -> dict[str, Any]:
    """Build one ``results.jsonl`` row."""
    row: dict[str, Any] = {
        "qid": query.qid,
        "question_type": str(query.question_type),
        "latency_ms": round(latency_ms, 3),
        "cost_usd": output.cost_usd if output else 0.0,
        "error": error,
        "retrieved": None,
        "retrieval": None,
        "answer": None,
        "answer_score": None,
    }
    if output is None:
        return row
    if output.details is not None:
        row["details"] = dict(output.details)
    if output.chunk_ids is not None:
        row["retrieved"] = list(output.chunk_ids)
        if query.question_type is not QueryType.NULL:
            row["retrieval"] = query_metrics(output.chunk_ids, facts)
    if output.answer is not None:
        score = score_answer(query.query, query.question_type, query.answer, output.answer)
        row["answer"] = output.answer
        row["answer_score"] = {
            "verdict": str(score.verdict),
            "decided_by": score.decided_by,
            "reason": score.reason,
        }
    return row


def _estimates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    columns = {k: [r["retrieval"][k] for r in rows] for k in rows[0]["retrieval"]}
    return {k: estimate.as_dict() for k, estimate in mean_cis(columns).items()}


def _answer_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [(QueryType(r["question_type"]), _score(r["answer_score"])) for r in rows]
    summary = summarize(scores)
    answerable = [s.verdict for t, s in scores if t is not QueryType.NULL]
    if answerable:
        lower = [v is Verdict.CORRECT for v in answerable]
        upper = [v in (Verdict.CORRECT, Verdict.JUDGE) for v in answerable]
        summary["accuracy_lower_ci95"] = mean_ci(lower).as_dict()["ci95"]
        summary["accuracy_upper_ci95"] = mean_ci(upper).as_dict()["ci95"]
    return summary


def _answers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    return {
        **_answer_block(rows),
        "by_type": {t: _answer_block(rs) for t, rs in sorted(by_type.items())},
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute ``metrics.json`` from result rows."""
    ok = [r for r in rows if r["error"] is None]
    with_retrieval = [r for r in ok if r["retrieval"] is not None]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in with_retrieval:
        by_type[row["question_type"]].append(row)
    answered = [r for r in ok if r["answer_score"] is not None]
    latencies = sorted(r["latency_ms"] for r in ok)
    return {
        "queries": len(rows),
        "errors": len(rows) - len(ok),
        "retrieval": {
            "n": len(with_retrieval),
            "overall": _estimates(with_retrieval) if with_retrieval else None,
            "by_type": {t: {"n": len(rs), **_estimates(rs)} for t, rs in sorted(by_type.items())},
        },
        "answers": _answers(answered) if answered else None,
        "cost_usd": sum(r["cost_usd"] for r in rows),
        "latency_ms": {
            "p50": statistics.median(latencies) if latencies else None,
            "p95": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
            if latencies
            else None,
        },
    }


def _score(raw: dict[str, Any]) -> AnswerScore:
    return AnswerScore(Verdict(raw["verdict"]), raw["decided_by"], raw["reason"])


async def run_eval(
    config: RunConfig,
    config_path: Path,
    inputs: RunInputs,
    pipeline: Pipeline,
    run_dir: Path,
    concurrency: int,
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate ``pipeline`` on ``inputs`` into ``run_dir`` (from ``start_run``); return metrics.

    ``extra_manifest`` adds keys to the manifest, such as the generator and pre-flight estimate.
    """
    started = datetime.now(UTC)
    run_id = run_dir.name
    queries = sorted(inputs.queries, key=lambda q: q.qid)
    outcomes = await _execute(pipeline, queries, concurrency)
    rows = [
        score_row(q, inputs.gold.get(q.qid, []), output, error, latency)
        for q, (output, error, latency) in zip(queries, outcomes, strict=True)
    ]
    metrics = aggregate(rows)
    with (run_dir / "results.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "run_id": run_id,
        "status": "partial" if metrics["errors"] else "complete",
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "config_path": config_path.as_posix(),
        "config_sha256": config.sha256(),
        "config": config.canonical(),
        "split": inputs.split,
        "split_sha256": inputs.split_sha256,
        "dataset_sha256": inputs.dataset_sha256,
        "chunkset": config.chunkset,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in _PACKAGES},
        **(extra_manifest or {}),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def start_run(runs_dir: Path, config: RunConfig) -> tuple[str, Path]:
    """Create a new, empty ``runs/eval/<run_id>/`` folder for ``config``."""
    return create_run_dir(runs_dir, "eval", config.name)


class DatasetMismatchError(RuntimeError):
    """The raw dataset on disk is not the one the chunk set (and its gold) was built from."""


def load_run_inputs(
    data_dir: Path, chunkset: str, split: Split, *, allow_test: bool
) -> tuple[RunInputs, Path]:
    """Resolve split, dataset and gold for a run; return them and the chunk set folder.

    Fails if the raw files differ from those recorded in the chunk set's manifest, so gold
    labels can never be paired with a different dataset version.
    """
    splits_dir = data_dir / "splits"
    qids = set(load_split(split, splits_dir, allow_test=allow_test))
    set_dir = chunkset_dir(data_dir / "processed", chunkset)
    recorded = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))
    raw_dir = data_dir / "raw" / "multihop-rag"
    dataset_sha256 = {f.name: download.sha256_file(raw_dir / f.name) for f in download.FILES}
    if dataset_sha256 != recorded["inputs"]["dataset_sha256"]:
        raise DatasetMismatchError(f"raw dataset differs from the one {chunkset} was built from")
    dataset = load_dataset(raw_dir)
    split_hash = (splits_dir / f"{split}.txt.sha256").read_text(encoding="utf-8").split()[0]
    inputs = RunInputs(
        queries=[q for q in dataset.queries if q.qid in qids],
        gold=load_gold(set_dir),
        split=str(split),
        split_sha256=split_hash,
        dataset_sha256=dataset_sha256,
        articles={a.doc_id: a for a in dataset.articles},
    )
    return inputs, set_dir
