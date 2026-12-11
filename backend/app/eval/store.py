"""SQL over run folders with DuckDB; the files stay the only source of truth.

Views are defined over ``runs/eval/*/manifest.json`` and ``runs/eval/*/results.jsonl`` and
read the files at query time. There is no database file to keep in sync: a new run folder
shows up on the next query, and a deleted one disappears. The results schema is declared
explicitly (not inferred), so runs without answers or errors still have typed columns.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb

from app.eval.retrieval import metric_names

METRICS = metric_names()
_RETRIEVAL = "STRUCT(" + ", ".join(f'"{m}" DOUBLE' for m in METRICS) + ")"
_RESULT_COLUMNS = {
    "qid": "VARCHAR",
    "question_type": "VARCHAR",
    "latency_ms": "DOUBLE",
    "cost_usd": "DOUBLE",
    "error": "VARCHAR",
    "retrieved": "VARCHAR[]",
    "retrieval": _RETRIEVAL,
    "answer": "VARCHAR",
    "answer_score": "STRUCT(verdict VARCHAR, decided_by VARCHAR, reason VARCHAR)",
}


def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def _check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose one of {', '.join(METRICS)}")
    return metric


class RunStore:
    """Read-only SQL access to every eval run under ``runs_dir``."""

    def __init__(self, runs_dir: Path) -> None:
        """Open an in-memory DuckDB with views over the run folders (if any exist)."""
        self._con = duckdb.connect()
        eval_dir = runs_dir / "eval"
        self._empty = not any(eval_dir.glob("*/manifest.json"))
        if self._empty:
            return
        columns = "{" + ", ".join(f"'{k}': '{v}'" for k, v in _RESULT_COLUMNS.items()) + "}"
        self._con.execute(
            "create view manifests as select * from read_json("
            f"'{_sql_path(eval_dir)}/*/manifest.json', sample_size=-1)"
        )
        self._con.execute(
            "create view results as select parse_filename(parse_dirpath(filename)) as run_id, * "
            f"exclude (filename) from read_json('{_sql_path(eval_dir)}/*/results.jsonl', "
            f"format='newline_delimited', filename=true, columns={columns})"
        )

    def close(self) -> None:
        """Close the DuckDB connection."""
        self._con.close()

    def __enter__(self) -> "RunStore":
        """Use as a context manager."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close on exit."""
        self.close()

    def _rows(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        cursor = self._con.execute(sql, params)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def runs(
        self, split: str | None = None, metric: str = "doc_complete@10"
    ) -> list[dict[str, Any]]:
        """One row per run: identity, status, query and error counts, cost, mean of ``metric``."""
        if self._empty:
            return []
        metric = _check_metric(metric)
        return self._rows(
            f"""
            select m.run_id, m.config.name as config, m.split, m.status, m.git_dirty,
                   count(r.qid) as queries,
                   count(r.error) as errors,
                   sum(r.cost_usd) as cost_usd,
                   avg(r.retrieval."{metric}") as mean
            from manifests m join results r using (run_id)
            where $split is null or m.split = $split
            group by all order by m.run_id
            """,
            {"split": split},
        )

    def by_type(self, run_id: str, metric: str = "doc_complete@10") -> list[dict[str, Any]]:
        """Mean of ``metric`` per query type for one run (answerable queries only)."""
        if self._empty:
            return []
        metric = _check_metric(metric)
        return self._rows(
            f"""
            select question_type, count(*) as n, avg(retrieval."{metric}") as mean
            from results
            where run_id = $run_id and error is null and retrieval is not null
            group by all order by question_type
            """,
            {"run_id": run_id},
        )

    def samples(self, run_ids: Sequence[str], metric: str) -> dict[str, dict[str, Any]]:
        """Per run: counts, cost, and the per-query values behind its headline means.

        ``evidence`` holds ``metric`` of each answerable query and ``correct`` whether each
        answer is (1.0 or 0.0), both in qid order and without queries that errored.
        """
        if self._empty:
            return {}
        metric = _check_metric(metric)
        rows = self._rows(
            f"""
            select run_id,
                   count(*) as queries,
                   count(error) as errors,
                   sum(cost_usd) as cost_usd,
                   count(*) filter (answer_score.verdict = 'judge') as pending,
                   list(retrieval."{metric}" order by qid)
                       filter (error is null and retrieval is not null) as evidence,
                   list((answer_score.verdict = 'correct')::double order by qid)
                       filter (error is null and answer_score is not null) as correct
            from results where list_contains($run_ids, run_id) group by run_id
            """,
            {"run_ids": list(run_ids)},
        )
        return {row.pop("run_id"): row for row in rows}

    def results(self, run_id: str) -> list[dict[str, Any]]:
        """All per-query rows of one run, in qid order."""
        if self._empty:
            return []
        return self._rows(
            "select * exclude (run_id) from results where run_id = $run_id order by qid",
            {"run_id": run_id},
        )
