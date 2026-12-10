"""Evaluate a question router by composing finished runs, one per route.

A router sends each question to one answering path. When every path has already answered
every question of a split, the routed system's answers are known: for each question, the row
of the path its route names. ``compose`` builds that run without sending anything. It is
exact rather than an estimate because the router reads only the question text and each path
answers a question independently of the others.

The composed run is an ordinary eval run folder. Its manifest adds ``composed_from`` (the
run behind each route) and ``routing``: the hash of the router's rules, and how the
dataset's question types fall into the router's shapes, separately for the half of the dev
split the rules were written on and for all other questions.
"""

import hashlib
import inspect
import json
import tomllib
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agent import router
from app.agent.router import Shape, classify
from app.artifacts import create_run_dir, git_dirty, git_sha
from app.data.multihop import Query, QueryType
from app.eval.runner import aggregate

Run = tuple[dict[str, Any], list[dict[str, Any]]]  # manifest, rows

# What the composed runs must agree on for their rows to belong to one system.
_SHARED = ("split", "split_sha256", "dataset_sha256", "chunkset", "cost_basis", "query_embeddings")
EXPECTED_SHAPE = {
    QueryType.TEMPORAL: Shape.TEMPORAL,
    QueryType.COMPARISON: Shape.COMPARISON,
    QueryType.INFERENCE: Shape.LOOKUP,
    QueryType.NULL: Shape.LOOKUP,
}


class RouteMismatchError(ValueError):
    """The given runs do not fit the router's routes or each other."""


class RouterConfig(BaseModel):
    """A router: the run config that answers each question shape."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    description: str = ""
    routes: dict[Shape, str]

    @field_validator("routes")
    @classmethod
    def _every_shape_has_a_route(cls, routes: dict[Shape, str]) -> dict[Shape, str]:
        missing = [str(s) for s in Shape if s not in routes]
        if missing:
            raise ValueError(f"no route for {', '.join(missing)}")
        return routes

    def sha256(self) -> str:
        """Hash the canonical JSON form of the config."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_router(path: Path) -> RouterConfig:
    """Parse a router TOML file."""
    with path.open("rb") as handle:
        return RouterConfig.model_validate(tomllib.load(handle))


def rules_sha256() -> str:
    """Hash the router's source, so a composed run names the exact rules it used."""
    return hashlib.sha256(inspect.getsource(router).encode("utf-8")).hexdigest()


def _by_config(config: RouterConfig, runs: Sequence[Run]) -> dict[str, Run]:
    by_name = {manifest["config"]["name"]: (manifest, rows) for manifest, rows in runs}
    wanted = set(config.routes.values())
    if set(by_name) != wanted or len(runs) != len(wanted):
        raise RouteMismatchError(
            f"{config.name} needs exactly one run of each of: {', '.join(sorted(wanted))}"
        )
    first = runs[0][0]
    for manifest, rows in runs:
        run_id = manifest["run_id"]
        if manifest["status"] != "complete" or "judged_from" in manifest:
            raise RouteMismatchError(f"{run_id} is partial or a judged copy; give complete runs")
        for key in _SHARED:
            if manifest.get(key) != first.get(key):
                raise RouteMismatchError(f"{run_id} differs from {first['run_id']} in {key}")
        if manifest["generation"]["context_k"] != first["generation"]["context_k"]:
            raise RouteMismatchError(f"{run_id} differs from {first['run_id']} in context_k")
        if [r["qid"] for r in rows] != [r["qid"] for r in runs[0][1]]:
            raise RouteMismatchError(f"{run_id} covers other queries than {first['run_id']}")
    return by_name


def _routing(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Gold type x shape counts, and the share of questions with the expected shape."""
    counts = Counter((r["question_type"], r["route"]) for r in rows)
    expected = sum(counts[(str(t), str(s))] for t, s in EXPECTED_SHAPE.items())
    return {
        "n": len(rows),
        "expected_shape": expected / len(rows) if rows else None,
        "shapes_by_type": {
            str(t): {str(s): counts[(str(t), str(s))] for s in Shape} for t in QueryType
        },
    }


def compose(
    config: RouterConfig,
    runs: Sequence[Run],
    queries: Mapping[str, Query],
    design: Collection[str],
) -> Run:
    """Return the routed run (manifest fields, rows) built from one finished run per route.

    ``design`` holds the qids the router's rules were written on.
    """
    by_name = _by_config(config, runs)
    answers = {name: {r["qid"]: r for r in rows} for name, (_, rows) in by_name.items()}
    rows = []
    for row in runs[0][1]:
        shape = classify(queries[row["qid"]].query)
        rows.append({**answers[config.routes[shape]][row["qid"]], "route": str(shape)})
    first = runs[0][0]
    manifest = {
        "config": config.model_dump(mode="json"),
        "config_sha256": config.sha256(),
        **{key: first[key] for key in _SHARED if key in first},
        "generation": {"context_k": first["generation"]["context_k"]},
        "composed_from": {
            str(s): by_name[name][0]["run_id"] for s, name in sorted(config.routes.items())
        },
        "routing": {
            "rules_sha256": rules_sha256(),
            "design": _routing([r for r in rows if r["qid"] in design]),
            "held-out": _routing([r for r in rows if r["qid"] not in design]),
        },
    }
    return manifest, rows


def write_routed_run(runs_dir: Path, config_path: Path, run: Run) -> tuple[str, Path]:
    """Write a composed run as a new eval run folder."""
    manifest, rows = run
    run_id, run_dir = create_run_dir(runs_dir, "eval", manifest["config"]["name"])
    now = datetime.now(UTC).isoformat(timespec="seconds")
    manifest = {
        "run_id": run_id,
        "status": "complete",
        "started_at": now,
        "finished_at": now,
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "config_path": config_path.as_posix(),
        **manifest,
    }
    for name, payload in (("manifest", manifest), ("metrics", aggregate(rows))):
        (run_dir / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (run_dir / "results.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return run_id, run_dir
