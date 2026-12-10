"""Cost against accuracy for a declared set of systems, and which of them are worth paying for.

A system is on the Pareto frontier when no other system is at least as accurate for at most
the same cost. The systems are declared in a TOML file, so none can be dropped quietly after
seeing the results; every one of them is in the table whether or not it did well.

- **Accuracy** is measured on judged runs, with a bootstrap 95% interval. The parent run adds
  bounds: the answers the rules left open counted as wrong (lower) and as right (upper).
- **Cost** is the API list price per 1,000 queries, including each query's share of the
  batched query embeddings. Runs must state list prices (``hoptrace eval --replay``), since a
  run that reused cached calls otherwise looks cheaper than it is. Local compute (the BGE
  embedder, BM25, the vector database) is not priced.

The frontier compares point estimates. Neighbouring systems can be within each other's
uncertainty, so a place on it is not a significance claim.
"""

import tomllib
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.eval.compare import find_run, load_run
from app.eval.stats import mean_ci

_SAME = ("split", "split_sha256", "dataset_sha256")


class ParetoInputError(ValueError):
    """A run cannot be placed on the cost and accuracy axes next to the others."""


class System(BaseModel):
    """One judged run, the name it is shown under, and its label's offset from the point.

    The offset is in pixels (right, down); a label left of the point ends there.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: str
    label: str = Field(min_length=1)
    offset: tuple[float, float] = (10, 4.5)


class ParetoConfig(BaseModel):
    """The systems to compare and the region of the plane the chart shows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    description: str = ""
    notes: list[str] = []
    half: Literal["design", "held-out"] | None = None
    cost_range: tuple[float, float]
    accuracy_range: tuple[float, float]
    system: list[System] = Field(min_length=2)

    @model_validator(mode="after")
    def _ranges_ascend_and_systems_differ(self) -> "ParetoConfig":
        for low, high in (self.cost_range, self.accuracy_range):
            if low >= high:
                raise ValueError("a range must go from low to high")
        for values in ([s.run for s in self.system], [s.label for s in self.system]):
            if len(set(values)) != len(values):
                raise ValueError("two systems share a run or a label")
        return self


def load_pareto(path: Path) -> ParetoConfig:
    """Parse a Pareto TOML file."""
    with path.open("rb") as handle:
        return ParetoConfig.model_validate(tomllib.load(handle))


def _accuracy(rows: list[dict[str, Any]], counted: Collection[str]) -> list[float]:
    return [float(row["answer_score"]["verdict"] in counted) for row in rows]


def _query_embedding_cost(manifest: dict[str, Any], queries: int) -> float:
    """One query's share of the run's batched query embeddings (0 for a local embedder)."""
    embeddings = manifest.get("query_embeddings")
    if not embeddings:
        return 0.0
    if "cost_usd" not in embeddings:
        raise ParetoInputError(
            f"{manifest['run_id']} does not record its query-embedding cost; "
            "run `hoptrace eval --replay` again"
        )
    return embeddings["cost_usd"] / queries


def _system_row(
    runs_dir: Path, system: System, qids: Collection[str] | None
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    manifest, all_rows = load_run(find_run(runs_dir, system.run))
    if "judged_from" not in manifest or manifest["status"] != "complete":
        raise ParetoInputError(f"{system.run} is not a judged copy of a complete run")
    if not manifest.get("cost_basis"):
        raise ParetoInputError(
            f"{system.run} does not state list prices; run `hoptrace eval --replay`, then judge it"
        )
    _, parent_rows = load_run(find_run(runs_dir, manifest["judged_from"]))
    rows, parents = (
        [r for r in group if qids is None or r["qid"] in qids] for group in (all_rows, parent_rows)
    )
    if not rows:
        raise ParetoInputError(f"{system.run} has no queries in the chosen half")
    per_query = sum(r["cost_usd"] for r in rows) / len(rows)
    per_query += _query_embedding_cost(manifest, len(all_rows))
    accuracy = mean_ci(_accuracy(rows, {"correct"}))
    lower, upper = (_accuracy(parents, c) for c in ({"correct"}, {"correct", "judge"}))
    entry = {
        "label": system.label,
        "run": system.run,
        "parent": manifest["judged_from"],
        "cost_per_1k_usd": per_query * 1000,
        "accuracy": accuracy.mean,
        "accuracy_ci95": [accuracy.low, accuracy.high],
        "accuracy_bounds": [sum(lower) / len(lower), sum(upper) / len(upper)],
    }
    return entry, manifest, [r["qid"] for r in rows]


def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    cost_a, cost_b = a["cost_per_1k_usd"], b["cost_per_1k_usd"]
    no_worse = cost_a <= cost_b and a["accuracy"] >= b["accuracy"]
    return no_worse and (cost_a < cost_b or a["accuracy"] > b["accuracy"])


def pareto_table(
    runs_dir: Path, config: ParetoConfig, qids: Collection[str] | None = None
) -> dict[str, Any]:
    """Return every system's cost and accuracy on ``qids``, cheapest first, frontier marked."""
    entries, first, first_qids = [], None, None
    for system in config.system:
        entry, manifest, covered = _system_row(runs_dir, system, qids)
        if first is None:
            first, first_qids = manifest, covered
        elif covered != first_qids or any(manifest[k] != first[k] for k in _SAME):
            raise ParetoInputError(f"{system.run} covers other queries than {first['run_id']}")
        entries.append(entry)
    for entry in entries:
        entry["frontier"] = not any(_dominates(other, entry) for other in entries)
    return {
        "name": config.name,
        "split": first["split"],
        "half": config.half,
        "queries": len(first_qids),
        "systems": sorted(entries, key=lambda e: (e["cost_per_1k_usd"], -e["accuracy"])),
    }
