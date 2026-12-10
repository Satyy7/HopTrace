"""Holm-Bonferroni correction over a declared family of paired comparisons.

Every configuration change was tested against its baseline with an exact McNemar test.
Reported one by one, some of those p-values fall under 0.05 by chance; Holm's step-down
procedure controls the family-wise error rate across all of them. The family is declared
in a TOML file (one ``[[test]]`` per claim: a compare artifact and one binary metric), so
the set of tests is fixed in the repository rather than picked after seeing the results.

An answer claim measured on judged copies of runs can name ``bounds``: the compare
artifact of the parent runs, whose answers count the judge's open answers as wrong (lower
bound) and as right (upper bound). Holm is then applied three times over the whole family,
with the judged, lower and upper p-value of every such claim; a claim is robust when it is
significant under all three, whatever the judge's verdicts were.
"""

import json
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

ANSWERS = "answer_correct"


class FamilyTest(BaseModel):
    """One claim: ``metric`` in the compare artifact ``compare``.

    ``metric`` is ``answer_correct`` or a retrieval metric with a McNemar test, such as
    ``doc_complete@10``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    compare: str = Field(pattern=r"^compare-\d{8}T\d{6}Z$")
    metric: str
    bounds: str | None = Field(default=None, pattern=r"^compare-\d{8}T\d{6}Z$")

    @model_validator(mode="after")
    def _bounds_only_for_answers(self) -> "FamilyTest":
        if self.bounds is not None and self.metric != ANSWERS:
            raise ValueError(f"bounds apply to {ANSWERS} only")
        return self


class Family(BaseModel):
    """A named family of tests corrected together."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    description: str = ""
    alpha: float = Field(default=0.05, gt=0, lt=1)
    test: list[FamilyTest] = Field(min_length=1)


def load_family(path: Path) -> Family:
    """Parse a family TOML file."""
    with path.open("rb") as handle:
        return Family.model_validate(tomllib.load(handle))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order (monotone, capped at 1)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _entry(compare: dict[str, Any], metric: str) -> dict[str, Any]:
    if metric == ANSWERS:
        entry = compare.get("answers")
    else:
        entry = (compare.get("retrieval") or {}).get(metric)
    if not entry or "mcnemar_p" not in entry:
        raise ValueError(f"{compare['run_id']} has no McNemar test for {metric}")
    return entry


def _read_compare(runs_dir: Path, compare_id: str) -> dict[str, Any]:
    path = runs_dir / "compare" / f"{compare_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no compare artifact {path}; run `hoptrace compare` first")
    return json.loads(path.read_text("utf-8"))


def _parent(runs_dir: Path, run_id: str) -> str | None:
    path = runs_dir / "eval" / run_id / "manifest.json"
    return json.loads(path.read_text("utf-8")).get("judged_from") if path.is_file() else None


def _bounds(runs_dir: Path, compare: dict[str, Any], bounds_id: str) -> dict[str, Any]:
    bounds = _read_compare(runs_dir, bounds_id)
    for side in ("a", "b"):
        if _parent(runs_dir, compare[side]) != bounds[side]:
            raise ValueError(f"{bounds_id} does not compare the parent runs of {compare['run_id']}")
    if bounds.get("half") != compare.get("half"):
        raise ValueError(f"{bounds_id} covers other queries than {compare['run_id']}")
    lower, upper = _entry(bounds, ANSWERS), bounds.get("answers_upper")
    if not upper:
        raise ValueError(f"{bounds_id} has no upper bound; run `hoptrace compare` again")
    return {
        "compare": bounds_id,
        "diff_lower": lower["diff"],
        "p_lower": lower["mcnemar_p"],
        "diff_upper": upper["diff"],
        "p_upper": upper["mcnemar_p"],
    }


def holm_table(runs_dir: Path, family: Family) -> dict[str, Any]:
    """Read each test's compare artifact and add Holm-adjusted p-values (and bounds)."""
    rows = []
    for test in family.test:
        compare = _read_compare(runs_dir, test.compare)
        entry = _entry(compare, test.metric)
        rows.append(
            {
                "label": test.label,
                "compare": test.compare,
                "split": compare["split"],
                "half": compare.get("half"),
                "a": compare["a"],
                "b": compare["b"],
                "metric": test.metric,
                "diff": entry["diff"],
                "diff_ci95": entry["diff_ci95"],
                "p": entry["mcnemar_p"],
                "bounds": _bounds(runs_dir, compare, test.bounds) if test.bounds else None,
            }
        )
    for key, bound in (("p_holm", None), ("p_holm_lower", "p_lower"), ("p_holm_upper", "p_upper")):
        p_values = [r["bounds"][bound] if bound and r["bounds"] else r["p"] for r in rows]
        for row, adjusted in zip(rows, holm_adjust(p_values), strict=True):
            row[key] = adjusted
    for row in rows:
        row["significant"] = row["p_holm"] < family.alpha
        worst = max(row["p_holm"], row["p_holm_lower"], row["p_holm_upper"])
        row["significant_all_bounds"] = worst < family.alpha
    return {"family": family.name, "alpha": family.alpha, "tests": rows}
