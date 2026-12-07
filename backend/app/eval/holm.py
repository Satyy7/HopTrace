"""Holm-Bonferroni correction over a declared family of paired comparisons.

Every configuration change was tested against its baseline with an exact McNemar test.
Reported one by one, some of those p-values fall under 0.05 by chance; Holm's step-down
procedure controls the family-wise error rate across all of them. The family is declared
in a TOML file (one ``[[test]]`` per claim: a compare artifact and one binary metric), so
the set of tests is fixed in the repository rather than picked after seeing the results.
"""

import json
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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


def holm_table(runs_dir: Path, family: Family) -> dict[str, Any]:
    """Read each test's compare artifact and add Holm-adjusted p-values."""
    rows = []
    for test in family.test:
        path = runs_dir / "compare" / f"{test.compare}.json"
        if not path.is_file():
            raise FileNotFoundError(f"no compare artifact {path}; run `hoptrace compare` first")
        compare = json.loads(path.read_text("utf-8"))
        entry = _entry(compare, test.metric)
        rows.append(
            {
                "label": test.label,
                "compare": test.compare,
                "split": compare["split"],
                "a": compare["a"],
                "b": compare["b"],
                "metric": test.metric,
                "diff": entry["diff"],
                "diff_ci95": entry["diff_ci95"],
                "p": entry["mcnemar_p"],
            }
        )
    for row, adjusted in zip(rows, holm_adjust([r["p"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
        row["significant"] = adjusted < family.alpha
    return {"family": family.name, "alpha": family.alpha, "tests": rows}
