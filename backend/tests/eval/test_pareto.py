import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.eval.pareto import ParetoConfig, ParetoInputError, System, load_pareto, pareto_table
from app.eval.pareto_chart import render_markdown, render_svg

QIDS = [f"q-{i}" for i in range(4)]


def _write(
    runs: Path, name: str, verdicts: list[str], cost: float, manifest: dict[str, Any] | None = None
) -> System:
    """A parent run with ``verdicts`` and its judged copy, where the judge rejects open answers."""
    shared = {"split": "dev", "split_sha256": "s", "dataset_sha256": {}, "status": "complete"}
    shared |= {"cost_basis": "replay", "query_embeddings": {"cost_usd": 0.004}}
    judged = [v if v != "judge" else "wrong" for v in verdicts]
    for run_id, values, extra in (
        (f"{name}-1", verdicts, {}),
        (f"{name}-judged-1", judged, {"judged_from": f"{name}-1"}),
    ):
        run_dir = runs / "eval" / run_id
        run_dir.mkdir(parents=True)
        payload = {"run_id": run_id, **shared, **extra, **(manifest or {})}
        (run_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
        rows = [
            {"qid": qid, "cost_usd": cost, "answer_score": {"verdict": v}}
            for qid, v in zip(QIDS, values, strict=False)
        ]
        (run_dir / "results.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    return System(run=f"{name}-judged-1", label=name.title())


def _config(*systems: System, **changes: Any) -> ParetoConfig:
    fields = {"name": "toy", "cost_range": (0.5, 10), "accuracy_range": (0, 1), "system": systems}
    return ParetoConfig(**(fields | changes))


def test_frontier_costs_and_bounds_match_a_hand_worked_example(tmp_path: Path) -> None:
    config = _config(
        _write(tmp_path, "best", ["correct"] * 4, 0.006),
        _write(tmp_path, "cheap", ["correct", "correct", "judge", "wrong"], 0.001),
        _write(tmp_path, "worse", ["correct", "wrong", "wrong", "wrong"], 0.002),
        _write(tmp_path, "tied", ["correct", "correct", "wrong", "wrong"], 0.001),
    )
    table = pareto_table(tmp_path, config)
    assert (table["split"], table["half"], table["queries"]) == ("dev", None, 4)
    rows = {r["label"]: r for r in table["systems"]}
    assert [r["label"] for r in table["systems"]] == ["Cheap", "Tied", "Worse", "Best"]
    # $0.001 a query plus a quarter of the $0.004 query-embedding batch.
    assert rows["Cheap"]["cost_per_1k_usd"] == pytest.approx(2.0)
    assert rows["Cheap"]["accuracy"] == 0.5 and rows["Cheap"]["accuracy_bounds"] == [0.5, 0.75]
    assert rows["Cheap"]["parent"] == "cheap-1"
    # An exact tie dominates neither; the worse system costs more and scores lower.
    assert {k: r["frontier"] for k, r in rows.items()} == {
        "Cheap": True,
        "Tied": True,
        "Worse": False,
        "Best": True,
    }


def test_a_subset_is_scored_alone_but_shares_the_whole_embedding_batch(tmp_path: Path) -> None:
    a = _write(tmp_path, "a", ["correct", "wrong", "wrong", "wrong"], 0.001)
    b = _write(tmp_path, "b", ["wrong"] * 4, 0.001, {"query_embeddings": None})
    table = pareto_table(tmp_path, _config(a, b), {"q-0", "q-1"})
    rows = {r["label"]: r for r in table["systems"]}
    assert table["queries"] == 2 and rows["A"]["accuracy"] == 0.5
    assert rows["A"]["cost_per_1k_usd"] == pytest.approx(2.0)
    assert rows["B"]["cost_per_1k_usd"] == pytest.approx(1.0)  # local embedder
    with pytest.raises(ParetoInputError, match="no queries in the chosen half"):
        pareto_table(tmp_path, _config(a, b), {"q-9"})


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ({"status": "partial"}, "not a judged copy of a complete run"),
        ({"cost_basis": None}, "does not state list prices"),
        ({"query_embeddings": {"preflight": {}}}, "does not record its query-embedding cost"),
        ({"split_sha256": "t"}, "covers other queries"),
    ],
)
def test_runs_that_cannot_share_the_axes_are_refused(
    tmp_path: Path, manifest: dict[str, Any], message: str
) -> None:
    good = _write(tmp_path, "good", ["correct"] * 4, 0.001)
    bad = _write(tmp_path, "bad", ["correct"] * 4, 0.001, manifest)
    with pytest.raises(ParetoInputError, match=message):
        pareto_table(tmp_path, _config(good, bad))


def test_unjudged_runs_and_other_queries_are_refused(tmp_path: Path) -> None:
    good = _write(tmp_path, "good", ["correct"] * 4, 0.001)
    short = _write(tmp_path, "short", ["correct"] * 3, 0.001)
    with pytest.raises(ParetoInputError, match="covers other queries"):
        pareto_table(tmp_path, _config(good, short))
    with pytest.raises(ParetoInputError, match="not a judged copy"):
        pareto_table(tmp_path, _config(good, System(run="short-1", label="Parent")))


def test_config_is_strict() -> None:
    a, b = System(run="a", label="A"), System(run="b", label="B")
    with pytest.raises(ValidationError, match="low to high"):
        _config(a, b, cost_range=(2, 1))
    with pytest.raises(ValidationError, match="share a run or a label"):
        _config(a, System(run="b", label="A"))


def test_chart_and_table_show_every_system(tmp_path: Path) -> None:
    far = _write(tmp_path, "far", ["wrong"] * 4, 0.02)
    config = _config(
        _write(tmp_path, "r&d", ["correct"] * 4, 0.006),
        _write(tmp_path, "cheap", ["correct", "correct", "judge", "wrong"], 0.001),
        _write(tmp_path, "worse", ["correct", "wrong", "wrong", "wrong"], 0.002).model_copy(
            update={"offset": (-5, 40)}
        ),
        far,
        notes=["Leads are small."],
        half="held-out",
    )
    table = pareto_table(tmp_path, config)
    svg = render_svg(config, table, "pareto-1")
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    texts = [t.text for t in root.iter(f"{ns}text")]
    assert {"R&D", "Cheap", "Worse", "Leads are small."} <= set(texts)
    assert "Outside the plotted range: Far, 0.0% at $21.0000." in texts and "Far" not in texts
    assert any("held-out half, n=4" in t for t in texts)
    marks = [c for c in root.iter(f"{ns}circle") if "ring" in c.get("class", "")]
    assert [c.get("class").split()[0] for c in marks] == ["other", "frontier", "frontier"]
    assert svg.count('class="leader"') == 1 and svg.count('class="whisker"') == 2
    assert "pareto-1" in root.find(f"{ns}desc").text

    markdown = render_markdown(config, table, "pareto-1")
    assert all(f"| {label} |" in markdown for label in ("R&D", "Cheap", "Worse", "Far"))
    assert "| Cheap | yes | $2.0000 | 0.500 [" in markdown and "0.500-0.750" in markdown
    assert markdown.endswith("Leads are small.\n")


def test_a_chart_without_a_frontier_system_in_range_still_renders(tmp_path: Path) -> None:
    good = _write(tmp_path, "good", ["correct"] * 4, 0.001)
    bad = _write(tmp_path, "bad", ["correct", "wrong", "wrong", "wrong"], 0.005)
    config = _config(good, bad, cost_range=(4, 8))
    svg = render_svg(config, pareto_table(tmp_path, config), "pareto-1")
    assert 'class="step"' not in svg and "Outside the plotted range: Good" in svg


def test_the_committed_pareto_file_parses() -> None:
    config = load_pareto(REPO_ROOT / "configs" / "pareto" / "dev-held-out.toml")
    assert config.half == "held-out" and len(config.system) == 13
