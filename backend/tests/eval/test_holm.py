import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.eval.holm import Family, FamilyTest, holm_adjust, holm_table, load_family


def test_holm_adjust_matches_a_hand_worked_example() -> None:
    # Sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> kept monotone.
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm_adjust([0.5, 0.6]) == [1.0, 1.0]  # capped at 1
    assert holm_adjust([0.2]) == [0.2]
    assert holm_adjust([]) == []


def _write_compare(runs: Path, run_id: str, *, answers: dict | None, retrieval: dict | None):
    folder = runs / "compare"
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": run_id, "split": "dev", "a": "base", "b": "cand"}
    payload |= {"answers": answers, "retrieval": retrieval}
    (folder / f"{run_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def _entry(p: float) -> dict:
    return {"diff": 0.1, "diff_ci95": [0.05, 0.15], "mcnemar_p": p, "only_a": 1, "only_b": 9}


def test_holm_table_reads_each_claim_from_its_compare_artifact(tmp_path: Path) -> None:
    _write_compare(tmp_path, "compare-20260101T000000Z", answers=_entry(0.01), retrieval=None)
    _write_compare(
        tmp_path,
        "compare-20260101T000001Z",
        answers=None,
        retrieval={"doc_complete@10": _entry(0.03), "doc_recall@10": {"diff": 0.1}},
    )
    family = Family(
        name="f",
        test=[
            FamilyTest(
                label="answers", compare="compare-20260101T000000Z", metric="answer_correct"
            ),
            FamilyTest(label="docs", compare="compare-20260101T000001Z", metric="doc_complete@10"),
        ],
    )
    table = holm_table(tmp_path, family)
    assert [r["p_holm"] for r in table["tests"]] == pytest.approx([0.02, 0.03])
    assert [r["significant"] for r in table["tests"]] == [True, True]
    assert table["tests"][1]["a"] == "base" and table["alpha"] == 0.05

    for metric, message in [("doc_recall@10", "no McNemar test"), ("answer_correct", "no McNemar")]:
        bad = family.model_copy(
            update={
                "test": [FamilyTest(label="x", compare="compare-20260101T000001Z", metric=metric)]
            }
        )
        with pytest.raises(ValueError, match=message):
            holm_table(tmp_path, bad)
    missing = family.model_copy(
        update={"test": [FamilyTest(label="x", compare="compare-20260101T000009Z", metric="m")]}
    )
    with pytest.raises(FileNotFoundError, match="hoptrace compare"):
        holm_table(tmp_path, missing)


def test_family_files_are_strict(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Family(name="f", test=[])
    with pytest.raises(ValidationError):
        FamilyTest(label="x", compare="dense-20260101T000000Z", metric="m")
    for path in sorted((REPO_ROOT / "configs" / "families").glob("*.toml")):
        assert load_family(path).name == path.stem


def _write_manifest(runs: Path, run_id: str, judged_from: str | None = None) -> None:
    folder = runs / "eval" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": run_id} | ({"judged_from": judged_from} if judged_from else {})
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_answer_claims_on_judged_runs_carry_both_bounds(tmp_path: Path) -> None:
    judged = "compare-20260101T000000Z"
    bounds = "compare-20260101T000001Z"
    _write_compare(
        tmp_path, judged, answers=_entry(0.02), retrieval={"doc_complete@10": _entry(0.001)}
    )
    payload = json.loads((tmp_path / "compare" / f"{judged}.json").read_text(encoding="utf-8"))
    payload |= {"a": "base-judged", "b": "cand-judged"}
    (tmp_path / "compare" / f"{judged}.json").write_text(json.dumps(payload), encoding="utf-8")
    _write_compare(tmp_path, bounds, answers=_entry(0.06), retrieval=None)
    payload = json.loads((tmp_path / "compare" / f"{bounds}.json").read_text(encoding="utf-8"))
    payload["answers_upper"] = _entry(0.001) | {"diff": 0.2}
    (tmp_path / "compare" / f"{bounds}.json").write_text(json.dumps(payload), encoding="utf-8")
    _write_manifest(tmp_path, "base-judged", judged_from="base")
    _write_manifest(tmp_path, "cand-judged", judged_from="cand")

    family = Family(
        name="f",
        test=[
            FamilyTest(label="answers", compare=judged, metric="answer_correct", bounds=bounds),
            FamilyTest(label="docs", compare=judged, metric="doc_complete@10"),
        ],
    )
    answers, docs = holm_table(tmp_path, family)["tests"]
    assert answers["bounds"] == {
        "compare": bounds,
        "diff_lower": 0.1,
        "p_lower": 0.06,
        "diff_upper": 0.2,
        "p_upper": 0.001,
    }
    # Step-down over (answers, docs 0.001): the larger p is multiplied by 1.
    assert answers["p_holm"] == pytest.approx(0.02)
    assert answers["p_holm_lower"] == pytest.approx(0.06)  # not significant at 0.05
    assert answers["p_holm_upper"] == pytest.approx(0.002)
    assert answers["significant"] and not answers["significant_all_bounds"]
    assert docs["bounds"] is None and docs["significant_all_bounds"]
    assert docs["p_holm_lower"] == docs["p_holm_upper"] == pytest.approx(0.002)

    # Bounds must compare the parents of the judged runs, and need the upper bound.
    _write_manifest(tmp_path, "cand-judged", judged_from="other")
    with pytest.raises(ValueError, match="parent runs"):
        holm_table(tmp_path, family)
    _write_manifest(tmp_path, "cand-judged", judged_from="cand")
    halved = tmp_path / "compare" / f"{bounds}.json"
    halved.write_text(json.dumps(payload | {"half": "held-out"}), encoding="utf-8")
    with pytest.raises(ValueError, match="covers other queries"):
        holm_table(tmp_path, family)
    del payload["answers_upper"]
    (tmp_path / "compare" / f"{bounds}.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="no upper bound"):
        holm_table(tmp_path, family)
    with pytest.raises(ValidationError, match="bounds apply to answer_correct only"):
        FamilyTest(label="x", compare=judged, metric="doc_complete@10", bounds=bounds)
