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
