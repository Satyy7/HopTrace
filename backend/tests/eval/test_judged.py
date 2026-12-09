import json
from pathlib import Path
from typing import Any

import pytest

from app.data.multihop import load_dataset
from app.eval.judge import JUDGE_CORRECT_V3, PRECHECK_RULE, Judgment, collect_answers
from app.eval.judged import (
    JudgeMismatchError,
    judge_info,
    judged_rows,
    pending_items,
    write_judged_run,
)


def _calibration(run_id: str = "judge-calibrate-1", **judge: Any) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "judge": {
            "model": "m",
            "prompt": JUDGE_CORRECT_V3.name,
            "prompt_sha256": JUDGE_CORRECT_V3.sha256(),
            "precheck": PRECHECK_RULE,
        }
        | judge,
        "hand_label_set": "holdout",
        "rule_decided": {"kappa": 0.98},
        "hand_labels": {"kappa": 0.5},
        "passed": False,
    }


def test_judge_info_cites_every_calibration_with_its_kappas() -> None:
    info = judge_info([_calibration(), _calibration("judge-calibrate-2")], "m")
    assert info["prompt"] == "judge-correct-v3" and info["precheck"] == PRECHECK_RULE
    assert info["calibrations"][0] == {
        "run_id": "judge-calibrate-1",
        "hand_label_set": "holdout",
        "rule_decided_kappa": 0.98,
        "hand_labels_kappa": 0.5,
        "passed": False,
    }
    assert len(info["calibrations"]) == 2


@pytest.mark.parametrize(
    ("calibrations", "message"),
    [
        ([], "at least one"),
        ([_calibration(), _calibration("judge-calibrate-2", model="other")], "another judge"),
        ([_calibration(prompt_sha256="0" * 64)], "changed since it was calibrated"),
        ([_calibration(precheck="old rule")], "pre-check rule or the judge model"),
        ([_calibration(model="other")], "pre-check rule or the judge model"),
    ],
)
def test_judge_info_refuses_a_judge_that_is_not_the_calibrated_one(
    calibrations: list[dict[str, Any]], message: str
) -> None:
    with pytest.raises(JudgeMismatchError, match=message):
        judge_info(calibrations, "m")


def test_judged_rows_settle_only_the_pending_answers(toy_raw: Path) -> None:
    queries = {q.qid: q for q in load_dataset(toy_raw).queries}
    a, b, c = list(queries)[:3]
    pending = {"verdict": "judge", "decided_by": None, "reason": "wording differs from gold"}
    rows = [
        {"qid": a, "question_type": "inference_query", "answer": "X", "answer_score": pending},
        {"qid": b, "question_type": "inference_query", "answer": "Y", "answer_score": pending},
        {"qid": c, "question_type": "inference_query", "answer": "Z", "answer_score": pending},
        {"qid": a, "question_type": "inference_query", "answer": "W", "answer_score": None},
    ]
    items = pending_items(rows, queries)
    assert [i.prediction for i in items] == ["X", "Y", "Z"]
    assert items[0].question == queries[a].query and items[0].gold == queries[a].answer
    judged = {
        items[0].key: Judgment(True, "same"),
        items[1].key: Judgment(None, "unreadable reply: ?"),
    }
    out, still_pending = judged_rows(rows, queries, judged)
    assert still_pending == 2  # an unreadable reply and an answer never judged
    assert out[0]["answer_score"] == {
        "verdict": "correct",
        "decided_by": "judge",
        "reason": "wording differs from gold; judge: same",
    }
    assert out[1:] == rows[1:] and rows[0]["answer_score"] is pending


def test_a_judged_run_is_a_new_run_linked_to_its_parent(toy_raw: Path, tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    parent_dir = runs_dir / "eval" / "rag-x-1"
    parent_dir.mkdir(parents=True)
    parent = {"run_id": "rag-x-1", "split": "dev", "config": {"name": "rag-x", "k": 1}}
    (parent_dir / "manifest.json").write_text(json.dumps(parent), encoding="utf-8")
    row = {"qid": "q", "question_type": "inference_query", "answer": "A"}
    (parent_dir / "results.jsonl").write_text(
        json.dumps(row | {"answer_score": {"verdict": "judge"}}) + "\n", encoding="utf-8"
    )
    judged_row = row | {"answer_score": {"verdict": "wrong", "decided_by": "judge"}}

    run_id, run_dir = write_judged_run(runs_dir, parent, [judged_row], {"prompt": "p"}, "apply-1")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert run_id.startswith("rag-x-judged-") and manifest["run_id"] == run_id
    assert manifest["config"] == {"name": "rag-x-judged", "k": 1}
    assert manifest["judged_from"] == "rag-x-1" and manifest["judge_apply_run"] == "apply-1"
    assert manifest["judge"] == {"prompt": "p"} and "judged_at" in manifest
    assert (run_dir / "results.jsonl").read_bytes() == (json.dumps(judged_row) + "\n").encode()
    assert parent_dir.joinpath("manifest.json").read_text(encoding="utf-8") == json.dumps(parent)

    # The calibration pool reads the parent's rule verdicts, never the judged copy.
    query = next(iter(load_dataset(toy_raw).queries))
    pool = collect_answers(runs_dir / "eval", {"q": query})
    assert pool.runs == ("rag-x-1",) and len(pool.pending) == 1
