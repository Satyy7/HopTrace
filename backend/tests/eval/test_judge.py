import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from app.data.multihop import load_dataset
from app.eval.judge import (
    ANSWER_RUBRIC,
    JUDGE_CORRECT_V1,
    JUDGE_CORRECT_V2,
    JUDGE_PROMPTS,
    Item,
    Judge,
    Judgment,
    agreement,
    calibration,
    cohen_kappa,
    collect_answers,
    judge_all,
    parse_judgment,
    stratified_sample,
)
from app.gateway.budget import Category
from app.gateway.client import CallResult
from app.gateway.models import JUDGE


def test_judge_prompt_hash_is_pinned() -> None:
    # Runs record this hash; change the text by adding a new version instead.
    assert {name: p.sha256() for name, p in JUDGE_PROMPTS.items()} == {
        "judge-correct-v1": "4af6f0e72c7f2abd912981c71dd55757cefbac98b5618ddeeb3b99b48eef9a85",
        "judge-correct-v2": "dda3fd53fac06d0af7884e89567211bffc76a80585168444c56ab82e95904384",
    }


def test_judge_v2_carries_the_labelers_rubric_word_for_word() -> None:
    assert ANSWER_RUBRIC in JUDGE_CORRECT_V2.system
    assert "A bare Yes or No picks no option" in ANSWER_RUBRIC


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"correct": true, "reason": "same company"}', Judgment(True, "same company")),
        (
            '```json\n{"correct": false, "reason": "other person"}\n```',
            Judgment(False, "other person"),
        ),
        ('{"correct": "yes"}', None),
        ("The answer is correct.", None),
        ('{"correct": true,', None),
        ('{"correct": true,}', None),
    ],
)
def test_parse_judgment(reply: str, expected: Judgment | None) -> None:
    judgment = parse_judgment(reply)
    if expected is None:
        assert judgment.correct is None and judgment.reason.startswith("unreadable reply")
    else:
        assert judgment == expected


def test_cohen_kappa_and_agreement() -> None:
    truth, judged = [True, True, False, False], [True, False, False, False]
    assert cohen_kappa(truth, judged) == pytest.approx(0.5)  # p_o 0.75, p_e 0.5
    assert cohen_kappa([True, True], [True, True]) == 1.0
    result = agreement(truth, judged, n_resamples=200)
    assert result["n"] == 4 and result["agreement"] == 0.75
    low, high = result["kappa_ci95"]
    assert low <= result["kappa"] <= high
    assert result["confusion"] == {
        "truth_correct_judged_correct": 1,
        "truth_correct_judged_wrong": 1,
        "truth_wrong_judged_correct": 0,
        "truth_wrong_judged_wrong": 2,
    }
    with pytest.raises(ValueError, match="same, non-empty"):
        agreement([True], [True, False])


def _item(n: int, kind: str = "comparison_query", prediction: str = "A") -> Item:
    return Item(f"q-{n:03d}", kind, f"Question {n}?", "A", prediction)


def test_calibration_counts_an_unreadable_reply_as_a_disagreement() -> None:
    labeled = [(_item(1), True), (_item(2), False), (_item(3), True), (_item(4), False)]
    judged = {
        _item(1).key: Judgment(True, "same"),
        _item(2).key: Judgment(False, "different"),
        _item(3).key: Judgment(None, "unreadable reply: ?"),
        _item(4).key: Judgment(False, "different"),
    }
    result = calibration(labeled, judged)
    assert result["agreement"] == 0.75 and result["unreadable"] == 1
    assert not result["passed"]  # kappa 0.5 < 0.8
    [miss] = result["disagreements"]
    assert miss["qid"] == "q-003" and miss["truth"] is True and miss["judge"] is None


def test_stratified_sample_is_seeded_and_spread_over_cells() -> None:
    items = [_item(n, "comparison_query") for n in range(10)] + [_item(10, "null_query")]
    first = stratified_sample(items, 4, cell=lambda i: i.question_type)
    assert first == stratified_sample(reversed(items), 4, cell=lambda i: i.question_type)
    kinds = [i.question_type for i in first]
    assert kinds.count("comparison_query") == 2 and kinds.count("null_query") == 1


class _Gateway:
    def __init__(self) -> None:
        self.calls: list[tuple[Category, dict[str, Any]]] = []

    async def chat(self, category: Category, body: dict[str, Any]) -> CallResult:
        self.calls.append((category, body))
        reply = '{"correct": true, "reason": "same entity"}'
        return CallResult({"choices": [{"message": {"content": reply}}]}, 9e-5, False, 1.0)


def test_judge_asks_the_judge_model_under_the_judge_budget() -> None:
    gateway = _Gateway()
    judge = Judge(gateway, JUDGE_CORRECT_V1)  # type: ignore[arg-type]
    items = [_item(1, prediction="A Inc."), _item(2, prediction="B")]
    judged, cost = asyncio.run(judge_all(judge, items))
    assert judged[items[0].key] == Judgment(True, "same entity") and cost == pytest.approx(18e-5)
    category, body = gateway.calls[0]
    assert category is Category.JUDGE and body["model"] == JUDGE.model
    assert body["temperature"] == 0.0 and body["reasoning"] == {"effort": "none"}
    assert body["messages"][1]["content"] == (
        "Question: Question 1?\nReference answer: A\nCandidate answer: A Inc."
    )


def _write_run(eval_dir: Path, name: str, split: str, rows: list[dict[str, Any]]) -> None:
    run = eval_dir / name
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"split": split}), encoding="utf-8")
    (run / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def _row(qid: str, kind: str, answer: str | None, verdict: str | None) -> dict[str, Any]:
    score = {"verdict": verdict, "decided_by": "rule", "reason": ""} if verdict else None
    return {"qid": qid, "question_type": kind, "answer": answer, "answer_score": score}


def test_collect_answers_skips_the_test_split_and_dedupes(toy_raw: Path, tmp_path: Path) -> None:
    queries = {q.qid: q for q in load_dataset(toy_raw).queries}
    first, second = list(queries.values())[:2]
    kind = str(first.question_type)
    eval_dir = tmp_path / "eval"
    _write_run(
        eval_dir,
        "rag-a",
        "dev",
        [_row(first.qid, kind, "Maybe X", "judge"), _row(second.qid, kind, "Y", "correct")],
    )
    _write_run(eval_dir, "rag-b", "pilot", [_row(first.qid, kind, "Maybe X", "judge")])
    _write_run(eval_dir, "rag-test", "test", [_row(first.qid, kind, "LEAK", "judge")])
    _write_run(eval_dir, "retrieval-only", "dev", [_row(first.qid, kind, None, None)])
    pool = collect_answers(eval_dir, queries)
    assert pool.runs == ("rag-a", "rag-b")
    assert list(pool.pending) == [(first.qid, "Maybe X")]
    assert pool.pending[(first.qid, "Maybe X")].gold == first.answer
    assert pool.decided[(second.qid, "Y")][1] is True
