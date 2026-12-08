import json
from collections.abc import Iterator
from pathlib import Path

from app.eval.judge import AnswerPool, Item
from app.eval.labels import label_items, label_sample, load_labels


def _item(n: int, kind: str = "comparison_query") -> Item:
    return Item(f"q-{n:03d}", kind, f"Question {n}?", "Gold", f"Prediction {n}")


def _answers(*replies: str) -> tuple[list[str], object]:
    prompts: list[str] = []
    queue: Iterator[str] = iter(replies)

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return next(queue)

    return prompts, ask


def test_labels_are_saved_one_by_one_and_a_session_continues(tmp_path: Path) -> None:
    path = tmp_path / "labels" / "judge-labels.jsonl"
    items = [_item(n) for n in range(4)]
    shown: list[str] = []
    prompts, ask = _answers("y", "maybe", "n", "s", "q")
    assert label_items(items, path, ask=ask, show=shown.append) == 2  # type: ignore[arg-type]
    assert len(prompts) == 5 and "type y, n, s or q" in shown
    assert "Candidate: Prediction 0" in shown[0]
    assert [(i.qid, label) for i, label in load_labels(path)] == [("q-000", True), ("q-001", False)]
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert row["question"] == "Question 0?" and row["gold"] == "Gold" and "labeled_at" in row

    # A second session starts after the labeled items: the skipped one comes first.
    shown.clear()
    _, ask = _answers("n", "y")
    assert label_items(items, path, ask=ask, show=shown.append) == 2  # type: ignore[arg-type]
    assert shown[0].startswith("\n[1/2]") and "Prediction 2" in shown[0]
    assert len(load_labels(path)) == 4


def test_label_sample_spreads_over_question_types() -> None:
    pending = {i.key: i for i in [_item(n) for n in range(6)] + [_item(9, "null_query")]}
    sample = label_sample(AnswerPool(pending, {}, ()), count=4)
    kinds = [i.question_type for i in sample]
    assert kinds.count("comparison_query") == 2 and kinds.count("null_query") == 1
    assert load_labels(Path("does-not-exist.jsonl")) == []
