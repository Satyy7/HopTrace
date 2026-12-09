import json
from collections.abc import Iterator
from pathlib import Path

from app.eval.judge import AnswerPool, Item
from app.eval.labels import RUBRIC_SHA256, label_items, label_sample, load_labels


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
    path = tmp_path / "labels" / "judge-labels-tune.jsonl"
    items = [_item(n) for n in range(4)]
    shown: list[str] = []
    prompts, ask = _answers("y", "maybe", "r", "n", "s", "q")
    assert label_items(items, path, ask=ask, show=shown.append) == 2  # type: ignore[arg-type]
    assert len(prompts) == 6 and "type y, n, s, r or q" in shown
    rubric = shown[0]
    assert rubric.startswith("Rules (the judge gets the same):") and shown.count(rubric) == 2
    assert "Candidate: Prediction 0" in shown[1]
    assert [(i.qid, label) for i, label in load_labels(path)] == [("q-000", True), ("q-001", False)]
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert row["question"] == "Question 0?" and row["gold"] == "Gold" and "labeled_at" in row
    assert row["rubric_sha256"] == RUBRIC_SHA256

    # A second session starts after the labeled items: the skipped one comes first.
    shown.clear()
    _, ask = _answers("n", "y")
    assert label_items(items, path, ask=ask, show=shown.append) == 2  # type: ignore[arg-type]
    assert shown[1].startswith("\n[1/2]") and "Prediction 2" in shown[1]
    assert len(load_labels(path)) == 4

    # Nothing left to label: no rubric, no questions.
    shown.clear()
    assert label_items(items, path, ask=ask, show=shown.append) == 0  # type: ignore[arg-type]
    assert shown == []


def test_a_recheck_asks_again_and_the_latest_label_counts(tmp_path: Path) -> None:
    path = tmp_path / "judge-labels-tune.jsonl"
    items = [_item(n) for n in range(3)]
    _, ask = _answers("y", "y", "n")
    label_items(items, path, ask=ask, show=lambda _: None)  # type: ignore[arg-type]

    shown: list[str] = []
    _, ask = _answers("n", "q")
    assert label_items(items[:2], path, ask=ask, show=shown.append, recheck_of="run-1") == 1  # type: ignore[arg-type]
    assert "Candidate: Prediction 0" in shown[1]
    assert [label for _, label in load_labels(path)] == [False, True, False]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and rows[-1]["recheck_of"] == "run-1" and "recheck_of" not in rows[0]

    # Continuing the re-check asks only about the item not yet re-checked for that run.
    shown.clear()
    _, ask = _answers("n")
    assert label_items(items[:2], path, ask=ask, show=shown.append, recheck_of="run-1") == 1  # type: ignore[arg-type]
    assert shown[1].startswith("\n[1/1]") and "Prediction 1" in shown[1]
    assert [label for _, label in load_labels(path)] == [False, False, False]


def test_label_sample_spreads_over_question_types() -> None:
    pending = {i.key: i for i in [_item(n) for n in range(6)] + [_item(9, "null_query")]}
    sample = label_sample(AnswerPool(pending, {}, ()), count=4)
    kinds = [i.question_type for i in sample]
    assert kinds.count("comparison_query") == 2 and kinds.count("null_query") == 1
    assert load_labels(Path("does-not-exist.jsonl")) == []


def test_holdout_set_is_disjoint_from_the_tune_set() -> None:
    items = [_item(n) for n in range(60)] + [_item(n, "null_query") for n in range(100, 160)]
    pool = AnswerPool({i.key: i for i in items}, {}, ())
    tune = {i.key for i in label_sample(pool, "tune")}
    holdout = label_sample(pool, "holdout", count=20)
    assert len(tune) == 50 and len(holdout) == 20 and not tune & {i.key for i in holdout}
    assert holdout == label_sample(pool, "holdout", count=20)  # seeded: the same each session
