"""Hand labels for judge calibration: is a pending answer the same as the reference.

A fixed, seeded sample of the answers the rules leave open, spread over question types,
is shown one at a time; each label is appended to a JSONL file at once, so a session can
stop and continue later. Each row keeps the question, reference and prediction it labels.
"""

import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from app.eval.judge import AnswerPool, Item, stratified_sample

LABEL_COUNT = 50


def label_sample(pool: AnswerPool, count: int = LABEL_COUNT) -> list[Item]:
    """About ``count`` pending answers, spread evenly over question types (seeded)."""
    return stratified_sample(pool.pending.values(), count, cell=lambda i: i.question_type)


def load_labels(path: Path) -> list[tuple[Item, bool]]:
    """Labeled items in file order (empty if the file does not exist yet)."""
    if not path.exists():
        return []
    labeled = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            item = Item(
                row["qid"], row["question_type"], row["question"], row["gold"], row["prediction"]
            )
            labeled.append((item, bool(row["correct"])))
    return labeled


def label_items(
    items: Iterable[Item],
    path: Path,
    ask: Callable[[str], str] | None = None,
    show: Callable[[str], None] = print,
) -> int:
    """Ask for a label on each unlabeled item; append it to ``path``. Return how many.

    Answers: ``y`` (same as the reference), ``n`` (not the same), ``s`` (skip), ``q`` (stop).
    ``ask`` defaults to ``input``.
    """
    ask = ask or input
    done = {item.key for item, _ in load_labels(path)}
    todo = [item for item in items if item.key not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    labeled = 0
    for n, item in enumerate(todo, start=1):
        show(
            f"\n[{n}/{len(todo)}] {item.question_type}  {item.qid}\n"
            f"Question:  {item.question}\nReference: {item.gold}\nCandidate: {item.prediction}"
        )
        while (answer := ask("Same answer as the reference? [y/n/s/q] ").strip().lower()) not in {
            "y",
            "n",
            "s",
            "q",
        }:
            show("type y, n, s or q")
        if answer == "q":
            break
        if answer == "s":
            continue
        row = {
            "qid": item.qid,
            "question_type": item.question_type,
            "question": item.question,
            "gold": item.gold,
            "prediction": item.prediction,
            "correct": answer == "y",
            "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        labeled += 1
    return labeled
