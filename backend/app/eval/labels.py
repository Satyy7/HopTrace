"""Hand labels for judge calibration: is a pending answer the same as the reference.

Two fixed, seeded samples of the answers the rules leave open, each spread over question
types: ``tune`` (used while the judge prompt is written) and ``holdout`` (disjoint from it,
scored only with a frozen prompt). Labelers follow ``ANSWER_RUBRIC``, the rules the judge
gets. Answers are shown one at a time without the judge's verdict; each label is appended to
a JSONL file at once, so a session can stop and continue later. Each row keeps the
question, reference and prediction it labels, and the hash of the rubric it followed.
"""

import hashlib
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from app.eval.judge import ANSWER_RUBRIC, AnswerPool, Item, stratified_sample

LABEL_COUNT = 50
LabelSet = Literal["tune", "holdout"]
LABEL_SETS: tuple[LabelSet, ...] = ("tune", "holdout")
RUBRIC_SHA256 = hashlib.sha256(ANSWER_RUBRIC.encode("utf-8")).hexdigest()
_ASK = "Same answer as the reference? [y/n/s/r/q] "


def _question_type(item: Item) -> str:
    return item.question_type


def label_sample(
    pool: AnswerPool, label_set: LabelSet = "tune", count: int = LABEL_COUNT
) -> list[Item]:
    """About ``count`` pending answers of one label set, spread over question types (seeded).

    The ``holdout`` set is drawn from the pending answers outside the default ``tune`` set.
    """
    size = count if label_set == "tune" else LABEL_COUNT
    tune = stratified_sample(pool.pending.values(), size, cell=_question_type)
    if label_set == "tune":
        return tune
    taken = {item.key for item in tune}
    rest = [item for item in pool.pending.values() if item.key not in taken]
    return stratified_sample(rest, count, cell=_question_type, seed=1)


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

    The rubric is shown first. Answers: ``y`` (same as the reference), ``n`` (not the
    same), ``s`` (skip), ``r`` (show the rubric again), ``q`` (stop). ``ask`` defaults to
    ``input``.
    """
    ask = ask or input
    done = {item.key for item, _ in load_labels(path)}
    todo = [item for item in items if item.key not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    rubric = f"Rules (the judge gets the same):\n{ANSWER_RUBRIC}"
    if todo:
        show(rubric)
    labeled = 0
    for n, item in enumerate(todo, start=1):
        show(
            f"\n[{n}/{len(todo)}] {item.question_type}  {item.qid}\n"
            f"Question:  {item.question}\nReference: {item.gold}\nCandidate: {item.prediction}"
        )
        while (answer := ask(_ASK).strip().lower()) not in {"y", "n", "s", "q"}:
            show(rubric if answer == "r" else "type y, n, s, r or q")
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
            "rubric_sha256": RUBRIC_SHA256,
            "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        labeled += 1
    return labeled
