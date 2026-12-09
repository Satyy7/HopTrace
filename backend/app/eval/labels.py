"""Hand labels for judge calibration: is a pending answer the same as the reference.

Two fixed, seeded samples of the answers the rules leave open, each spread over question
types: ``tune`` (used while the judge prompt is written) and ``holdout`` (disjoint from it,
scored only with a frozen prompt). Labelers follow ``ANSWER_RUBRIC``, the rules the judge
gets. Answers are shown one at a time without the judge's verdict; each label is appended to
a JSONL file at once, so a session can stop and continue later. Each row keeps the
question, reference and prediction it labels, and the hash of the rubric it followed.

A re-check asks again, blind, about chosen items (the disagreements of a calibration run).
The new label is appended with the run it re-checks; the latest label of an item counts,
and the file keeps every earlier one.
"""

import hashlib
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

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


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_labels(path: Path) -> list[tuple[Item, bool]]:
    """Labeled items in first-label order, each with its latest label (empty if no file)."""
    latest: dict[tuple[str, str], tuple[Item, bool]] = {}
    for row in _rows(path):
        item = Item(
            row["qid"], row["question_type"], row["question"], row["gold"], row["prediction"]
        )
        latest[item.key] = (item, bool(row["correct"]))
    return list(latest.values())


def label_items(
    items: Iterable[Item],
    path: Path,
    ask: Callable[[str], str] | None = None,
    show: Callable[[str], None] = print,
    recheck_of: str | None = None,
) -> int:
    """Ask for a label on each unlabeled item; append it to ``path``. Return how many.

    With ``recheck_of`` (a calibration run id), ask about each item not yet re-checked for
    that run, labeled before or not. The rubric is shown first. Answers: ``y`` (same as the
    reference), ``n`` (not the same), ``s`` (skip), ``r`` (show the rubric again), ``q``
    (stop). ``ask`` defaults to ``input``.
    """
    ask = ask or input
    done = {
        (row["qid"], row["prediction"])
        for row in _rows(path)
        if recheck_of is None or row.get("recheck_of") == recheck_of
    }
    todo = [item for item in items if item.key not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    rubric = (
        f"Rules (the judge gets the same):\n{ANSWER_RUBRIC}\n"
        "Compare the Candidate with the Reference only; do not judge whether either is true "
        "or plausible."
    )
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
            **({"recheck_of": recheck_of} if recheck_of else {}),
            "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        labeled += 1
    return labeled
