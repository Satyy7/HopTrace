"""Answer scoring: deterministic rules first, an optional judge only for what rules can't settle.

Gold answers are short labels (entities, yes/no, option words such as "Consistent"), so the
generator's short ``answer`` field is compared with them; long explanations are evaluated
separately. Both sides are normalized SQuAD-style: case-folded, punctuation turned into
spaces, articles (a, an, the) dropped, whitespace collapsed.

Answerable queries:

- An abstention ("Insufficient information...") is a false abstention: ABSTAINED, not correct.
- Yes/no gold: if the prediction's first word is yes or no, it is CORRECT when it agrees and
  WRONG when it conflicts. Otherwise, or if it says both yes and no, it is JUDGE.
- Other gold: CORRECT on an exact match, or when the gold phrase appears as whole words in a
  prediction at most ``MAX_EXTRA_TOKENS`` longer. A prediction that lists several candidates
  (comma, "and", "or", ...) around the gold phrase is WRONG. Anything else is JUDGE.

Null queries: an abstention is CORRECT and any answer is WRONG (missed abstention).

A JUDGE verdict is final only once a judge function decides it. Until then accuracy is
reported as a range: JUDGE counted as wrong (lower bound) and as right (upper bound).
"""

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from app.data.multihop import QueryType

MAX_EXTRA_TOKENS = 3
_ARTICLES = {"a", "an", "the"}
_LIST_MARKERS = re.compile(r"[,;/&]|\band\b|\bor\b")
_ABSTENTION = ("insufficient", "information")
_YES_NO = {"yes", "no"}

JudgeFn = Callable[[str, str, str], bool]
"""``judge(question, gold, prediction) -> is_correct``; supplied once the judge is calibrated."""


class Verdict(StrEnum):
    """Outcome of scoring one answer."""

    CORRECT = "correct"
    WRONG = "wrong"
    ABSTAINED = "abstained"  # abstained on an answerable query
    JUDGE = "judge"  # rules cannot decide; needs the judge


@dataclass(frozen=True)
class AnswerScore:
    """Verdict for one answer, who decided it, and why."""

    verdict: Verdict
    decided_by: Literal["rule", "judge"] | None
    reason: str


def normalize(text: str) -> list[str]:
    """Return the SQuAD-style normalized tokens of ``text``."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    spaced = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in folded)
    return [token for token in spaced.split() if token not in _ARTICLES]


def is_abstention(prediction: str) -> bool:
    """Return whether ``prediction`` starts with "Insufficient information" (any case)."""
    return tuple(normalize(prediction)[:2]) == _ABSTENTION


def _contains(haystack: list[str], needle: list[str]) -> bool:
    width = len(needle)
    return any(haystack[i : i + width] == needle for i in range(len(haystack) - width + 1))


def _rule(question_type: QueryType, gold: str, prediction: str) -> AnswerScore:
    abstained = is_abstention(prediction)
    if question_type is QueryType.NULL:
        if abstained:
            return AnswerScore(Verdict.CORRECT, "rule", "correct abstention")
        return AnswerScore(Verdict.WRONG, "rule", "missed abstention")
    if abstained:
        return AnswerScore(Verdict.ABSTAINED, "rule", "false abstention")

    gold_tokens, pred_tokens = normalize(gold), normalize(prediction)
    if gold_tokens in (["yes"], ["no"]):
        if set(pred_tokens) >= _YES_NO:
            return AnswerScore(Verdict.JUDGE, None, "prediction says both yes and no")
        if pred_tokens and pred_tokens[0] in _YES_NO:
            if pred_tokens[0] == gold_tokens[0]:
                return AnswerScore(Verdict.CORRECT, "rule", "yes/no agrees")
            return AnswerScore(Verdict.WRONG, "rule", "yes/no conflicts")
        return AnswerScore(Verdict.JUDGE, None, "no yes/no verdict in prediction")

    if pred_tokens == gold_tokens:
        return AnswerScore(Verdict.CORRECT, "rule", "exact match")
    if _contains(pred_tokens, gold_tokens):
        lists = _LIST_MARKERS.search(prediction.casefold()) and not _LIST_MARKERS.search(
            gold.casefold()
        )
        if lists:
            return AnswerScore(Verdict.WRONG, "rule", "gold hidden in a list of candidates")
        if len(pred_tokens) - len(gold_tokens) <= MAX_EXTRA_TOKENS:
            return AnswerScore(Verdict.CORRECT, "rule", "gold phrase in short prediction")
    return AnswerScore(Verdict.JUDGE, None, "wording differs from gold")


def score_answer(
    question: str,
    question_type: QueryType,
    gold: str,
    prediction: str,
    judge: JudgeFn | None = None,
) -> AnswerScore:
    """Score one prediction; with ``judge``, JUDGE verdicts are resolved to CORRECT or WRONG."""
    score = _rule(question_type, gold, prediction)
    if score.verdict is Verdict.JUDGE and judge is not None:
        verdict = Verdict.CORRECT if judge(question, gold, prediction) else Verdict.WRONG
        return AnswerScore(verdict, "judge", score.reason)
    return score


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(scores: Sequence[tuple[QueryType, AnswerScore]]) -> dict[str, Any]:
    """Aggregate per-query scores into accuracy bounds and abstention metrics."""
    answerable = [s for t, s in scores if t is not QueryType.NULL]
    null = [s for t, s in scores if t is QueryType.NULL]
    correct = sum(s.verdict is Verdict.CORRECT for s in answerable)
    pending = sum(s.verdict is Verdict.JUDGE for s in answerable)
    false_abstentions = sum(s.verdict is Verdict.ABSTAINED for s in answerable)
    correct_abstentions = sum(s.verdict is Verdict.CORRECT for s in null)
    abstentions = false_abstentions + correct_abstentions
    precision = _ratio(correct_abstentions, abstentions)
    recall = _ratio(correct_abstentions, len(null))
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return {
        "answerable": len(answerable),
        "null": len(null),
        "accuracy_lower": _ratio(correct, len(answerable)),
        "accuracy_upper": _ratio(correct + pending, len(answerable)),
        "judge_pending": pending,
        "judged": sum(s.decided_by == "judge" for s in answerable),
        "false_abstention_rate": _ratio(false_abstentions, len(answerable)),
        "abstention_precision": precision,
        "abstention_recall": recall,
        "abstention_f1": f1,
    }
