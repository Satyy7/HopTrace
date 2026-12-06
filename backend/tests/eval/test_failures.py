from typing import Any

import pytest

from app.data.gold import GoldFact
from app.eval.failures import FAILURES, Cause, diagnose, distribution

FACTS = [GoldFact(0, "d-a", ("d-a:000",)), GoldFact(1, "d-b", ("d-b:001",))]
OUTLET = {
    "d-a": "TechCrunch",
    "d-b": "Wired",
    "d-c": "Wired",
    "d-x": "Fortune",
    "d-t": "TechCrunch",
}
TEXT = {
    "d-a:000": "Apple unveiled new Macs.",
    "d-b:001": "Wired praised the chips.",
    "d-c:000": "Wired on something else.",
    "d-x:000": "Fortune on Google.",
    "d-t:000": "TechCrunch on another story.",
}


def _row(verdict: str, answer: str | None, retrieved: list[str], **over: Any) -> dict[str, Any]:
    row = {
        "qid": "q-1",
        "question_type": "comparison_query",
        "error": None,
        "retrieved": retrieved,
        "answer": answer,
        "answer_score": {"verdict": verdict, "decided_by": "rule", "reason": ""},
    }
    return row | over


def _cause(row: dict[str, Any], facts: list[GoldFact] = FACTS, k: int = 10) -> tuple:
    d = diagnose(row, facts, k, TEXT, OUTLET)
    return d.cause, d.flags


COMPLETE = ["d-a:000", "d-b:001"]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (_row("correct", "Apple", COMPLETE), (Cause.OK, ())),
        (
            _row("correct", "Apple", ["d-x:000"]),
            (Cause.OK, ("outlet_absent", "answer_not_in_context", "correct_without_evidence")),
        ),
        (_row("judge", "Apple, I think", COMPLETE), (Cause.UNSCORED, ("answer_not_in_context",))),
        # d-a's outlet (TechCrunch) is nowhere in the context.
        (_row("wrong", "No", ["d-x:000", "d-c:000"]), (Cause.WRONG_SOURCE, ("outlet_absent",))),
        # Both outlets present (other articles), no fact shown.
        (
            _row("abstained", "Insufficient information.", ["d-t:000", "d-c:000"]),
            (Cause.RETRIEVAL_MISS, ("abstained",)),
        ),
        # One fact shown, the other article's outlet present via another article.
        (_row("wrong", "No", ["d-a:000", "d-c:000"]), (Cause.PARTIAL_EVIDENCE, ())),
        (
            _row("abstained", "Insufficient information.", COMPLETE),
            (Cause.FALSE_ABSTENTION, ("abstained",)),
        ),
        (_row("wrong", "Microsoft", COMPLETE), (Cause.HALLUCINATION, ("answer_not_in_context",))),
        (_row("wrong", "Yes", COMPLETE), (Cause.REASONING_ERROR, ())),
        (_row("wrong", "Wired", COMPLETE), (Cause.REASONING_ERROR, ())),  # wrong but grounded
    ],
)
def test_primary_cause_and_flags(row: dict[str, Any], expected: tuple) -> None:
    assert _cause(row) == expected


def test_only_the_first_context_k_chunks_count_as_shown() -> None:
    row = _row("wrong", "No", ["d-a:000", "d-c:000", "d-b:001"])
    assert _cause(row, k=3)[0] is Cause.REASONING_ERROR
    assert _cause(row, k=2)[0] is Cause.PARTIAL_EVIDENCE
    diagnosis = diagnose(row, FACTS, 2, TEXT, OUTLET)
    assert (diagnosis.facts_shown, diagnosis.facts) == (1, 2)


def test_null_queries_and_errors() -> None:
    null = {"question_type": "null_query"}
    assert _cause(_row("correct", "Insufficient information.", ["d-x:000"], **null), []) == (
        Cause.OK,
        ("abstained",),
    )
    assert _cause(_row("wrong", "Google", ["d-x:000"], **null), []) == (
        Cause.MISSED_ABSTENTION,
        (),
    )
    errored = _row("wrong", None, [], error="RuntimeError: down", answer_score=None)
    assert _cause(errored)[0] is Cause.ERROR


def test_distribution_shares_sum_to_one_over_failures() -> None:
    rows = [
        _row("correct", "Apple", COMPLETE),
        _row("judge", "?", COMPLETE),
        _row("wrong", "No", ["d-x:000"]),
        _row("wrong", "No", ["d-x:000"], question_type="temporal_query"),
        _row("abstained", "Insufficient information.", COMPLETE),
        _row("wrong", "Yes", COMPLETE),
    ]
    dist = distribution([diagnose(r, FACTS, 10, TEXT, OUTLET) for r in rows])
    assert dist["queries"] == 6
    assert dist["outcomes"] == {
        "wrong_source": 2,
        "ok": 1,
        "unscored": 1,
        "false_abstention": 1,
        "reasoning_error": 1,
    }
    overall = dist["overall"]
    assert overall["failures"] == 4
    assert overall["causes"]["wrong_source"]["n"] == 2
    assert overall["causes"]["wrong_source"]["mean"] == 0.5
    assert sum(c["mean"] for c in overall["causes"].values()) == pytest.approx(1.0)
    assert set(overall["causes"]) <= {str(c) for c in FAILURES}
    assert dist["by_type"]["temporal_query"]["causes"]["wrong_source"]["n"] == 1
    assert dist["flags"] == {"outlet_absent": 2, "abstained": 1}
    assert distribution([diagnose(rows[0], FACTS, 10, TEXT, OUTLET)])["overall"] == {
        "failures": 0,
        "causes": {},
    }
