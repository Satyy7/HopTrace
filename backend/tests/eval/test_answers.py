import pytest

from app.config import REPO_ROOT
from app.data.multihop import NULL_ANSWER, QueryType, load_dataset
from app.eval.answers import (
    AnswerScore,
    Verdict,
    is_abstention,
    normalize,
    score_answer,
    summarize,
)

INF, CMP, TMP, NULL = QueryType.INFERENCE, QueryType.COMPARISON, QueryType.TEMPORAL, QueryType.NULL
REAL_RAW = REPO_ROOT / "data" / "raw" / "multihop-rag"


def _verdict(qtype: QueryType, gold: str, pred: str) -> Verdict:
    return score_answer("q?", qtype, gold, pred).verdict


def test_normalize_squad_style() -> None:
    assert normalize("The Federal Reserve.") == ["federal", "reserve"]
    assert normalize("Sam Bankman\N{NON-BREAKING HYPHEN}Fried (SBF)") == [
        "sam",
        "bankman",
        "fried",
        "sbf",
    ]
    assert normalize("  An  APPLE, a day ") == ["apple", "day"]


def test_abstention_detection() -> None:
    assert is_abstention(NULL_ANSWER)
    assert is_abstention("insufficient information - the articles do not say")
    assert not is_abstention("Information is insufficient")
    assert not is_abstention("Sam Altman")


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ("The Federal Reserve", "Federal Reserve", Verdict.CORRECT),  # exact after normalizing
        ("Sam Bankman-Fried.", "Sam Bankman-Fried (SBF)", Verdict.CORRECT),  # short containment
        ("Google", "Google, Apple and Meta", Verdict.WRONG),  # list of guesses
        ("Taylor Swift and Travis Kelce", "Taylor Swift and Travis Kelce", Verdict.CORRECT),
        ("Google", "It was Google that paid Apple billions for search", Verdict.JUDGE),  # too long
        ("Sam Altman", "Altman", Verdict.JUDGE),  # partial name: needs the judge
    ],
)
def test_entity_answers(gold: str, pred: str, expected: Verdict) -> None:
    assert _verdict(INF, gold, pred) is expected


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ("Yes", "yes", Verdict.CORRECT),
        ("no", "No, the reports disagree.", Verdict.CORRECT),
        ("Yes", "No", Verdict.WRONG),
        ("no", "Yes, both agree", Verdict.WRONG),
        ("Yes", "They are consistent", Verdict.JUDGE),
        ("Yes", "Yes and no", Verdict.JUDGE),  # hedging is not a yes/no verdict
    ],
)
def test_yes_no_answers(gold: str, pred: str, expected: Verdict) -> None:
    assert _verdict(CMP, gold, pred) is expected


def test_option_word_answers() -> None:
    assert _verdict(TMP, "Consistent", "consistent") is Verdict.CORRECT
    assert _verdict(TMP, "Consistency", "consistent") is Verdict.JUDGE
    assert _verdict(TMP, "Before", "before") is Verdict.CORRECT


def test_abstention_verdicts() -> None:
    assert _verdict(NULL, NULL_ANSWER, NULL_ANSWER) is Verdict.CORRECT
    assert _verdict(NULL, NULL_ANSWER, "Number 7") is Verdict.WRONG
    assert _verdict(INF, "Google", "Insufficient information.") is Verdict.ABSTAINED


def test_judge_resolves_only_pending_cases() -> None:
    calls: list[tuple[str, str, str]] = []

    def judge(question: str, gold: str, pred: str) -> bool:
        calls.append((question, gold, pred))
        return True

    resolved = score_answer("Which?", TMP, "Consistency", "consistent", judge=judge)
    assert resolved == AnswerScore(Verdict.CORRECT, "judge", "wording differs from gold")
    assert score_answer("q?", CMP, "Yes", "no", judge=judge).decided_by == "rule"
    assert calls == [("Which?", "Consistency", "consistent")]


def test_summary_bounds_and_abstention_metrics() -> None:
    def s(verdict: Verdict) -> AnswerScore:
        return AnswerScore(verdict, "rule", "")

    scores = [
        (INF, s(Verdict.CORRECT)),
        (INF, s(Verdict.JUDGE)),
        (CMP, s(Verdict.WRONG)),
        (TMP, s(Verdict.ABSTAINED)),
        (NULL, s(Verdict.CORRECT)),
        (NULL, s(Verdict.CORRECT)),
        (NULL, s(Verdict.WRONG)),
    ]
    out = summarize(scores)
    assert (out["answerable"], out["null"]) == (4, 3)
    assert out["accuracy_lower"] == 0.25 and out["accuracy_upper"] == 0.5
    assert out["judge_pending"] == 1 and out["judged"] == 0
    assert out["false_abstention_rate"] == 0.25
    assert out["abstention_precision"] == pytest.approx(2 / 3)  # 2 of 3 abstentions were null
    assert out["abstention_recall"] == pytest.approx(2 / 3)
    assert out["abstention_f1"] == pytest.approx(2 / 3)


def test_summary_without_abstentions_has_no_precision() -> None:
    out = summarize([(INF, AnswerScore(Verdict.CORRECT, "rule", ""))])
    assert out["abstention_precision"] is None
    assert out["abstention_recall"] is None
    assert out["abstention_f1"] is None


@pytest.mark.skipif(not REAL_RAW.exists(), reason="dataset not downloaded")
def test_every_gold_answer_scores_correct_against_itself() -> None:
    queries = load_dataset(REAL_RAW).queries
    verdicts = [score_answer(q.query, q.question_type, q.answer, q.answer) for q in queries]
    assert all(v.verdict is Verdict.CORRECT and v.decided_by == "rule" for v in verdicts)
