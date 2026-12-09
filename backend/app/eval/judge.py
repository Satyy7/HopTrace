"""Correctness judge: settles the answers the rules leave open.

The rules (``app.eval.answers``) decide most answers. A free-form answer that is neither an
exact match nor clearly wrong is left as JUDGE. The judge model (another family than the
generator, reasoning off, temperature 0) compares it with the reference answer and replies
with JSON. Its verdicts count only after calibration: Cohen's kappa against rule-decided
answers and against hand labels, each at least ``KAPPA_MIN``.

Items are collected from the answer runs on the dev, pilot and smoke splits; runs on the
test split are never read here.
"""

import asyncio
import json
import random
import re
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.data.multihop import Query
from app.eval.answers import normalize
from app.gateway.budget import Category
from app.gateway.client import Gateway
from app.gateway.models import JUDGE, chat_body
from app.generation.prompts import Prompt

KAPPA_MIN = 0.8
JUDGED_SPLITS = frozenset({"dev", "pilot", "smoke"})

JUDGE_CORRECT_V1 = Prompt(
    name="judge-correct-v1",
    system=(
        "You grade answers to questions about news articles. You get the question, the "
        "reference answer and a candidate answer. Decide whether the candidate gives the "
        "same answer as the reference.\n"
        "Rules:\n"
        "- Correct if it names the same person, organization, thing, place or value, even "
        "with other wording, an abbreviation, a fuller or shorter name, or extra words that "
        "do not change the meaning.\n"
        "- For a Yes/No question, correct only if the candidate gives the same Yes or No.\n"
        "- If the reference is 'Insufficient information.', correct only if the candidate "
        "also declines to answer.\n"
        "- Wrong if the candidate gives a different answer, several answers, or declines to "
        "answer when the reference gives one.\n"
        'Reply with JSON only: {"correct": true or false, "reason": "<at most 15 words>"}'
    ),
    user="Question: {question}\nReference answer: {gold}\nCandidate answer: {prediction}",
)
_RUBRIC_HEAD = (
    "- Correct if the candidate gives the same answer as the reference: the same person, "
    "organization, thing, place, date or value, or the same option, in any wording (an "
    "abbreviation, a fuller or shorter name, a synonym such as 'No discrepancy' for 'Agree', "
    "or extra words that do not change the answer).\n"
    "- If the reference is Yes or No, correct only if the candidate gives the same Yes or No, "
    "or states in words the option that Yes or No stands for in the question.\n"
    "- If the question offers options ('A or B?') and the reference names one, correct only "
    "if the candidate names that option or an equivalent. A bare Yes or No picks no option "
    "and is wrong"
)
_RUBRIC_TAIL = (
    ".\n"
    "- If the reference is 'Insufficient information.', correct only if the candidate also "
    "declines to answer.\n"
    "- Wrong if the candidate gives a different answer, several answers, no clear answer "
    "(such as notes or a description that never states one), or declines to answer when "
    "the reference gives one."
)
_RUBRIC_V2 = _RUBRIC_HEAD + _RUBRIC_TAIL
ANSWER_RUBRIC = _RUBRIC_HEAD + ", even when Yes seems to agree with that option" + _RUBRIC_TAIL
"""The grading rules: shown to hand labelers and part of the judge prompt, word for word."""


def _judge_prompt(name: str, rubric: str) -> Prompt:
    return Prompt(
        name=name,
        system=(
            "You grade answers to questions about news articles. You get the question, the "
            "reference answer and a candidate answer. Decide whether the candidate gives the "
            "same answer as the reference.\n"
            f"Rules:\n{rubric}\n"
            'Reply with JSON only: {"correct": true or false, "reason": "<at most 15 words>"}'
        ),
        user="Question: {question}\nReference answer: {gold}\nCandidate answer: {prediction}",
    )


JUDGE_CORRECT_V2 = _judge_prompt("judge-correct-v2", _RUBRIC_V2)
JUDGE_CORRECT_V3 = _judge_prompt("judge-correct-v3", ANSWER_RUBRIC)
JUDGE_PROMPTS: dict[str, Prompt] = {
    p.name: p for p in (JUDGE_CORRECT_V1, JUDGE_CORRECT_V2, JUDGE_CORRECT_V3)
}

_JSON = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class Item:
    """One answer to judge: a query's question and reference answer, and a prediction."""

    qid: str
    question_type: str
    question: str
    gold: str
    prediction: str

    @property
    def key(self) -> tuple[str, str]:
        """Answers are judged once per (query, prediction), whichever runs produced them."""
        return self.qid, self.prediction


@dataclass(frozen=True)
class Judgment:
    """The judge's reading; ``correct`` is None when the reply is not the asked-for JSON."""

    correct: bool | None
    reason: str


def parse_judgment(text: str) -> Judgment:
    """Read ``{"correct": bool, "reason": str}`` from the reply (code fences tolerated)."""
    match = _JSON.search(text)
    try:
        data = json.loads(match[0]) if match else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("correct"), bool):
        return Judgment(None, f"unreadable reply: {text.strip()[:80]}")
    return Judgment(data["correct"], str(data.get("reason", "")).strip())


_YES_NO = frozenset({("yes",), ("no",), ("true",), ("false",)})
PRECHECK_RULE = (
    "a bare Yes or No to a question that offers options ('A or B?') is wrong when the "
    "reference names an option (is not Yes, No, True or False)"
)
"""The rubric's one mechanical rule: applied in code, before (and instead of) the model."""


def precheck(item: Item) -> Judgment | None:
    """Apply ``PRECHECK_RULE``; None when the model must decide."""
    offers_options = "or" in normalize(item.question)
    bare = tuple(normalize(item.prediction)) in _YES_NO
    if offers_options and bare and tuple(normalize(item.gold)) not in _YES_NO:
        return Judgment(False, f"rule: {PRECHECK_RULE}")
    return None


class Judge:
    """Asks the judge model whether a prediction matches the reference answer.

    Items ``precheck`` decides are not sent.
    """

    def __init__(self, gateway: Gateway, prompt: Prompt, max_tokens: int = 64) -> None:
        """Send through ``gateway`` under the judge budget, with ``prompt``."""
        self._gateway, self._prompt, self._max_tokens = gateway, prompt, max_tokens

    def body(self, item: Item) -> dict[str, Any]:
        """Build the request for ``item`` (pre-flight estimate and cache key)."""
        user = self._prompt.user.format(
            question=item.question, gold=item.gold, prediction=item.prediction
        )
        messages = [
            {"role": "system", "content": self._prompt.system},
            {"role": "user", "content": user},
        ]
        return chat_body(JUDGE, messages, max_tokens=self._max_tokens)

    async def judge(self, item: Item) -> tuple[Judgment, float]:
        """Return the judgment and its cost (cache hits and pre-checked items cost $0)."""
        if decided := precheck(item):
            return decided, 0.0
        result = await self._gateway.chat(Category.JUDGE, self.body(item))
        return parse_judgment(result.text), result.cost_usd


def cohen_kappa(truth: Sequence[bool], judged: Sequence[bool]) -> float:
    """Cohen's kappa of two binary labelings (1.0 when both are constant and equal)."""
    a, b = np.asarray(truth, dtype=float), np.asarray(judged, dtype=float)
    observed = float(np.mean(a == b))
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 1.0 if expected == 1.0 else (observed - expected) / (1 - expected)


def agreement(
    truth: Sequence[bool], judged: Sequence[bool], n_resamples: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Kappa with a bootstrap 95% interval, raw agreement and the confusion matrix."""
    if len(truth) != len(judged) or not truth:
        raise ValueError("agreement needs two labelings of the same, non-empty item list")
    rng = np.random.default_rng(seed)
    a, b = np.asarray(truth), np.asarray(judged)
    draws = rng.integers(0, len(a), size=(n_resamples, len(a)))
    kappas = [cohen_kappa(a[i], b[i]) for i in draws]
    low, high = np.quantile(kappas, [0.025, 0.975])
    return {
        "n": len(a),
        "kappa": cohen_kappa(a, b),
        "kappa_ci95": [float(low), float(high)],
        "agreement": float(np.mean(a == b)),
        "confusion": {
            "truth_correct_judged_correct": int(np.sum(a & b)),
            "truth_correct_judged_wrong": int(np.sum(a & ~b)),
            "truth_wrong_judged_correct": int(np.sum(~a & b)),
            "truth_wrong_judged_wrong": int(np.sum(~a & ~b)),
        },
    }


@dataclass(frozen=True)
class AnswerPool:
    """Every distinct answer in the answer runs: pending ones and rule-decided ones."""

    pending: dict[tuple[str, str], Item]
    decided: dict[tuple[str, str], tuple[Item, bool]]
    runs: tuple[str, ...]


def collect_answers(eval_dir: Path, queries: Mapping[str, Query]) -> AnswerPool:
    """Gather answers from every run folder on a judged split (never the test split).

    Judged copies of runs (manifest ``judged_from``) are skipped: their verdicts are the
    judge's, not the rules'.
    """
    pending: dict[tuple[str, str], Item] = {}
    decided: dict[tuple[str, str], tuple[Item, bool]] = {}
    runs = []
    for run_dir in sorted(p for p in eval_dir.iterdir() if (p / "results.jsonl").exists()):
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("split") not in JUDGED_SPLITS or "judged_from" in manifest:
            continue
        rows = _answer_rows(run_dir / "results.jsonl")
        if rows:
            runs.append(run_dir.name)
        for row in rows:
            query = queries[row["qid"]]
            item = Item(row["qid"], row["question_type"], query.query, query.answer, row["answer"])
            verdict = row["answer_score"]["verdict"]
            if verdict == "judge":
                pending[item.key] = item
            else:
                decided[item.key] = (item, verdict == "correct")
    return AnswerPool(pending, decided, tuple(runs))


def _answer_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return [r for r in rows if r.get("answer_score")]


def stratified_sample(
    items: Iterable[Item], size: int, cell: Callable[[Item], Hashable], seed: int = 0
) -> list[Item]:
    """About ``size`` items spread evenly over the cells ``cell(item)`` names (seeded).

    Items are sorted by key before sampling, so the sample depends only on the items.
    """
    cells: dict[Hashable, list[Item]] = defaultdict(list)
    for item in sorted(items, key=lambda i: i.key):
        cells[cell(item)].append(item)
    rng = random.Random(seed)
    per_cell = -(-size // max(len(cells), 1))
    sample: list[Item] = []
    for name in sorted(cells, key=str):
        members = cells[name]
        sample += rng.sample(members, min(per_cell, len(members)))
    return sample


async def judge_all(
    judge: Judge, items: Sequence[Item]
) -> tuple[dict[tuple[str, str], Judgment], float]:
    """Judge every item (concurrency is the gateway's); return judgments by key and cost."""
    results = await asyncio.gather(*(judge.judge(item) for item in items))
    judged = {item.key: j for item, (j, _) in zip(items, results, strict=True)}
    return judged, sum(cost for _, cost in results)


def calibration(
    labeled: Sequence[tuple[Item, bool]], judged: Mapping[tuple[str, str], Judgment]
) -> dict[str, Any]:
    """Measure the judge's agreement with ``labeled`` truth and list its disagreements.

    An unreadable reply counts as a disagreement. ``passed`` means kappa >= ``KAPPA_MIN``.
    """
    truth = [label for _, label in labeled]
    calls = [
        judged[item.key].correct if judged[item.key].correct is not None else not label
        for item, label in labeled
    ]
    result = agreement(truth, calls)
    by_type: dict[str, list[bool]] = defaultdict(list)
    for (item, label), call in zip(labeled, calls, strict=True):
        by_type[item.question_type].append(label == call)
    return {
        **result,
        "passed": result["kappa"] >= KAPPA_MIN,
        "unreadable": sum(judged[item.key].correct is None for item, _ in labeled),
        "agreement_by_type": {t: sum(v) / len(v) for t, v in sorted(by_type.items())},
        "disagreements": [
            {
                "qid": item.qid,
                "question_type": item.question_type,
                "gold": item.gold,
                "prediction": item.prediction,
                "truth": label,
                "judge": judged[item.key].correct,
                "reason": judged[item.key].reason,
            }
            for (item, label), call in zip(labeled, calls, strict=True)
            if call != label
        ],
    }
