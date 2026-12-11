"""Failure taxonomy: one primary cause per failed query, plus flags for drill-down.

Applies to runs that both retrieve and generate. "Evidence in context" is decided per gold
*fact*: a fact is shown to the model if one of its gold chunks is among the ``context_k``
chunks that went into the prompt (the model can only reason over text it was shown).

Primary cause, first match wins:

1. ``error``: the pipeline raised (not a failure of the method; excluded from shares).
2. Null query: abstained → ``ok``; answered → ``missed_abstention``.
3. Answerable, verdict correct → ``ok``; verdict pending the judge → ``unscored``.
4. Evidence incomplete (some fact not shown):
   ``wrong_source`` if some unshown fact's article comes from an outlet with no chunk in
   the context; else ``retrieval_miss`` if no fact was shown; else ``partial_evidence``.
5. Evidence complete: abstained → ``false_abstention``; a wrong answer that is not
   yes/no and does not occur in the context → ``hallucination``; else ``reasoning_error``.

Rules cannot tell a hallucinated "Yes" from a reasoning error, so wrong yes/no answers
with complete evidence count as reasoning errors until a calibrated judge can split them.

Flags (any combination): ``abstained``, ``outlet_absent``, ``answer_not_in_context`` (a
non-yes/no answer absent from the context), ``correct_without_evidence`` (correct although
no gold fact was shown: the model answered from memory).
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.data.chunking import doc_id_of
from app.data.chunkset import load_chunks
from app.data.gold import GoldFact
from app.data.splits import Split
from app.eval.answers import Verdict, normalize
from app.eval.compare import load_run
from app.eval.runner import load_run_inputs
from app.eval.stats import mean_cis


class Cause(StrEnum):
    """Primary outcome of one query."""

    OK = "ok"
    UNSCORED = "unscored"
    ERROR = "error"
    MISSED_ABSTENTION = "missed_abstention"
    WRONG_SOURCE = "wrong_source"
    RETRIEVAL_MISS = "retrieval_miss"
    PARTIAL_EVIDENCE = "partial_evidence"
    FALSE_ABSTENTION = "false_abstention"
    HALLUCINATION = "hallucination"
    REASONING_ERROR = "reasoning_error"


FAILURES = (
    Cause.WRONG_SOURCE,
    Cause.RETRIEVAL_MISS,
    Cause.PARTIAL_EVIDENCE,
    Cause.FALSE_ABSTENTION,
    Cause.HALLUCINATION,
    Cause.REASONING_ERROR,
    Cause.MISSED_ABSTENTION,
)


@dataclass(frozen=True)
class Diagnosis:
    """The primary cause and flags of one query, with how much evidence the model saw."""

    qid: str
    question_type: str
    cause: Cause
    flags: tuple[str, ...]
    facts_shown: int
    facts: int


def _phrase_in(tokens: list[str], text_tokens: list[str]) -> bool:
    return bool(tokens) and f" {' '.join(tokens)} " in f" {' '.join(text_tokens)} "


def diagnose(
    row: Mapping[str, Any],
    facts: Sequence[GoldFact],
    context_k: int,
    chunk_text: Mapping[str, str],
    outlet_of: Mapping[str, str],
) -> Diagnosis:
    """Classify one result row (``results.jsonl`` format) of a retrieve-and-generate run."""
    qid, qtype = row["qid"], row["question_type"]
    if row["error"] is not None:
        return Diagnosis(qid, qtype, Cause.ERROR, (), 0, len(facts))
    verdict = Verdict(row["answer_score"]["verdict"])
    context = list(row["retrieved"] or [])[:context_k]
    shown = [f for f in facts if set(f.chunk_ids) & set(context)]
    context_outlets = {outlet_of[doc_id_of(cid)] for cid in context}
    outlet_absent = any(outlet_of[f.doc_id] not in context_outlets for f in facts if f not in shown)

    answer = normalize(row["answer"] or "")
    yes_no = answer[:1] in (["yes"], ["no"])
    abstained = verdict is Verdict.ABSTAINED or (not facts and verdict is Verdict.CORRECT)
    not_in_context = False
    if answer and not yes_no and not abstained:
        context_tokens = normalize(" ".join(chunk_text[cid] for cid in context))
        not_in_context = not _phrase_in(answer, context_tokens)
    flags = [
        name
        for name, on in (
            ("abstained", abstained),
            ("outlet_absent", outlet_absent),
            ("answer_not_in_context", not_in_context),
            ("correct_without_evidence", bool(facts) and verdict is Verdict.CORRECT and not shown),
        )
        if on
    ]

    if not facts:  # null query: abstaining is the right answer
        cause = Cause.OK if verdict is Verdict.CORRECT else Cause.MISSED_ABSTENTION
    elif verdict is Verdict.CORRECT:
        cause = Cause.OK
    elif verdict is Verdict.JUDGE:
        cause = Cause.UNSCORED
    elif len(shown) < len(facts):
        if outlet_absent:
            cause = Cause.WRONG_SOURCE
        elif not shown:
            cause = Cause.RETRIEVAL_MISS
        else:
            cause = Cause.PARTIAL_EVIDENCE
    elif verdict is Verdict.ABSTAINED:
        cause = Cause.FALSE_ABSTENTION
    elif not_in_context:
        cause = Cause.HALLUCINATION
    else:
        cause = Cause.REASONING_ERROR
    return Diagnosis(qid, qtype, cause, tuple(flags), len(shown), len(facts))


def _shares(diagnoses: Sequence[Diagnosis]) -> dict[str, Any]:
    failed = [d for d in diagnoses if d.cause in FAILURES]
    if not failed:
        return {"failures": 0, "causes": {}}
    columns = {str(c): [float(d.cause is c) for d in failed] for c in FAILURES}
    estimates = mean_cis(columns)
    counts = Counter(d.cause for d in failed)
    return {
        "failures": len(failed),
        "causes": {
            str(c): {**estimates[str(c)].as_dict(), "n": counts[c]} for c in FAILURES if counts[c]
        },
    }


def distribution(diagnoses: Sequence[Diagnosis]) -> dict[str, Any]:
    """Outcome counts, failure shares with bootstrap CIs (overall and per type), flag counts."""
    by_type: dict[str, list[Diagnosis]] = defaultdict(list)
    for d in diagnoses:
        by_type[d.question_type].append(d)
    return {
        "queries": len(diagnoses),
        "outcomes": {str(c): n for c, n in Counter(d.cause for d in diagnoses).most_common()},
        "overall": _shares(diagnoses),
        "by_type": {t: _shares(ds) for t, ds in sorted(by_type.items())},
        "flags": dict(Counter(f for d in diagnoses for f in d.flags).most_common()),
    }


class NotDiagnosableError(ValueError):
    """The run does not both retrieve and generate, so there is no context to diagnose."""


def diagnose_run(run_dir: Path, data_dir: Path, *, allow_test: bool) -> dict[str, Any]:
    """Diagnose every query of a retrieve-and-generate run; return the artifact payload.

    Gold, chunks and articles come from the run's chunk set, which ``load_run_inputs``
    verifies against the raw dataset (the same check the run itself passed).
    """
    manifest, rows = load_run(run_dir)
    context_k = (manifest.get("generation") or {}).get("context_k")
    if not context_k:
        raise NotDiagnosableError(
            f"{manifest['run_id']} does not put retrieved chunks in a prompt; "
            "diagnose a run that retrieves and generates"
        )
    inputs, set_dir = load_run_inputs(
        data_dir, manifest["chunkset"], Split(manifest["split"]), allow_test=allow_test
    )
    chunk_text = {c.chunk_id: c.text for c in load_chunks(set_dir)}
    outlet_of = {doc_id: a.source for doc_id, a in inputs.articles.items()}
    diagnoses = [
        diagnose(row, inputs.gold.get(row["qid"], []), context_k, chunk_text, outlet_of)
        for row in rows
    ]
    return {
        "eval_run_id": manifest["run_id"],
        "split": manifest["split"],
        "context_k": context_k,
        "distribution": distribution(diagnoses),
        "diagnoses": [asdict(d) for d in diagnoses],
    }
