"""Judged copies of answer runs: the answers the rules left open, settled by the judge.

A judged run is a new eval run folder; the parent folder is never changed. Its rows are the
parent's rows, except that an answer the rules left as JUDGE gets the judge's verdict
(``decided_by: "judge"``). An unreadable judge reply leaves the answer pending. The manifest
is the parent's plus ``judged_from`` (the parent run ID) and ``judge``: model, prompt and its
hash, the pre-check rule, and every calibration run cited with its kappas, passed or not.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.artifacts import create_run_dir, git_dirty, git_sha
from app.data.multihop import Query
from app.eval.judge import JUDGE_PROMPTS, PRECHECK_RULE, Item, Judgment


class JudgeMismatchError(ValueError):
    """The cited calibration runs do not describe the judge that would be applied."""


def judge_info(calibrations: Sequence[dict[str, Any]], model: str) -> dict[str, Any]:
    """Return the judge every calibration run used, with their kappas; raise if they differ.

    The prompt must still have the hash it was calibrated with, the pre-check must be the
    current rule and the model must be ``model``.
    """
    if not calibrations:
        raise JudgeMismatchError("cite at least one judge calibration run")
    judge = calibrations[0]["judge"]
    for calibration in calibrations:
        if calibration["judge"] != judge:
            raise JudgeMismatchError(
                f"{calibration['run_id']} calibrated another judge than "
                f"{calibrations[0]['run_id']}; cite runs of one judge"
            )
    prompt = JUDGE_PROMPTS.get(judge["prompt"])
    if prompt is None or prompt.sha256() != judge["prompt_sha256"]:
        raise JudgeMismatchError(f"prompt {judge['prompt']} changed since it was calibrated")
    if judge.get("precheck") != PRECHECK_RULE or judge["model"] != model:
        raise JudgeMismatchError("the pre-check rule or the judge model changed since calibration")
    cited = [
        {
            "run_id": c["run_id"],
            "hand_label_set": c.get("hand_label_set"),
            "rule_decided_kappa": c["rule_decided"]["kappa"],
            "hand_labels_kappa": c["hand_labels"]["kappa"] if c["hand_labels"] else None,
            "passed": c["passed"],
        }
        for c in calibrations
    ]
    return {**judge, "calibrations": cited}


def _item(row: dict[str, Any], queries: Mapping[str, Query]) -> Item:
    query = queries[row["qid"]]
    return Item(row["qid"], row["question_type"], query.query, query.answer, row["answer"])


def pending_items(rows: Sequence[dict[str, Any]], queries: Mapping[str, Query]) -> list[Item]:
    """Return the answers in ``rows`` the rules left for the judge."""
    return [
        _item(row, queries)
        for row in rows
        if row.get("answer_score") and row["answer_score"]["verdict"] == "judge"
    ]


def judged_rows(
    rows: Sequence[dict[str, Any]],
    queries: Mapping[str, Query],
    judged: Mapping[tuple[str, str], Judgment],
) -> tuple[list[dict[str, Any]], int]:
    """Return ``rows`` with judged verdicts, and how many answers are still pending."""
    out, pending = [], 0
    for row in rows:
        score = row.get("answer_score")
        if not score or score["verdict"] != "judge":
            out.append(row)
            continue
        judgment = judged.get(_item(row, queries).key)
        if judgment is None or judgment.correct is None:
            pending += 1
            out.append(row)
            continue
        verdict = "correct" if judgment.correct else "wrong"
        reason = f"{score['reason']}; judge: {judgment.reason}"
        out.append(
            {**row, "answer_score": {"verdict": verdict, "decided_by": "judge", "reason": reason}}
        )
    return out, pending


def write_judged_run(
    runs_dir: Path,
    parent: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    judge: dict[str, Any],
    apply_run: str,
) -> tuple[str, Path]:
    """Write the judged copy of the run ``parent`` (its manifest) as a new eval run folder."""
    name = f"{parent['config']['name']}-judged"
    run_id, run_dir = create_run_dir(runs_dir, "eval", name)
    manifest = {
        **parent,
        "run_id": run_id,
        "config": {**parent["config"], "name": name},
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "judged_from": parent["run_id"],
        "judged_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "judge_apply_run": apply_run,
        "judge": judge,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (run_dir / "results.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return run_id, run_dir
