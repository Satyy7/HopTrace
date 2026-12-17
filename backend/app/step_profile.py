"""Where a system's time and money go, step by step, over the dev questions.

Every question is answered once more from recorded calls ($0), one at a time. A step's time
has two parts: its model calls, at the response time recorded when they were paid for, and
the rest (search, prompts, parsing), measured during this replay.

The recorded times were taken while an eval had several calls in flight. A system whose
questions were embedded in batches has no embedding time per question, so the step that
embeds, and the system's total, report no model time rather than a figure that leaves it out.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import fmean, median
from typing import Any

from app.live import LiveAnswerer, Step


def _spread(values: Iterable[float]) -> dict[str, float]:
    """Median and 95th percentile, computed like a run's latency."""
    ordered = sorted(values)
    return {"p50": median(ordered), "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]}


def _model_ms(steps: Sequence[Step]) -> float | None:
    """Return the recorded time of the steps' model calls; ``None`` if one has no time."""
    times = [call.latency_ms for step in steps for call in step.calls]
    known = [t for t in times if t is not None]
    return sum(known) if len(known) == len(times) else None


def _timing(groups: Sequence[Sequence[Step]]) -> dict[str, Any]:
    """Time of each group of steps: model calls, everything else, and both together."""
    model = [_model_ms(steps) for steps in groups]
    known = [m for m in model if m is not None]
    local = [sum(step.latency_ms for step in steps) for steps in groups]
    timed = len(known) == len(groups)
    total = [m + rest for m, rest in zip(known, local, strict=True)] if timed else None
    return {
        "model_ms": _spread(known) if timed else None,
        "local_ms": _spread(local),
        "total_ms": _spread(total) if total else None,
    }


def summarize(answers: Sequence[Sequence[Step]]) -> dict[str, Any]:
    """Profile one system from the steps of each of its answers.

    A step's times and mean tokens cover the questions that took it; its cost is spread over
    all questions, so the steps' costs add up to the system's.
    """
    by_name: dict[str, list[Step]] = defaultdict(list)
    for answer in answers:
        for step in answer:
            by_name[step.name].append(step)
    steps = []
    for name in sorted(by_name, key=["route", "decompose", "retrieve", "answer"].index):
        taken = by_name[name]
        calls = [call for step in taken for call in step.calls]
        prompt = [c.prompt_tokens for c in calls if c.prompt_tokens is not None]
        completion = [c.completion_tokens for c in calls if c.completion_tokens is not None]
        steps.append(
            {
                "step": name,
                "questions": len(taken),
                "models": sorted({call.model for call in calls}),
                "calls": len(calls),
                "prompt_tokens": fmean(prompt) if prompt else None,
                "completion_tokens": fmean(completion) if completion else None,
                "cost_per_1k_usd": 1000 * sum(s.cost_usd for s in taken) / len(answers),
                **_timing([[step] for step in taken]),
            }
        )
    return {
        "questions": len(answers),
        "cost_per_1k_usd": 1000 * sum(s.cost_usd for a in answers for s in a) / len(answers),
        **_timing(answers),
        "steps": steps,
    }


async def profile(
    answerer: LiveAnswerer,
    configs: Mapping[str, str],
    questions: Sequence[str],
    progress: Callable[[str], None] = lambda _: None,
) -> list[dict[str, Any]]:
    """Profile each system in ``configs`` (name to config) over ``questions``.

    ``answerer`` must replay recorded calls. Questions run one at a time, so the measured
    part is not slowed by other questions.
    """
    profiles = []
    for system, config in configs.items():
        progress(system)
        answers = [[step async for step in answerer.ask(q, system)] for q in questions]
        profiles.append({"system": system, "config": config, **summarize(answers)})
    return profiles
