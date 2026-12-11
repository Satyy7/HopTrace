"""Uncertainty and significance for per-query metrics.

- ``mean_ci``: percentile bootstrap 95% interval of a mean (resampling queries);
  ``mean_cis`` does the same for many metrics on the same queries in one pass.
- ``paired_diff_ci``: the same for the mean difference between two runs on the same
  queries, resampling query *pairs*, so per-query difficulty cancels out.
- ``mcnemar_exact``: two-sided exact McNemar test for paired pass/fail outcomes. It is a
  binomial test on the discordant pairs, valid even when they are few.

Resampling uses a fixed seed, so a rerun reports the identical interval.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

N_RESAMPLES = 10_000
ALPHA = 0.05
SEED = 0
_CHUNK = 1_000  # resamples per batch, to bound memory on ~1,800-query runs


@dataclass(frozen=True)
class Estimate:
    """A point estimate with its bootstrap interval and sample size."""

    mean: float
    low: float
    high: float
    n: int

    def as_dict(self) -> dict[str, float | int | list[float]]:
        """JSON-friendly form: ``{"mean": ..., "ci95": [low, high], "n": ...}``."""
        return {"mean": self.mean, "ci95": [self.low, self.high], "n": self.n}


@lru_cache(maxsize=16)
def _resample_counts(n: int, n_resamples: int, seed: int) -> tuple[np.ndarray, ...]:
    """How often each of ``n`` queries is drawn in each resample, in batches of resamples.

    The draws depend on these arguments only, so every interval over ``n`` queries shares
    them. One query is drawn a handful of times at most, which fits a byte.
    """
    rng = np.random.default_rng(seed)
    batches = []
    for start in range(0, n_resamples, _CHUNK):
        size = min(_CHUNK, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        flat = (idx + n * np.arange(size)[:, None]).ravel()
        counts = np.bincount(flat, minlength=size * n).reshape(size, n)
        batches.append(counts.astype(np.uint8))
    return tuple(batches)


def _bootstrap_means(values: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """Bootstrap means of each column of ``values`` (queries x metrics).

    Resamples are applied as per-query counts, so every column shares the same resamples
    and the gather is one matrix product per batch.
    """
    n = values.shape[0]
    batches = _resample_counts(n, n_resamples, seed)
    return np.concatenate([counts.astype(float) @ values / n for counts in batches])


def _estimates(values: np.ndarray, n_resamples: int, alpha: float, seed: int) -> list[Estimate]:
    n = values.shape[0]
    if n == 0:
        raise ValueError("cannot estimate a mean from zero values")
    means = _bootstrap_means(values, n_resamples, seed)
    lows, highs = np.quantile(means, [alpha / 2, 1 - alpha / 2], axis=0)
    centres = values.mean(axis=0)
    return [
        Estimate(float(c), float(lo), float(hi), n)
        for c, lo, hi in zip(centres, lows, highs, strict=True)
    ]


def mean_ci(
    values: Sequence[float], n_resamples: int = N_RESAMPLES, alpha: float = ALPHA, seed: int = SEED
) -> Estimate:
    """Mean of ``values`` with a percentile bootstrap ``1 - alpha`` interval."""
    column = np.asarray(values, dtype=float).reshape(-1, 1)
    return _estimates(column, n_resamples, alpha, seed)[0]


def mean_cis(
    columns: Mapping[str, Sequence[float]],
    n_resamples: int = N_RESAMPLES,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> dict[str, Estimate]:
    """``mean_ci`` for several metrics measured on the same queries, in one pass.

    The resampled queries are those ``mean_ci`` would draw for each column on its own (same
    seed, same length), so the intervals agree with it up to float rounding.
    """
    if not columns:
        return {}
    names = list(columns)
    matrix = np.column_stack([np.asarray(columns[name], dtype=float) for name in names])
    return dict(zip(names, _estimates(matrix, n_resamples, alpha, seed), strict=True))


def paired_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = N_RESAMPLES,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> Estimate:
    """Mean of ``b - a`` over paired queries, with a paired bootstrap interval."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    diff = (np.asarray(b, dtype=float) - np.asarray(a, dtype=float)).reshape(-1, 1)
    return _estimates(diff, n_resamples, alpha, seed)[0]


@dataclass(frozen=True)
class McNemar:
    """Discordant-pair counts and the exact two-sided p-value."""

    only_a: int  # a passed, b failed
    only_b: int  # b passed, a failed
    p_value: float


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> McNemar:
    """Exact McNemar test: under no difference, discordant pairs split 50/50."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    if n == 0:
        return McNemar(0, 0, 1.0)
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return McNemar(only_a, only_b, min(1.0, 2 * tail))
