"""Uncertainty and significance for per-query metrics.

- ``mean_ci``: percentile bootstrap 95% interval of a mean (resampling queries).
- ``paired_diff_ci``: the same for the mean difference between two runs on the same
  queries, resampling query *pairs*, so per-query difficulty cancels out.
- ``mcnemar_exact``: two-sided exact McNemar test for paired pass/fail outcomes. It is a
  binomial test on the discordant pairs, valid even when they are few.

Resampling uses a fixed seed, so a rerun reports the identical interval.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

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


def _bootstrap_means(values: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, _CHUNK):
        size = min(_CHUNK, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start : start + size] = values[idx].mean(axis=1)
    return means


def _estimate(values: np.ndarray, n_resamples: int, alpha: float, seed: int) -> Estimate:
    if len(values) == 0:
        raise ValueError("cannot estimate a mean from zero values")
    means = _bootstrap_means(values, n_resamples, seed)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(values.mean()), float(low), float(high), len(values))


def mean_ci(
    values: Sequence[float], n_resamples: int = N_RESAMPLES, alpha: float = ALPHA, seed: int = SEED
) -> Estimate:
    """Mean of ``values`` with a percentile bootstrap ``1 - alpha`` interval."""
    return _estimate(np.asarray(values, dtype=float), n_resamples, alpha, seed)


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
    return _estimate(
        np.asarray(b, dtype=float) - np.asarray(a, dtype=float), n_resamples, alpha, seed
    )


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
