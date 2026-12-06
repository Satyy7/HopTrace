import random

import numpy as np
import pytest
from scipy.stats import binomtest

from app.eval.stats import Estimate, mcnemar_exact, mean_ci, mean_cis, paired_diff_ci


def test_mcnemar_by_hand() -> None:
    a = [True] * 1 + [False] * 9 + [True] * 5
    b = [False] * 1 + [True] * 9 + [True] * 5
    result = mcnemar_exact(a, b)
    assert (result.only_a, result.only_b) == (1, 9)
    assert result.p_value == pytest.approx(2 * (1 + 10) / 2**10)  # = 0.0215


def test_mcnemar_without_discordant_pairs_is_one() -> None:
    assert mcnemar_exact([True, False], [True, False]).p_value == 1.0


def test_mcnemar_matches_scipy_exact_binomial_test() -> None:
    rng = random.Random(3)
    for _ in range(200):
        n = rng.randint(1, 60)
        a = [rng.random() < 0.5 for _ in range(n)]
        b = [rng.random() < 0.6 for _ in range(n)]
        result = mcnemar_exact(a, b)
        discordant = result.only_a + result.only_b
        if discordant:
            expected = binomtest(result.only_a, discordant, 0.5).pvalue
            assert result.p_value == pytest.approx(expected)


def test_mean_ci_is_deterministic_and_brackets_the_mean() -> None:
    values = [float(i % 3 == 0) for i in range(300)]
    first = mean_ci(values)
    assert first == mean_ci(values)
    assert first.low < first.mean < first.high
    assert first.n == 300
    # Normal-approximation sanity check: half-width ~ 1.96 * sd / sqrt(n).
    half = 1.96 * np.std(values) / np.sqrt(len(values))
    assert (first.high - first.low) / 2 == pytest.approx(half, rel=0.1)


def test_constant_values_have_degenerate_interval() -> None:
    assert mean_ci([1.0, 1.0, 1.0]) == Estimate(1.0, 1.0, 1.0, 3)
    assert mean_ci([1.0]).as_dict() == {"mean": 1.0, "ci95": [1.0, 1.0], "n": 1}


def test_mean_cis_matches_mean_ci_per_column() -> None:
    rng = random.Random(1)
    columns = {
        "binary": [float(rng.random() < 0.3) for _ in range(250)],
        "graded": [rng.random() for _ in range(250)],
    }
    together = mean_cis(columns)
    assert list(together) == ["binary", "graded"]
    assert together["binary"] == mean_ci(columns["binary"])
    alone = mean_ci(columns["graded"])
    assert together["graded"].mean == pytest.approx(alone.mean, abs=1e-12)
    assert together["graded"].low == pytest.approx(alone.low, abs=1e-12)
    assert together["graded"].high == pytest.approx(alone.high, abs=1e-12)
    assert mean_cis({}) == {}


def test_paired_difference_cancels_shared_difficulty() -> None:
    rng = random.Random(0)
    difficulty = [rng.random() for _ in range(400)]
    a = difficulty
    b = [d + 0.05 for d in difficulty]
    paired = paired_diff_ci(a, b)
    assert paired.mean == pytest.approx(0.05)
    assert paired.high - paired.low < 1e-9  # identical per-query gains: no uncertainty
    assert paired_diff_ci(a, a).as_dict()["ci95"] == [0.0, 0.0]


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="zero values"):
        mean_ci([])
    with pytest.raises(ValueError, match="equal length"):
        paired_diff_ci([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="equal length"):
        mcnemar_exact([True], [])
