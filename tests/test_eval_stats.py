"""Bootstrap intervals and paired significance tests."""

from __future__ import annotations

import math

import pytest

from medrag.eval.stats import (
    bootstrap_ci,
    detectable_difference,
    paired_bootstrap,
    paired_permutation_test,
)


def test_bootstrap_of_a_constant_has_no_width() -> None:
    ci = bootstrap_ci([0.5] * 40)
    assert (ci.mean, ci.low, ci.high, ci.n) == (0.5, 0.5, 0.5, 40)


def test_bootstrap_interval_contains_the_mean_and_narrows_with_more_data() -> None:
    small = bootstrap_ci([0.0, 1.0] * 10)
    large = bootstrap_ci([0.0, 1.0] * 200)
    assert small.low < 0.5 < small.high
    assert (large.high - large.low) < (small.high - small.low)
    # Normal approximation for a 0/1 metric with p = 0.5: 1.96 * sqrt(0.25 / 400) = 0.049
    assert (large.high - large.low) / 2 == pytest.approx(0.049, abs=0.006)


def test_bootstrap_drops_nan_and_is_repeatable() -> None:
    values = [1.0, float("nan"), 0.0, 1.0]
    assert bootstrap_ci(values).n == 3
    assert bootstrap_ci(values, seed=3) == bootstrap_ci(values, seed=3)
    assert math.isnan(bootstrap_ci([]).mean)


def test_permutation_test_by_hand() -> None:
    # Three differences of +1. Of the 8 equally likely sign patterns, only "all +" and "all -" give an
    # average at least as far from 0 as the observed 1.0, so the exact p-value is 2/8 = 0.25.
    p = paired_permutation_test([0, 0, 0], [1, 1, 1], resamples=20_000)
    assert p == pytest.approx(0.25, abs=0.01)
    assert paired_permutation_test([0.3, 0.4], [0.3, 0.4]) == 1.0


def test_paired_comparison_finds_a_consistent_gain() -> None:
    a = [0.5] * 50
    b = [0.6] * 45 + [0.5] * 5
    c = paired_bootstrap(a, b)
    assert c.diff.mean == pytest.approx(0.09)
    assert c.significant
    assert (c.wins, c.losses, c.ties) == (45, 0, 5)
    assert c.diff.low > 0


def test_paired_comparison_sees_noise_as_noise() -> None:
    a = [0.0, 1.0] * 20
    b = [1.0, 0.0] * 20  # same average, different questions
    c = paired_bootstrap(a, b)
    assert c.diff.mean == 0.0
    assert not c.significant


def test_paired_needs_equal_lengths() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_detectable_difference_by_hand() -> None:
    # (1.95996 + 0.84162) * 0.3 / sqrt(100) = 0.08405
    assert detectable_difference(0.3, 100) == pytest.approx(0.08405, abs=1e-4)
