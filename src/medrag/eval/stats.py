"""How sure are we? Confidence intervals for one configuration and tests for comparing two.

Every metric is an average over questions. With about 100 questions the average moves a lot depending on
which questions happen to be in the set, so a number alone says little. These helpers put a range on it:

- ``bootstrap_ci``: resample the questions with replacement many times; the middle 95% of the resampled
  averages is the 95% confidence interval.
- ``paired_bootstrap`` and ``paired_permutation_test``: two configurations run on the *same* questions.
  Compare them question by question (the difference per question), which cancels out how hard each
  question is and makes small real differences visible.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

DEFAULT_RESAMPLES = 10_000


def _clean(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[~np.isnan(arr)]


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap interval for the mean. NaN values (metric not applicable) are dropped."""
    arr = _clean(values)
    n = len(arr)
    if n == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Interval(float(arr.mean()), float(low), float(high), n)


@dataclass(frozen=True)
class Comparison:
    """B minus A, over the questions both configurations have a value for."""

    mean_a: float
    mean_b: float
    diff: Interval
    p_value: float
    n: int
    wins: int
    """Questions where B scored higher than A."""
    losses: int
    ties: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def _paired(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(a) != len(b):
        raise ValueError("paired comparison needs one value per question from each configuration")
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = ~(np.isnan(x) | np.isnan(y))
    return x[keep], y[keep]


def paired_permutation_test(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> float:
    """Two-sided p-value for "A and B are equally good", by random sign flips.

    If A and B were equally good, each per-question difference would be just as likely to have the
    opposite sign. Flip signs at random many times and count how often the average difference is at
    least as far from zero as the one we saw. (+1 on both sides so the p-value is never exactly 0.)
    """
    x, y = _paired(a, b)
    d = y - x
    if len(d) == 0 or not np.any(d):
        return 1.0
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(resamples, len(d)))
    flipped = np.abs((signs * d).mean(axis=1))
    return float((np.sum(flipped >= observed - 1e-12) + 1) / (resamples + 1))


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> Comparison:
    """Mean of B minus A with a bootstrap interval, plus the permutation-test p-value."""
    x, y = _paired(a, b)
    d = y - x
    return Comparison(
        mean_a=float(x.mean()) if len(x) else float("nan"),
        mean_b=float(y.mean()) if len(y) else float("nan"),
        diff=bootstrap_ci(d, confidence=confidence, resamples=resamples, seed=seed),
        p_value=paired_permutation_test(x, y, resamples=resamples, seed=seed),
        n=len(d),
        wins=int(np.sum(d > 0)),
        losses=int(np.sum(d < 0)),
        ties=int(np.sum(d == 0)),
    )


def detectable_difference(
    sd_of_differences: float, n: int, *, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest true average difference a paired test on ``n`` questions finds 80% of the time.

    Normal approximation: (z for alpha/2 + z for power) * sd / sqrt(n). With an sd of per-question
    differences of 0.3 and 100 questions: (1.96 + 0.84) * 0.3 / 10 = 0.084.
    """
    z = NormalDist()
    return (z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) * sd_of_differences / math.sqrt(n)
