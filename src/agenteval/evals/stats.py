"""Small, dependency-free statistics for summarizing eval results."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; sane at 0/n and n/n."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return (low, high)


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, ``q`` in ``[0, 100]``."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


@dataclass(frozen=True)
class PairedResult:
    """Candidate minus baseline over paired observations."""

    n: int
    baseline_mean: float
    candidate_mean: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    diff_count: int = 0  # pairs that differ at all


def min_changes_for(alpha: float) -> int:
    """Fewest differing pairs for which a two-sided sign-flip test can reach ``alpha``."""
    k = 1
    while 2 * 0.5**k >= alpha:
        k += 1
    return k


EXACT_MAX = 16  # enumerate all 2**n sign flips up to this many non-zero differences


def paired_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    confidence: float = 0.95,
    n_boot: int = 4000,
    n_perm: int = 10000,
    seed: int = 0,
) -> PairedResult:
    """Paired difference of means: bootstrap CI and two-sided sign-flip p-value.

    The sign-flip (paired permutation) test makes no distributional assumption; it is
    exact for up to ``EXACT_MAX`` non-zero differences and Monte Carlo beyond. With 0/1
    observations it is the exact McNemar test. Seeded, so results are reproducible.
    """
    if len(baseline) != len(candidate):
        raise ValueError("paired samples must have equal length")
    n = len(baseline)
    if n == 0:
        raise ValueError("no paired observations")
    diffs = [c - b for b, c in zip(baseline, candidate, strict=True)]
    observed = sum(diffs) / n
    rng = random.Random(seed)
    low, high = _bootstrap_ci(diffs, confidence, n_boot, rng)
    return PairedResult(
        n=n,
        baseline_mean=sum(baseline) / n,
        candidate_mean=sum(candidate) / n,
        diff=observed,
        ci_low=low,
        ci_high=high,
        p_value=sign_flip_p(diffs, n_perm=n_perm, rng=rng),
        diff_count=sum(abs(d) > 1e-12 for d in diffs),
    )


def sign_flip_p(diffs: Sequence[float], *, n_perm: int = 10000, rng: random.Random) -> float:
    nonzero = [abs(d) for d in diffs if abs(d) > 1e-12]
    if not nonzero:
        return 1.0
    observed = abs(sum(d for d in diffs))
    tol = 1e-9 * max(1.0, observed)
    if len(nonzero) <= EXACT_MAX:
        hits = 0
        total = 0
        for signs in itertools.product((1, -1), repeat=len(nonzero)):
            total += 1
            if abs(sum(s * d for s, d in zip(signs, nonzero, strict=True))) >= observed - tol:
                hits += 1
        return hits / total
    hits = 0
    for _ in range(n_perm):
        flipped = sum(d if rng.random() < 0.5 else -d for d in nonzero)
        if abs(flipped) >= observed - tol:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def _bootstrap_ci(
    diffs: Sequence[float], confidence: float, n_boot: int, rng: random.Random
) -> tuple[float, float]:
    n = len(diffs)
    if n == 1 or all(d == diffs[0] for d in diffs):
        mean_diff = sum(diffs) / n
        return (mean_diff, mean_diff)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    alpha = (1 - confidence) / 2
    return (
        percentile(means, 100 * alpha) or 0.0,
        percentile(means, 100 * (1 - alpha)) or 0.0,
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
