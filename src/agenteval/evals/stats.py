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


def cohen_kappa(
    a: Sequence[object], b: Sequence[object], *, weights: str | None = None
) -> float | None:
    """Cohen's kappa between two raters' labels (chance-corrected agreement).

    ``weights="quadratic"`` gives the weighted kappa for ordinal labels (integers on a
    scale), where near-misses count as partial agreement. Returns None when kappa is
    undefined (no pairs, or both raters used one identical label throughout).
    """
    if len(a) != len(b):
        raise ValueError("label sequences must have equal length")
    n = len(a)
    if n == 0:
        return None
    categories = sorted({*a, *b}, key=_label_key)
    if weights is not None and weights != "quadratic":
        raise ValueError("weights must be None or 'quadratic'")
    index = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    if k == 1:
        return None
    if weights == "quadratic":
        values = [float(c) for c in categories]  # type: ignore[arg-type]
        span = (max(values) - min(values)) or 1.0

        def disagreement(i: int, j: int) -> float:
            return ((values[i] - values[j]) / span) ** 2

    else:

        def disagreement(i: int, j: int) -> float:
            return 0.0 if i == j else 1.0

    observed = sum(disagreement(index[x], index[y]) for x, y in zip(a, b, strict=True)) / n
    count_a = [0] * k
    count_b = [0] * k
    for x, y in zip(a, b, strict=True):
        count_a[index[x]] += 1
        count_b[index[y]] += 1
    expected = sum(
        count_a[i] * count_b[j] * disagreement(i, j) for i in range(k) for j in range(k)
    ) / (n * n)
    if expected == 0:
        return None
    return 1 - observed / expected


def kappa_interval(
    a: Sequence[object],
    b: Sequence[object],
    *,
    weights: str | None = None,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Bootstrap confidence interval for :func:`cohen_kappa` (resampling pairs)."""
    n = len(a)
    if n < 2:
        return None
    rng = random.Random(seed)
    pairs = list(zip(a, b, strict=True))
    samples = []
    for _ in range(n_boot):
        drawn = rng.choices(pairs, k=n)
        value = cohen_kappa([x for x, _ in drawn], [y for _, y in drawn], weights=weights)
        if value is not None:
            samples.append(value)
    if len(samples) < n_boot // 2:
        return None
    samples.sort()
    alpha = (1 - confidence) / 2
    low = percentile(samples, 100 * alpha)
    high = percentile(samples, 100 * (1 - alpha))
    assert low is not None
    assert high is not None
    return (low, high)


def kappa_label(kappa: float | None) -> str:
    """Landis & Koch's descriptive bands."""
    if kappa is None:
        return "undefined"
    if kappa < 0:
        return "worse than chance"
    for bound, label in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if kappa <= bound:
            return label
    return "almost perfect"


def _label_key(value: object) -> tuple[int, float, str]:
    if isinstance(value, bool):
        return (0, float(value), "")
    if isinstance(value, (int, float)):
        return (1, float(value), "")
    return (2, 0.0, str(value))
