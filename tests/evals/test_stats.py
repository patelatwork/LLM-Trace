from __future__ import annotations

import pytest

from agenteval.evals.stats import holm, mean, paired_test, percentile, wilson_interval


def test_wilson_interval_known_values():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_edges():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(10, 10)
    assert high == 1.0
    assert 0.6 < low < 0.75
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert 0.25 < high < 0.4


def test_mean_and_percentile():
    assert mean([]) is None
    assert mean([1.0, 2.0, 3.0]) == 2.0
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0


def test_paired_test_matches_exact_mcnemar():
    # 6 discordant pairs, all one direction: two-sided exact p = 2 * 0.5**6.
    base = [1, 1, 1, 1, 1, 1, 0, 1]
    cand = [0, 0, 0, 0, 0, 0, 0, 1]
    result = paired_test(base, cand)
    assert result.p_value == pytest.approx(2 * 0.5**6)
    assert result.diff == pytest.approx(-6 / 8)
    assert result.ci_low <= result.diff <= result.ci_high


def test_paired_test_identical_and_balanced():
    same = paired_test([1, 0, 1], [1, 0, 1])
    assert (same.diff, same.p_value, same.ci_low, same.ci_high) == (0, 1.0, 0, 0)
    balanced = paired_test([1, 0, 1, 0], [0, 1, 0, 1])
    assert balanced.p_value == 1.0


def test_paired_test_monte_carlo_is_seeded_and_sane():
    import random

    rng = random.Random(3)
    base = [float(rng.random() < 0.8) for _ in range(300)]
    cand = [b if rng.random() < 0.9 else 1 - b for b in base]
    a = paired_test(base, cand, seed=1)
    b = paired_test(base, cand, seed=1)
    assert a == b
    assert 0 < a.p_value <= 1
    assert a.ci_low < a.ci_high


def test_paired_test_validation():
    with pytest.raises(ValueError, match="equal length"):
        paired_test([1], [1, 2])
    with pytest.raises(ValueError, match="no paired"):
        paired_test([], [])


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_cohen_kappa_textbook_example():
    from agenteval.evals.stats import cohen_kappa, kappa_interval, kappa_label

    a = ["y"] * 20 + ["n"] * 15 + ["y"] * 5 + ["n"] * 10
    b = ["y"] * 20 + ["n"] * 15 + ["n"] * 5 + ["y"] * 10
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    low, high = kappa_interval(a, b)
    assert low < 0.4 < high
    assert kappa_label(0.4) == "fair"
    assert kappa_label(0.85) == "almost perfect"
    assert kappa_label(-0.1) == "worse than chance"


def test_cohen_kappa_edge_cases_and_weights():
    from agenteval.evals.stats import cohen_kappa

    assert cohen_kappa([], []) is None
    assert cohen_kappa(["p", "p"], ["p", "p"]) is None
    assert cohen_kappa(["p", "f"], ["p", "f"]) == 1.0
    assert cohen_kappa(["p", "f"], ["f", "p"]) == -1.0
    exact = cohen_kappa([1, 2, 3, 4, 5], [2, 2, 3, 4, 4])
    weighted = cohen_kappa([1, 2, 3, 4, 5], [2, 2, 3, 4, 4], weights="quadratic")
    assert weighted > exact  # near misses earn partial credit
    with pytest.raises(ValueError, match="equal length"):
        cohen_kappa([1], [1, 2])
