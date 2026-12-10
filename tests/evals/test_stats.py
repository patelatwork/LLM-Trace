from __future__ import annotations

import pytest

from agenteval.evals.stats import mean, percentile, wilson_interval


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
