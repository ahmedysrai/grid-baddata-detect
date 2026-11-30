import numpy as np
import pytest
from scipy.stats import binomtest

from gridbad.rates import empirical_thresholds, format_rate, wilson_interval


@pytest.mark.parametrize(
    "k,n", [(0, 50), (1, 50), (4, 50), (25, 50), (50, 50), (37, 200)]
)
def test_wilson_matches_scipy(k, n):
    ci = binomtest(k, n).proportion_ci(method="wilson")
    lo, hi = wilson_interval(k, n)
    assert lo == pytest.approx(ci.low, abs=1e-12)
    assert hi == pytest.approx(ci.high, abs=1e-12)


def test_wilson_zero_successes():
    # closed form at k = 0: upper limit z^2 / (n + z^2)
    z2 = 1.959963984540054**2
    lo, hi = wilson_interval(0, 50)
    assert lo == pytest.approx(0.0, abs=1e-15)
    assert hi == pytest.approx(z2 / (50 + z2), rel=1e-12)


def test_wilson_vectorised_and_symmetric():
    k = np.arange(51)
    lo, hi = wilson_interval(k, 50)
    np.testing.assert_allclose(lo, 1 - hi[::-1], atol=1e-12)
    assert np.all(lo <= k / 50 + 1e-15) and np.all(k / 50 <= hi + 1e-15)


def test_wilson_rejects_bad_counts():
    with pytest.raises(ValueError):
        wilson_interval(51, 50)
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_empirical_thresholds(rng):
    js = rng.chisquare(55, 20000)
    rns = np.abs(rng.standard_normal(20000))
    thr_j, thr_rn = empirical_thresholds(js, rns)
    # chi-square(55) 95% point 73.31, |N(0, 1)| 95% point 1.96
    assert thr_j == pytest.approx(73.31, abs=0.5)
    assert thr_rn == pytest.approx(1.96, abs=0.03)


def test_format_rate():
    # scipy's Wilson interval for 5 of 50 is 0.0435 to 0.2136
    assert format_rate(5, 50) == "0.10 (0.04-0.21)"
