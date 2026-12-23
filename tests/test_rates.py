import copy

import numpy as np
import pytest
from scipy.stats import binomtest

from gridbad.chi2 import chi2_threshold
from gridbad.measurements import full_measurement_set, load_measurements
from gridbad.rates import (
    chi2_flag_rate,
    empirical_thresholds,
    format_rate,
    half_rate_errors,
    residual_flag_rate,
    wilson_interval,
)
from gridbad.residuals import sensitivity_diagonal, sidak_lnr_threshold
from gridbad.wls import estimate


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


def test_flag_rates_match_sampled_residuals(case14_pf, rng):
    # draw r = S e directly from the Jacobian, with the error on the bus 4
    # injection (S_ii 0.28) and on a flow (0.85), and count
    meas = full_measurement_set(case14_pf)
    net = copy.deepcopy(case14_pf)
    load_measurements(net, meas)
    res = estimate(net)
    s_ii = sensitivity_diagonal(res)
    dof = res.n_meas - res.n_states
    thr_j = chi2_threshold(res.n_meas, res.n_states, 0.95)
    thr_rn = sidak_lnr_threshold(res.n_meas, 0.05)
    W = np.diag(1 / res.std**2)
    S = np.eye(res.n_meas) - res.H @ np.linalg.solve(res.H.T @ W @ res.H, res.H.T @ W)

    n = 20000
    noise = rng.standard_normal((n, res.n_meas)) * res.std
    p4 = meas.index[(meas.element_type == "bus") & (meas.meas_type == "p")][3]
    q23 = meas.index[(meas.element_type == "line") & (meas.meas_type == "q")][2]
    for label, k in ((p4, 8.0), (q23, 4.0)):
        (i,) = np.flatnonzero(res.meas_index == label)
        e = noise.copy()
        e[:, i] += k * res.std[i]
        r = e @ S.T
        J = np.sum((r / res.std) ** 2, axis=1)
        rn = np.abs(r[:, i]) / (res.std[i] * np.sqrt(s_ii[i]))
        # 0.015 is over 4 binomial sd at n = 20000
        assert np.mean(J > thr_j) == pytest.approx(
            chi2_flag_rate(s_ii[i], k, dof, thr_j), abs=0.015
        )
        assert np.mean(rn > thr_rn) == pytest.approx(
            residual_flag_rate(s_ii[i], k, thr_rn), abs=0.015
        )


def test_flag_rates_without_an_error():
    thr = chi2_threshold(82, 27, 0.95)
    assert chi2_flag_rate(0.5, 0.0, 55, thr) == pytest.approx(0.05, abs=1e-6)
    assert residual_flag_rate(0.5, 0.0, 1.959964) == pytest.approx(0.05, abs=1e-6)
    # a critical measurement never raises either rate
    assert chi2_flag_rate(0.0, 50.0, 55, thr) == pytest.approx(0.05, abs=1e-6)


def test_half_rate_errors_invert_the_rates():
    s_ii = np.array([0.28, 0.45, 0.96])
    chi, own = half_rate_errors(s_ii, 55, 73.31, 3.42)
    np.testing.assert_allclose(chi2_flag_rate(s_ii, chi, 55, 73.31), 0.5, atol=1e-9)
    np.testing.assert_allclose(residual_flag_rate(s_ii, own, 3.42), 0.5, atol=1e-9)
    np.testing.assert_allclose(chi / own, chi[0] / own[0])
