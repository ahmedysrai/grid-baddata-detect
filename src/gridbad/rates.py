"""Flag rates of the two bad data tests: what the linearised model predicts,
and the uncertainty on a rate estimated from a fixed number of noise draws.

The experiments report the fraction of draws in which a test fired. With
50 draws that fraction moves by several hundredths between seeds, so a
rate of 0.10 next to a clean rate of 0.08 says nothing on its own.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2, norm

from gridbad.residuals import CRITICAL_TOL, sensitivity_matrix


def wilson_interval(k, n, confidence=0.95):
    """Wilson score interval for a binomial proportion k / n.

    With p = k / n and z the two-sided normal quantile, the interval is

        (p + z^2 / 2n +- z sqrt(p (1 - p) / n + z^2 / 4n^2)) / (1 + z^2 / n).

    Unlike p +- z sqrt(p (1 - p) / n) it stays inside [0, 1] and does not
    collapse to zero width at k = 0 or k = n, which is where most of the
    attack rates sit. Works elementwise on arrays of k.
    """
    k = np.asarray(k, dtype=float)
    if n <= 0:
        raise ValueError(f"need at least one draw, got n = {n}")
    if np.any((k < 0) | (k > n)):
        raise ValueError(f"k must lie in [0, {n}]")
    z = norm.isf((1.0 - confidence) / 2)
    p = k / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # rounding leaves centre - half near 1e-18 at k = 0, above a rate of 0
    lo = np.where(k == 0, 0.0, np.clip(centre - half, 0.0, 1.0))
    hi = np.where(k == n, 1.0, np.clip(centre + half, 0.0, 1.0))
    return lo, hi


def empirical_thresholds(js, max_rns, alpha=0.05):
    """(1 - alpha) points of J(x) and of the largest r_N over clean draws.

    Used in place of the chi-square and Sidak values so that each test
    fires on a fraction alpha of clean data for the estimator setup it is
    run with, whatever approximations those formulas make for it.
    """
    js = np.asarray(js, dtype=float)
    max_rns = np.asarray(max_rns, dtype=float)
    if js.shape != max_rns.shape or js.size == 0:
        raise ValueError("need the same, non-zero number of J and r_N values")
    return float(np.quantile(js, 1 - alpha)), float(np.quantile(max_rns, 1 - alpha))


def format_rate(k, n):
    """'k/n as 0.12 (0.06-0.24)': the rate and its 95% Wilson interval."""
    lo, hi = wilson_interval(k, n)
    return f"{k / n:.2f} ({lo:.2f}-{hi:.2f})"


def chi2_flag_rate(s_ii, k, dof, threshold):
    """Probability that J(x) > threshold with an error of k std devs on one
    measurement whose residual sensitivity is s_ii.

    With r = S e, a fixed error b adds b^T S^T R^-1 S b to J, and because
    S^T R^-1 S = R^-1 S for WLS that is k^2 S_ii. So J is noncentral
    chi-square with m - n degrees of freedom and noncentrality k^2 S_ii.
    """
    return ncx2.sf(threshold, dof, np.square(k) * np.asarray(s_ii, dtype=float))


def residual_flag_rate(s_ii, k, threshold):
    """Probability that the normalised residual of the measurement in error
    is above threshold. Its mean moves by k sqrt(S_ii) and its variance
    stays 1.

    The LNR test fires on any of the m residuals, so this is a lower bound
    on its flag rate. At k = 0 it is the false alarm rate of one residual.
    """
    shift = k * np.sqrt(np.asarray(s_ii, dtype=float))
    return norm.sf(threshold - shift) + norm.cdf(-threshold - shift)


def half_rate_errors(s_ii, dof, chi2_thr, rn_thr):
    """Error size, in std devs, that each test flags half the time:
    (chi-square, own normalised residual). Both go as 1 / sqrt(S_ii), so
    their ratio is the same for every measurement.
    """

    def excess(shift, rate, *args):
        return rate(1.0, shift, *args) - 0.5

    top = 10.0 * (np.sqrt(chi2_thr) + rn_thr)
    chi = brentq(excess, 0.0, top, args=(chi2_flag_rate, dof, chi2_thr))
    own = brentq(excess, 0.0, top, args=(residual_flag_rate, rn_thr))
    root = np.sqrt(np.asarray(s_ii, dtype=float))
    return chi / root, own / root


def mismatched_noise(res, true_std):
    """What the residuals do when the meters have std devs `true_std` (per
    unit, in the order of z) and the estimator was weighted with `res.std`.

    Returns the mean of J(x) and the std dev of every normalised residual.
    r = S e holds for any weights, so cov(r) = S R_true S^T. With the right
    weights the mean is m - n and every std dev is 1. NaN for critical
    measurements.
    """
    S = sensitivity_matrix(res)
    var_r = np.square(S) @ np.square(true_std)
    s_ii = np.diag(S).copy()
    s_ii[s_ii <= CRITICAL_TOL] = np.nan
    scaled = var_r / res.std**2
    return float(scaled.sum()), np.sqrt(scaled / s_ii)


def sample_tests(res, true_std, n, rng, bias=None):
    """J(x), the largest normalised residual and the row of z it sits on,
    for n draws of r = S (e + bias) with e ~ N(0, true_std^2).

    `bias` holds the gross errors, per unit in the order of z; none by
    default. With the wrong weights J is a weighted sum of chi-squares with
    no closed form for its tail, hence the draws.
    """
    S = sensitivity_matrix(res)
    ok = np.flatnonzero(np.diag(S) > CRITICAL_TOL)
    e = rng.standard_normal((n, res.n_meas)) * true_std
    if bias is not None:
        e = e + bias
    r = e @ S.T / res.std
    rn = np.abs(r[:, ok]) / np.sqrt(np.diag(S)[ok])
    return np.sum(r**2, axis=1), rn.max(axis=1), ok[rn.argmax(axis=1)]
