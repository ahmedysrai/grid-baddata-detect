"""Uncertainty on a flag rate estimated from a fixed number of noise draws.

The experiments report the fraction of draws in which a test fired. With
50 draws that fraction moves by several hundredths between seeds, so a
rate of 0.10 next to a clean rate of 0.08 says nothing on its own.
"""

import numpy as np
from scipy.stats import norm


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
    return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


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
