"""Normalised residuals and the largest normalised residual (LNR) test.

Linearised around the estimate, the residual depends on the measurement
error through r = S e, with the residual sensitivity matrix

    S = I - H G^-1 H^T R^-1,    G = H^T R^-1 H.

Its covariance is Omega = S R = R - H G^-1 H^T. The normalised residual
r_i / sqrt(Omega_ii) is N(0, 1) when there is no bad data, so a threshold
of 3 has the same meaning for every measurement, which J(x) does not give.

A measurement with Omega_ii = 0 is critical: removing it makes the network
unobservable, its residual is always zero, and no residual test can see an
error on it.
"""

import numpy as np
from scipy.stats import norm

from gridbad.measurements import load_measurements
from gridbad.wls import estimate, meter_units

# S_ii below this counts as zero. With m = n on case14, where every
# measurement is critical, rounding left all S_ii below 2e-14.
CRITICAL_TOL = 1e-10

# HTI leaves a meter out of the suspect list (on stand-by) when its pivot
# D_i = (s_i / sd_i)^2, the S_ii it would have with the suspects before it
# removed, is below this: e_hat_i would have a std dev over 10 s_i. With
# P bus 7, P bus 8 and P trafo 7-8 all suspects, the last has D about 3e-5;
# removing all three leaves bus 8's angle seen only through Q-V coupling
# and WLS stops converging. For the second of two suspects the pivot is
# (1 - rho^2) S_jj, so 1e-2 also keeps very close pairs apart (P trafo 4-7
# and 7-9 on the thin set: 2e-4); see NOTES 2026-12-13.
STANDBY_TOL = 1e-2


def sensitivity_diagonal(res):
    """S_ii = Omega_ii / s_i^2 for every measurement, in z's order.

    S is idempotent with trace m - n, so the diagonal sums to the
    degrees of freedom of the chi-square test.
    """
    w = 1.0 / res.std**2
    G = res.H.T @ (w[:, None] * res.H)
    # diag(H G^-1 H^T) without forming the m x m product
    hgh = np.einsum("ij,ji->i", res.H, np.linalg.solve(G, res.H.T))
    return 1.0 - w * hgh


def sensitivity_matrix(res):
    """S = I - H G^-1 H^T R^-1, the matrix in r = S e, in z's order."""
    w = 1.0 / res.std**2
    G = res.H.T @ (w[:, None] * res.H)
    return np.eye(res.n_meas) - res.H @ np.linalg.solve(G, res.H.T * w)


def normalised_residuals(res):
    """|r_i| / sqrt(Omega_ii), NaN for critical measurements."""
    s_ii = sensitivity_diagonal(res)
    rn = np.full(res.n_meas, np.nan)
    ok = s_ii > CRITICAL_TOL
    rn[ok] = np.abs(res.residual[ok]) / (res.std[ok] * np.sqrt(s_ii[ok]))
    return rn


def left_out_readings(res, meas):
    """What the other meters say each row of `meas` should read, in its own
    units and sign: z_i - r_i / S_ii.

    In the linear model this is h_i at the estimate made without meter i, so
    neither the error on meter i nor its weight is in it. The noise of the
    others is: its std dev is s_i sqrt((1 - S_ii) / S_ii), which is large
    where S_ii is low. NaN for critical measurements, which the others say
    nothing about.
    """
    s_ii = sensitivity_diagonal(res)
    s_ii[s_ii <= CRITICAL_TOL] = np.nan
    shift = res.residual / s_ii * meter_units(res, meas)
    return (meas.value[res.meas_index] - shift)[meas.index]


def residual_correlation(res):
    """Correlation of the residuals, Omega_ij / sqrt(Omega_ii Omega_jj).

    Omega = R - H G^-1 H^T is the residual covariance. When |rho_ij| is
    close to 1 an error on i and an error on j move the residuals in
    almost the same direction, so the normalised residuals cannot tell
    them apart well. |rho_ij| = 1 is a critical pair: either one alone
    is redundant, but once one is removed the other is critical. Rows
    and columns of critical measurements are NaN.
    """
    w = 1.0 / res.std**2
    G = res.H.T @ (w[:, None] * res.H)
    omega = np.diag(res.std**2) - res.H @ np.linalg.solve(G, res.H.T)
    d = np.sqrt(np.clip(np.diag(omega), 0.0, None))
    d[sensitivity_diagonal(res) <= CRITICAL_TOL] = np.nan
    return omega / np.outer(d, d)


def sidak_lnr_threshold(n_meas, alpha=0.05):
    """LNR threshold giving overall false alarm rate `alpha` over `n_meas`.

    If the m normalised residuals were independent N(0, 1), the largest of
    them stays below t with probability (2 Phi(t) - 1)^m. Setting that to
    1 - alpha gives a per-measurement two-sided level of
    1 - (1 - alpha)^(1/m). They are correlated through S, so the true
    overall rate at this t is a little below `alpha`.
    """
    per_meas = 1.0 - (1.0 - alpha) ** (1.0 / n_meas)
    return norm.isf(per_meas / 2)


def lnr_identify(
    net, meas, threshold=3.0, max_removals=10, zero_injection=None, weigh=None
):
    """Repeat estimate, find the largest normalised residual, drop it.

    Stops when the largest one is at or below `threshold`. Returns the
    index labels of the removed rows of `meas`, in the order removed, and
    the last estimate. `net` gets the remaining measurements loaded.
    Critical measurements are never removed, because they are never
    flagged.

    `zero_injection` goes to `estimate`. The virtual P = Q = 0 rows it
    puts in z are known exactly and are not meters, so they are left out
    of the search for the largest r_N. Their residuals still count in J
    and in the S_ii of the other rows.

    `weigh(net, rows)` returns std devs for the rows still in, indexed like
    them. It is called before every estimate and may load and estimate on
    `net` itself. Without it the std devs in `meas` are used throughout.
    """
    removed = []
    current = meas
    for _ in range(max_removals + 1):
        if weigh is not None:
            current = current.assign(std_dev=weigh(net, current))
        load_measurements(net, current)
        res = estimate(net, zero_injection=zero_injection)
        rn = real_rows_only(res, normalised_residuals(res))
        if np.isnan(rn).all():
            return removed, res
        i = np.nanargmax(rn)
        if rn[i] <= threshold:
            return removed, res
        if len(removed) == max_removals:
            break
        label = res.meas_index[i]
        removed.append(label)
        current = current.drop(label)
    raise RuntimeError(f"still above {threshold} after {max_removals} removals")


def real_rows_only(res, rn):
    """Normalised residuals with the virtual rows (meas_index -1) set to NaN."""
    return np.where(res.meas_index < 0, np.nan, rn)


def estimated_errors(res, suspects, S=None):
    """Estimated errors on a suspect set and their std devs with no bad data.

    Split the meters into suspects s and the rest t. In the linear model
    r_s = S_ss e_s + S_st e_t, where e is the whole error, noise included.
    If only noise sits on t, the estimate

        e_hat_s = S_ss^-1 r_s

    is unbiased for e_s, and e_hat_s - e_s = S_ss^-1 S_st e_t has
    covariance S_ss^-1 R_s - R_s (from Omega_ss = S_ss R_s). With no bad
    data e_i is noise of variance s_i^2 on top of that, so e_hat_i has
    variance (S_ss^-1 R_s)_ii and e_hat_i divided by its std dev is
    N(0, 1). For one suspect the ratio is the normalised residual.
    `suspects` are positions in z's order. Returns (e_hat, sd), both in
    the units of z. Raises LinAlgError if S_ss is singular, which happens
    when the suspects hold a critical pair or more meters than the
    redundancy allows. `S` is `sensitivity_matrix(res)`, for callers that
    try many suspect sets on one estimate.
    """
    s = np.asarray(suspects)
    if S is None:
        S = sensitivity_matrix(res)
    S_ss = S[np.ix_(s, s)]
    if np.linalg.cond(S_ss) > 1.0 / CRITICAL_TOL:
        raise np.linalg.LinAlgError("S_ss is singular for this suspect set")
    e_hat = np.linalg.solve(S_ss, res.residual[s])
    var = np.diag(np.linalg.solve(S_ss, np.diag(res.std[s] ** 2)))
    return e_hat, np.sqrt(var)


def hti_thresholds(sd, std, error_size, miss_prob=0.01, cap=3.0):
    """Per-meter thresholds nu_i for HTI with a fixed miss probability.

    A meter with a gross error of `error_size` of its own std devs s_i has
    e_hat_i ~ N(error_size s_i, sd_i^2), with sd_i from `estimated_errors`.
    Declaring it valid when |e_hat_i| < nu_i sd_i misses that error with
    probability `miss_prob` when

        nu_i = error_size s_i / sd_i - z,    z = Phi^-1(1 - miss_prob).

    nu_i is kept between 0 and `cap`, so a well estimated meter is never
    cleared on weaker evidence than the fixed-level test at `cap` asks
    for, and one estimated too loosely to clear (nu_i < 0) is kept as bad.
    """
    nu = error_size * np.asarray(std) / np.asarray(sd) - norm.isf(miss_prob)
    return np.clip(nu, 0.0, cap)


def hti_suspects(res, suspect_threshold=2.0, standby_tol=STANDBY_TOL, S=None):
    """Positions in z of the meters HTI estimates the errors of, in order of
    r_N: those above `suspect_threshold`, less any that would make S_ss
    singular (the second meter of a critical pair, for one) or whose pivot is
    below `standby_tol` (the paper's stand-by meters).
    """
    if S is None:
        S = sensitivity_matrix(res)
    rn = np.nan_to_num(real_rows_only(res, normalised_residuals(res)), nan=0.0)
    s = []
    for i in np.argsort(-rn, kind="stable"):
        if rn[i] <= suspect_threshold:
            break
        try:
            _, sd = estimated_errors(res, s + [i], S)
        except np.linalg.LinAlgError:
            continue
        if (res.std[i] / sd[-1]) ** 2 < standby_tol:
            continue
        s.append(i)
    return s


def hti_clear(res, suspects, threshold=3.0, error_size=None, miss_prob=0.01, S=None):
    """The suspects left once those that test valid are cleared one at a
    time, the one furthest under its threshold first. See `hti_identify`.
    """
    if S is None:
        S = sensitivity_matrix(res)
    s = list(suspects)
    while s:
        e_hat, sigma = estimated_errors(res, s, S)
        if error_size is None:
            nu = np.full(len(s), threshold)
        else:
            std = res.std[s]
            nu = hti_thresholds(sigma, std, error_size, miss_prob, threshold)
        margin = np.abs(e_hat) / sigma - nu
        j = np.argmin(margin)
        if margin[j] > 0:
            break
        del s[j]
    return s


def hti_identify(
    net,
    meas,
    suspect_threshold=2.0,
    threshold=3.0,
    error_size=None,
    miss_prob=0.01,
    standby_tol=STANDBY_TOL,
    zero_injection=None,
):
    """Hypothesis testing identification of bad data.

    After Van Cutsem, Ribbens-Pavella and Mili (IEEE Trans. PAS, 1984).
    The suspects come from `hti_suspects`. Their errors are estimated
    together with `estimated_errors`; the suspect with the smallest
    |e_hat_i| / sd_i is cleared if that ratio is below `threshold`,
    and the rest are estimated again, until every one left is above it.
    Those are removed in one step.

    That is the fixed significance level version. With `error_size` (in
    sd of each meter) the threshold is set per suspect instead, by
    `hti_thresholds`, so that an error of that size is missed with
    probability `miss_prob`; the suspect furthest under its own threshold
    is cleared first. Mili, Van Cutsem and Ribbens-Pavella (IEEE Trans.
    PAS, 1985) call the two versions strategy alpha and strategy beta
    and run beta with 40 sd, 1% and nu capped at 3. Their beta loop drops
    every suspect that tests valid at once; here they are cleared one at
    a time as in the fixed-level loop.

    Unlike `lnr_identify`, the errors are estimated jointly, so an error
    on one meter of a correlated pair does not hide one on the other.
    Returns the removed labels and the estimate without them; `net` gets
    the remaining measurements loaded. `zero_injection` is handled as in
    `lnr_identify`: the virtual rows are never suspects.
    """
    load_measurements(net, meas)
    res = estimate(net, zero_injection=zero_injection)
    S = sensitivity_matrix(res)
    s = hti_suspects(res, suspect_threshold, standby_tol, S)
    s = hti_clear(res, s, threshold, error_size, miss_prob, S)
    removed = list(res.meas_index[s])
    if removed:
        load_measurements(net, meas.drop(removed))
        res = estimate(net, zero_injection=zero_injection)
    return removed, res
