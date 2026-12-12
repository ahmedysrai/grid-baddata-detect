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
from gridbad.wls import estimate

# S_ii below this counts as zero. With m = n on case14, where every
# measurement is critical, rounding left all S_ii below 2e-14.
CRITICAL_TOL = 1e-10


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


def normalised_residuals(res):
    """|r_i| / sqrt(Omega_ii), NaN for critical measurements."""
    s_ii = sensitivity_diagonal(res)
    rn = np.full(res.n_meas, np.nan)
    ok = s_ii > CRITICAL_TOL
    rn[ok] = np.abs(res.residual[ok]) / (res.std[ok] * np.sqrt(s_ii[ok]))
    return rn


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


def lnr_identify(net, meas, threshold=3.0, max_removals=10):
    """Repeat estimate, find the largest normalised residual, drop it.

    Stops when the largest one is at or below `threshold`. Returns the
    index labels of the removed rows of `meas`, in the order removed, and
    the last estimate. `net` gets the remaining measurements loaded.
    Critical measurements are never removed, because they are never
    flagged.
    """
    removed = []
    current = meas
    for _ in range(max_removals + 1):
        load_measurements(net, current)
        res = estimate(net)
        rn = normalised_residuals(res)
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


def estimated_errors(res, suspects):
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
    redundancy allows.
    """
    s = np.asarray(suspects)
    w = 1.0 / res.std**2
    G = res.H.T @ (w[:, None] * res.H)
    Hs = res.H[s]
    S_ss = np.eye(len(s)) - Hs @ np.linalg.solve(G, Hs.T) * w[s]
    if np.linalg.cond(S_ss) > 1.0 / CRITICAL_TOL:
        raise np.linalg.LinAlgError("S_ss is singular for this suspect set")
    e_hat = np.linalg.solve(S_ss, res.residual[s])
    var = np.diag(np.linalg.solve(S_ss, np.diag(res.std[s] ** 2)))
    return e_hat, np.sqrt(var)


def hti_identify(net, meas, suspect_threshold=2.0, threshold=3.0):
    """Hypothesis testing identification with a fixed significance level.

    After Van Cutsem, Ribbens-Pavella and Mili (IEEE Trans. PAS, 1984).
    The suspects are the meters with r_N above `suspect_threshold`, taken
    in order of r_N and skipping any that would make S_ss singular (the
    second meter of a critical pair, for one). Their errors are estimated
    together with `estimated_errors`; the suspect with the smallest
    |e_hat_i| / sd_i is cleared if that ratio is below `threshold`,
    and the rest are estimated again, until every one left is above it.
    Those are removed in one step. The paper also gives a version that
    fixes the miss probability for a given error size; that one is not
    done here.

    Unlike `lnr_identify`, the errors are estimated jointly, so an error
    on one meter of a correlated pair does not hide one on the other.
    Returns the removed labels and the estimate without them; `net` gets
    the remaining measurements loaded.
    """
    load_measurements(net, meas)
    res = estimate(net)
    rn = np.nan_to_num(normalised_residuals(res), nan=0.0)
    s = []
    for i in np.argsort(-rn, kind="stable"):
        if rn[i] <= suspect_threshold:
            break
        try:
            estimated_errors(res, s + [i])
        except np.linalg.LinAlgError:
            continue
        s.append(i)
    while s:
        e_hat, sigma = estimated_errors(res, s)
        t = np.abs(e_hat) / sigma
        j = np.argmin(t)
        if t[j] > threshold:
            break
        del s[j]
    removed = list(res.meas_index[s])
    if removed:
        load_measurements(net, meas.drop(removed))
        res = estimate(net)
    return removed, res
