"""Security index: the fewest meters a stealthy attack on one meter needs.

Sandberg, Teixeira and Johansson ("On Security Indices for State
Estimators in Power Networks", KTH, 2010) define, for meter k and a
linear model z = H x + e,

    alpha_k = min_c ||H c||_0   subject to   H_k c = 1,

the number of meters an attacker has to write to change meter k by a
stealthy a = H c (attack.py). A critical measurement has alpha_k = 1. They
called the problem hard and reported bounds; Hendrickx et al.
(arXiv:1204.6174) later showed it is NP-hard in general. At case14 size it
solves as a small mixed integer program: one binary y_i per meter,
|H_i c| <= M y_i, minimise the sum of y.

Rows the attacker cannot write (zero injection rows, protected PMUs) are
added as H_p c = 0.
"""

import numpy as np
from pandapower.pypower.makeBdc import makeBdc
from scipy.linalg import null_space
from scipy.optimize import Bounds, LinearConstraint, milp

from gridbad.placement import _ppc_with_voltages

# |H_i c| above this, on rows scaled to a largest entry of 1, counts as touched
TOUCH_TOL = 1e-6


def dc_jacobian(net):
    """DC H with P flow at both ends of every branch, then P injection at
    every bus, slack angle column removed.

    This is the meter set Sandberg et al. use for case14: 2 x 20 + 14 = 54
    rows, 13 states. Flows come from pypower's B_f (1 / (x tap) per
    branch); the far end is the negative, since the DC model has no losses.
    """
    ppc = _ppc_with_voltages(net)
    Bbus, Bf, *_ = makeBdc(ppc["bus"], ppc["branch"])
    Bf = Bf.toarray()
    H = np.vstack([Bf, -Bf, Bbus.toarray()])
    slack = int(np.flatnonzero(ppc["bus"][:, 1] == 3)[0])
    return np.delete(H, slack, axis=1)


def _scaled(H):
    peak = np.abs(H).max(axis=1, keepdims=True)
    peak[peak == 0] = 1.0
    return H / peak


def security_index(H, k, protected=(), big_m=1e3):
    """alpha_k for row k of H, and the attack a = H c that reaches it.

    Rows in `protected` must stay unchanged. Each row of H is scaled to a
    largest entry of 1 first, which leaves the zero pattern of H c alone
    and puts every |H_i c| on one scale for the big-M bound. The answer is
    exact among attacks with every |H_i c| <= big_m times |H_k c| on the
    scaled rows; an attack that needs a larger ratio is missed and the
    index can come out too high. Re-running with a larger big_m shows
    whether that happened (security_index.py does). Too large a big_m runs
    into the solver's integrality tolerance instead (1e5 on the case14 DC
    set), which raises.

    Returns (alpha, a) with a in H's own units and a_k = 1, or (inf, None)
    when no stealthy attack changes meter k.
    """
    Hs = _scaled(np.asarray(H, dtype=float))
    m, n = Hs.shape
    protected = sorted(set(protected))
    if k in protected:
        return np.inf, None
    free = [i for i in range(m) if i not in protected]
    nf = len(free)
    # variables: c (n, free sign), then y (nf, binary)
    pad = np.zeros((1, nf))
    cons = [
        LinearConstraint(np.hstack([Hs[[k]], pad]), 1, 1),
        LinearConstraint(np.hstack([Hs[free], -big_m * np.eye(nf)]), -np.inf, 0),
        LinearConstraint(np.hstack([-Hs[free], -big_m * np.eye(nf)]), -np.inf, 0),
    ]
    if protected:
        zeros = np.zeros((len(protected), nf))
        cons.append(LinearConstraint(np.hstack([Hs[protected], zeros]), 0, 0))
    out = milp(
        np.r_[np.zeros(n), np.ones(nf)],
        constraints=cons,
        integrality=np.r_[np.zeros(n), np.ones(nf)],
        bounds=Bounds(
            np.r_[np.full(n, -np.inf), np.zeros(nf)],
            np.r_[np.full(n, np.inf), np.ones(nf)],
        ),
    )
    if out.status == 2:  # infeasible
        return np.inf, None
    if not out.success:
        raise RuntimeError(f"MILP failed: {out.message}")
    # Re-solve c on the support the MILP chose, so rows with y = 0 are zero
    # to rounding and not just to the solver's tolerance. On an
    # ill-conditioned H the MILP can accept a direction that is only nearly
    # in the null space of those rows; that raises here instead of
    # returning a count for an attack that does not exist.
    y = out.x[n:]
    still = [free[i] for i in np.flatnonzero(y < 0.5)] + protected
    N = null_space(Hs[still], rcond=1e-9) if still else np.eye(n)
    g = Hs[k] @ N
    if N.size == 0 or np.abs(g).max() < TOUCH_TOL:
        raise RuntimeError("MILP support does not admit an attack on meter k")
    c = N @ g / (g @ g)
    a_scaled = Hs @ c
    touched = np.abs(a_scaled) > TOUCH_TOL
    alpha = int(touched.sum())
    if alpha > round(out.fun):
        raise RuntimeError(f"MILP count {out.fun:.3f} but {alpha} meters move")
    a = np.where(touched, np.asarray(H, dtype=float) @ c, 0.0)
    return alpha, a / a[k]


def security_indices(H, protected=(), big_m=1e3):
    """alpha_k for every row of H (inf for protected rows)."""
    return np.array(
        [security_index(H, k, protected, big_m)[0] for k in range(len(H))],
        dtype=float,
    )


def weakest(alphas):
    """(lowest finite index, how many meters have it), or (inf, 0)."""
    finite = alphas[np.isfinite(alphas)]
    if finite.size == 0:
        return np.inf, 0
    low = finite.min()
    return low, int((finite == low).sum())


def greedy_protection(H, budget, protected=(), big_m=1e3):
    """Pick meters to protect, one at a time, to raise the lowest index.

    Kim and Poor (IEEE TSG 2(2), 2011) pose choosing which meters to make
    immune as a combinatorial problem and use a greedy pick. This one
    scores a candidate by the security indices left after protecting it:
    the higher the lowest index the better, and on a tie, the fewer meters
    at that index. Only meters in the support of the attacks
    security_index returns for the weakest meters are tried: protecting a
    meter outside all of them leaves each of those attacks standing, so
    no weakest meter's index changes and the score cannot improve. Indices
    never fall when a meter is added to the protected set, so the best
    score over all meters is always reached by one of the candidates. By
    the same argument, trying candidate j only re-solves the weakest
    meters whose attack uses j; the full set of indices is solved only
    when none of the weakest meters is left. A tie keeps the lower row
    number.

    Stops early once no meter can be attacked. Returns a list of
    (meter, lowest index, meters at it) after each pick.
    """
    H = np.asarray(H, dtype=float)
    chosen = sorted(set(protected))
    steps = []
    for _ in range(budget):
        alphas = security_indices(H, chosen, big_m)
        low, _ = weakest(alphas)
        if not np.isfinite(low):
            break
        weak = np.flatnonzero(alphas == low)
        support = {
            k: set(np.flatnonzero(security_index(H, k, chosen, big_m)[1])) for k in weak
        }
        best = None
        for j in sorted(set().union(*support.values())):
            # A weakest meter whose attack avoids j keeps it, so only the
            # ones whose attack uses j are solved again.
            new = sorted(chosen + [j])
            left = sum(
                1
                for k in weak
                if k != j
                and (j not in support[k] or security_index(H, k, new, big_m)[0] == low)
            )
            if left:
                score = (low, -left)
            else:
                low_j, count_j = weakest(security_indices(H, new, big_m))
                score = (low_j, -count_j)
            if best is None or score > best[0]:
                best = (score, j)
        (low_j, neg_count), j = best
        chosen = sorted(chosen + [j])
        steps.append((j, low_j, -neg_count))
    return steps
