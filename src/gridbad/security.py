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

from itertools import combinations

import numpy as np
from pandapower.pypower.makeBdc import makeBdc
from pandapower.pypower.makeYbus import makeYbus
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


def qv_jacobian(net):
    """Decoupled Q-V H for this repo's reactive meters: Q injection at every
    bus, Q at the from end of every branch, then |V| at every bus. States
    are the N bus voltage magnitudes, slack included.

    This is the dQ/d|V| block of the AC Jacobian at a flat start (all
    |V| = 1, all angles 0), with the dQ/dtheta block dropped, which is
    the reactive half of the fast decoupled model. At theta = 0 the G sin
    terms vanish, so with B = Im(Ybus) and B_f = Im(Y_f)

        Q = -V * (B V),        dQ/dV   = -B - diag(B 1)
        Q_f = -V_f * (B_f V),  dQ_f/dV = -B_f - diag(B_f 1) on the from bus

    in generator convention, as in pandapower's estimator, which flips the
    load convention bus values before it solves. Unlike the P-theta
    side, B 1 is not zero: line charging, shunts and off-nominal taps put
    something on the diagonal.
    """
    ppc = _ppc_with_voltages(net)
    Ybus, Yf, _ = makeYbus(ppc["baseMVA"], ppc["bus"], ppc["branch"])
    B = Ybus.toarray().imag
    Bf = Yf.toarray().imag
    n_buses = len(B)
    f_bus = ppc["branch"][:, 0].real.astype(int)
    dQ = -B - np.diag(B.sum(axis=1))
    dQf = -Bf
    dQf[np.arange(len(f_bus)), f_bus] -= Bf.sum(axis=1)
    return np.vstack([dQ, dQf, np.eye(n_buses)])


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


def brute_force_indices(H, max_size, protected=(), tol=TOUCH_TOL):
    """alpha_k by trying every set of up to max_size meters, as a check on
    the MILP.

    For each set S of unprotected rows, any c in the null space of the
    other rows writes only meters in S, so every meter of S that such a c
    moves has alpha_k <= |S|. Going up in |S| gives the exact alpha_k when
    it is at most max_size, and max_size + 1 (meaning "more than
    max_size") otherwise. Protected rows get inf. There is no big-M here,
    so wherever this is exact it shows whether the MILP's bound was too
    tight. C(m, max_size) null spaces: max_size 4 on the 54-meter case14
    set is about 340 000.
    """
    Hs = _scaled(np.asarray(H, dtype=float))
    m = len(Hs)
    protected = set(protected)
    free = [i for i in range(m) if i not in protected]
    out = np.full(m, max_size + 1.0)
    out[list(protected)] = np.inf
    todo = set(free)
    for size in range(1, max_size + 1):
        for S in combinations(free, size):
            if todo.isdisjoint(S):
                continue
            rest = np.delete(Hs, S, axis=0)
            N = null_space(rest, rcond=1e-9)
            if N.size == 0:
                continue
            moved = np.abs(Hs[list(S)] @ N).max(axis=1) > tol
            for k in np.asarray(S)[moved]:
                if k in todo:
                    out[k] = size
                    todo.discard(k)
        if not todo:
            break
    return out


def weakest(alphas):
    """(lowest finite index, how many meters have it), or (inf, 0)."""
    finite = alphas[np.isfinite(alphas)]
    if finite.size == 0:
        return np.inf, 0
    low = finite.min()
    return low, int((finite == low).sum())


def weakest_attacks(H, protected=(), big_m=1e3):
    """The lowest index and the distinct attacks that reach it.

    Each meter at the lowest index gets the attack security_index returns
    for it; meters that share an attack share its support, so the list
    is those supports with repeats removed, each a sorted tuple of rows.
    Every meter in a support has an index no higher than its size, so a
    support of the lowest size is exactly a set of weakest meters. When
    several attacks of that size reach one meter, only the one the MILP
    returned is listed. Returns (inf, []) when nothing can be attacked.
    """
    H = np.asarray(H, dtype=float)
    found = [security_index(H, k, protected, big_m) for k in range(len(H))]
    low, _ = weakest(np.array([f[0] for f in found], dtype=float))
    if not np.isfinite(low):
        return low, []
    supports = {tuple(np.flatnonzero(a).tolist()) for alpha, a in found if alpha == low}
    return low, sorted(supports)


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
    the same argument, trying candidate j only re-solves the meters whose
    attack uses j. A tie keeps the lower row number.

    Stops early once no meter can be attacked. Returns a list of
    (meter, lowest index, meters at it) after each pick.
    """
    H = np.asarray(H, dtype=float)
    chosen = sorted(set(protected))
    steps = []
    for _ in range(budget):
        alphas = np.full(len(H), np.inf)
        support = {}
        for k in range(len(H)):
            alphas[k], a = security_index(H, k, chosen, big_m)
            if a is not None:
                support[k] = set(np.flatnonzero(a).tolist())
        low, _ = weakest(alphas)
        if not np.isfinite(low):
            break
        weak = np.flatnonzero(alphas == low)
        best = None
        for j in sorted(set().union(*(support[k] for k in weak))):
            # A meter whose attack avoids j keeps its index once j is
            # protected, so only the meters whose attack uses j are solved
            # again.
            new = sorted(chosen + [j])
            after = alphas.copy()
            for k, used in support.items():
                if j in used:
                    after[k] = security_index(H, k, new, big_m)[0]
            low_j, count_j = weakest(after)
            score = (low_j, -count_j)
            if best is None or score > best[0]:
                best = (score, j)
        (low_j, neg_count), j = best
        chosen = sorted(chosen + [j])
        steps.append((j, low_j, -neg_count))
    return steps
