"""Which states a set of protected PMUs pins down, and where to put them.

An attacker who can write every SCADA meter but none of the PMUs can add
any a = H c that is zero on the PMU rows. To first order that leaves the
residual unchanged (see attack.py), so the states the attacker can still
move are those with a nonzero entry in some c in the null space of H_pmu,
the PMU rows of the Jacobian. Bobba et al. (Workshop on Secure Control
Systems, 2010) showed for the DC model that protecting a basic measurement
set is necessary and sufficient to detect these attacks; here that is
H_pmu having full column rank, applied to the AC Jacobian at one point.

Three PMU models are compared:

- "angle": the voltage angle at the bus, as in `pmu_angle_measurements`.
- "phasor": voltage magnitude and angle at the bus.
- "currents": the phasor plus the current phasor at the bus end of every
  branch that touches it. With the branch admittances known, that fixes
  the voltage at each neighbour too.

A zero injection bus (no load, generator or shunt) adds two more rows:
its P and Q injections are known to be zero whatever the meters say, so
the attacker cannot change them either. These are not measurements and
not PMUs; `zero_injection_jacobian` gives their rows, and they are stacked
under H_pmu before the null space is taken.

Current phasors go into H_pmu as real and imaginary parts. The PMU reports
magnitude and angle; the two forms have the same rank wherever I is
nonzero, and the rectangular one has simpler derivatives.

The state order is the estimator's: non-slack angles (rad) by bus, then
every |V| by bus, so a mask from here lines up with `WlsResult.x`.
"""

import copy
from itertools import combinations

import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.topology as top
from pandapower.pypower.makeYbus import makeYbus
from scipy.linalg import null_space
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

PMU_MODELS = ("angle", "phasor", "currents")

# a state counts as pinned when its row of the null space basis is below this
PIN_TOL = 1e-8


def _ppc_with_voltages(net):
    if net.res_bus.empty:
        pp.runpp(net, numba=False)
    ppc = net._ppc
    if len(ppc["bus"]) != len(net.bus):
        # three-winding transformers and similar add internal buses
        raise ValueError("network has buses the PMU model does not map")
    # Bus indices from net.bus (PMU sites, the slack) are used directly as
    # ppc row numbers, which holds only when both run 0..N-1 in the same
    # order. A net with renumbered buses would otherwise give rows for the
    # wrong bus without any error.
    n_buses = len(net.bus)
    if not np.array_equal(net.bus.index, np.arange(n_buses)):
        raise ValueError("net.bus index must be 0..N-1; renumber the buses first")
    lookup = net._pd2ppc_lookups["bus"]
    if not np.array_equal(lookup[:n_buses], np.arange(n_buses)):
        raise ValueError("ppc bus order differs from net.bus order")
    return ppc


def bus_voltages(net):
    """Complex bus voltages of the power flow solution, in bus order."""
    va = np.radians(net.res_bus.va_degree.to_numpy())
    return net.res_bus.vm_pu.to_numpy() * np.exp(1j * va)


def voltage_derivatives(V, slack):
    """dV/dx for x = (non-slack angles, all magnitudes): an N x (2N - 1)
    complex matrix with dV_i/dtheta_i = j V_i and dV_i/d|V_i| = V_i / |V_i|.
    """
    n_buses = len(V)
    angle_buses = [b for b in range(n_buses) if b != slack]
    dV = np.zeros((n_buses, 2 * n_buses - 1), dtype=complex)
    for col, b in enumerate(angle_buses):
        dV[b, col] = 1j * V[b]
    for b in range(n_buses):
        dV[b, n_buses - 1 + b] = V[b] / abs(V[b])
    return dV


def pmu_jacobian(net, buses, model="currents"):
    """Rows of the Jacobian, at the power flow state of `net`, for PMUs on
    `buses` (0-based).

    For "angle" each PMU adds d(theta_k)/dx. "phasor" adds d|V_k|/dx as
    well. "currents" adds, for each branch end at bus k, the derivatives of
    Re(I) and Im(I) with I = Y_f V (or Y_t V at the to end), so
    dI/dx = Y_f dV/dx.
    """
    if model not in PMU_MODELS:
        raise ValueError(f"model must be one of {PMU_MODELS}, got {model!r}")
    ppc = _ppc_with_voltages(net)
    slack = int(net.ext_grid.bus.iloc[0])
    V = bus_voltages(net)
    dV = voltage_derivatives(V, slack)
    rows = []
    if model == "currents":
        _, Yf, Yt = makeYbus(ppc["baseMVA"], ppc["bus"], ppc["branch"])
        f_bus = ppc["branch"][:, 0].real.astype(int)
        t_bus = ppc["branch"][:, 1].real.astype(int)
        dIf = Yf @ dV
        dIt = Yt @ dV
    for k in buses:
        rows.append(np.imag(dV[k] / V[k]))
        if model in ("phasor", "currents"):
            rows.append(np.real(np.conj(V[k]) / abs(V[k]) * dV[k]))
        if model == "currents":
            for dI in [*dIf[f_bus == k], *dIt[t_bus == k]]:
                rows.extend([np.real(dI), np.imag(dI)])
    return np.array(rows).reshape(-1, len(dV[0]))


# elements that make a bus injection nonzero or not known in advance
INJECTING = ("load", "gen", "sgen", "ext_grid", "shunt", "storage", "ward", "xward")


def zero_injection_buses(net):
    """Buses (0-based) with nothing connected but branches."""
    used = set()
    for kind in INJECTING:
        table = getattr(net, kind, None)
        if table is not None and len(table):
            used.update(table.bus[table.in_service].tolist())
    return [b for b in net.bus.index if b not in used]


def zero_injection_jacobian(net, buses):
    """Rows d Re(S_k)/dx and d Im(S_k)/dx for each bus k in `buses`, at the
    power flow state, with S_k = V_k conj(I_k) and I = Ybus V. So
    dS_k = dV_k conj(I_k) + V_k conj(Ybus_k dV).
    """
    ppc = _ppc_with_voltages(net)
    slack = int(net.ext_grid.bus.iloc[0])
    V = bus_voltages(net)
    dV = voltage_derivatives(V, slack)
    Ybus, _, _ = makeYbus(ppc["baseMVA"], ppc["bus"], ppc["branch"])
    I = Ybus @ V
    dI = Ybus @ dV
    rows = []
    for k in buses:
        dS = dV[k] * np.conj(I[k]) + V[k] * np.conj(dI[k])
        rows.extend([np.real(dS), np.imag(dS)])
    return np.array(rows).reshape(-1, len(dV[0]))


def pinned_states(H_pmu, n_states):
    """Boolean mask over the states: True where every c with H_pmu c = 0
    has c_i = 0, so no attack that leaves the PMUs alone can move state i.
    """
    if len(H_pmu) == 0:
        return np.zeros(n_states, dtype=bool)
    N = null_space(H_pmu)
    if N.shape[1] == 0:
        return np.ones(n_states, dtype=bool)
    return np.linalg.norm(N, axis=1) < PIN_TOL


def best_placements(net, n_pmus, model="currents", zero_injection=False):
    """All placements of `n_pmus` PMUs that pin the most states.

    Brute force over every subset of buses, which is 1001 subsets for four
    PMUs on case14. With `zero_injection`, the rows of every zero injection
    bus are added to each placement. Returns (number of states pinned, list
    of bus tuples).
    """
    n_states = 2 * len(net.bus) - 1
    H_zi = np.zeros((0, n_states))
    if zero_injection:
        H_zi = zero_injection_jacobian(net, zero_injection_buses(net))
    best, found = -1, []
    for buses in combinations(net.bus.index, n_pmus):
        H = np.vstack([pmu_jacobian(net, buses, model), H_zi])
        count = int(pinned_states(H, n_states).sum())
        if count > best:
            best, found = count, [buses]
        elif count == best:
            found.append(buses)
    return best, found


def outage_cases(net, solve=True):
    """Every single branch outage (line or transformer) that leaves `net`
    connected, as a list of (kind, index, net with that branch out of
    service and the power flow solved again). A branch whose loss islands a
    bus is left out: the islanded bus has no state to estimate.

    `solve=False` skips the power flow, for `ilp_placements`, which only
    reads the topology. On case57 some outages have no power flow solution
    at the base load.

    pandapower keeps an out of service branch in the ppc with status 0, and
    makeYbus drops it, so PMU current rows for it come out as zero.
    """
    cases = []
    for kind in ("line", "trafo"):
        for idx in getattr(net, kind).index:
            out = copy.deepcopy(net)
            getattr(out, kind).loc[idx, "in_service"] = False
            if nx.number_connected_components(top.create_nxgraph(out)) > 1:
                continue
            if solve:
                pp.runpp(out, numba=False)
            cases.append((kind, idx, out))
    return cases


def robust_placements(nets, n_pmus, model="currents", zero_injection=False):
    """Placements of `n_pmus` PMUs that pin every state in each of `nets`,
    for instance the base case plus its `outage_cases`.

    The rows of each single-bus PMU are worked out once per network and
    stacked per placement, so the search costs one null space per placement
    and network, and stops at the first network a placement fails.
    """
    n_states = 2 * len(nets[0].bus) - 1
    rows, zi = [], []
    for net in nets:
        rows.append({b: pmu_jacobian(net, [b], model) for b in net.bus.index})
        if zero_injection:
            zi.append(zero_injection_jacobian(net, zero_injection_buses(net)))
        else:
            zi.append(np.zeros((0, n_states)))
    found = []
    for buses in combinations(nets[0].bus.index, n_pmus):
        if all(
            pinned_states(np.vstack([*(r[b] for b in buses), z]), n_states).all()
            for r, z in zip(rows, zi)
        ):
            found.append(buses)
    return found


def pmu_loss_placements(nets, n_pmus, model="currents", zero_injection=False):
    """Placements of `n_pmus` PMUs that still pin every state in each of
    `nets` after any one of the PMUs is lost.

    A lost PMU here is one whose rows can't be trusted: out of service, or
    taken over so its values are no longer protected. Either way its rows
    leave H_pmu, so a placement survives when every subset of n_pmus - 1
    of its buses pins everything on its own. Pass [net] for the base case
    alone, or the base case plus `outage_cases` to ask for both at once.
    """
    if n_pmus < 2:
        raise ValueError("need at least two PMUs to lose one")
    full = robust_placements(nets, n_pmus - 1, model, zero_injection)
    survivors = set(full)
    return [
        buses
        for buses in combinations(nets[0].bus.index, n_pmus)
        if all(rest in survivors for rest in combinations(buses, n_pmus - 1))
    ]


def _channel_loss_ok(pmu_rows, H_zi):
    # A lost channel takes two rows, D, out of H = QR. What is left has full
    # column rank when I - Q_D Q_D' is nonsingular, Q_D being those rows of
    # Q, so one QR serves every channel instead of a null space each.
    H = np.vstack([*pmu_rows, H_zi])
    if not pinned_states(H, H.shape[1]).all():
        return False
    Q = np.linalg.qr(H)[0]
    start = 0
    for block in pmu_rows:
        # two rows for the voltage phasor, then two per channel
        for row in range(start + 2, start + len(block), 2):
            Q_D = Q[row : row + 2]
            if np.linalg.eigvalsh(np.eye(2) - Q_D @ Q_D.T)[0] < PIN_TOL:
                return False
        start += len(block)
    return True


def survives_channel_loss(net, buses, zero_injection=False):
    """True when current PMUs on `buses` still pin every state after any one
    of them loses any one of its current channels, with its voltage phasor
    and other currents kept.
    """
    zi = zero_injection_buses(net) if zero_injection else []
    rows = [pmu_jacobian(net, [b]) for b in buses]
    return _channel_loss_ok(rows, zero_injection_jacobian(net, zi))


def channel_loss_placements(net, n_pmus, zero_injection=False):
    """Placements of `n_pmus` current PMUs that pass `survives_channel_loss`,
    by brute force over every subset of buses.
    """
    zi = zero_injection_buses(net) if zero_injection else []
    H_zi = zero_injection_jacobian(net, zi)
    rows = {b: pmu_jacobian(net, [b]) for b in net.bus.index}
    return [
        buses
        for buses in combinations(net.bus.index, n_pmus)
        if _channel_loss_ok([rows[b] for b in buses], H_zi)
    ]


def branch_counts(net):
    """N with N[i, j] = number of in-service lines and transformers between
    buses i and j, so parallel circuits count one each.
    """
    N = np.zeros((len(net.bus), len(net.bus)), dtype=int)
    for kind, a, b in (("line", "from_bus", "to_bus"), ("trafo", "hv_bus", "lv_bus")):
        branches = getattr(net, kind)
        branches = branches[branches.in_service]
        for i, j in branches[[a, b]].to_numpy():
            N[i, j] += 1
            N[j, i] += 1
    return N


def coverage_matrix(net):
    """A with A[i, j] = 1 when bus j is bus i or one of its neighbours over
    an in-service line or transformer, so a current PMU on bus j fixes the
    voltage at bus i.
    """
    return ((np.eye(len(net.bus)) + branch_counts(net)) > 0).astype(int)


def ilp_placements(
    net,
    max_solutions=1,
    zero_injection=False,
    outages=(),
    redundancy=1,
    channel_loss=False,
):
    """Fewest current PMUs that fix every bus voltage, as a 0-1 integer
    program: minimise sum(x) subject to A x >= 1, with A from
    `coverage_matrix`.

    This is the topological rule (a bus is seen when it or a neighbour has
    a PMU), not the rank test of `best_placements`, so it needs no power
    flow and no subset search and runs on cases where brute force can't.
    After the first optimum, each one found is cut off with
    sum(x over its buses) <= k - 1 and the program solved again, up to
    `max_solutions` placements of the same size. Returns (k, list of bus
    tuples).

    With `zero_injection`, each zero injection bus k gives one more
    equation, Ybus_k V = 0, over k and its neighbours S_k. A binary z_ki
    for each i in S_k says that equation is the one used for V_i, so bus i
    needs (A x)_i + sum_k z_ki >= 1, and each equation is used at most
    once: sum_i z_ki <= 1. The z_ki = 1 pairs are then a matching between
    the buses no PMU sees and the zero injection equations, which is the
    condition for that block of Ybus to have full column rank for all but
    special values of the admittances (structural rank). So this is the
    rank test of `best_placements` with `zero_injection`, short of such
    coincidences. `zero_injection` may also be a list of buses, to choose
    the zero injection buses instead of taking `zero_injection_buses`.

    `outages` is a list of copies of `net` with a branch out of service,
    such as the nets from `outage_cases`. The same x must see every bus in
    each of them as well, so each adds its own A x >= 1 rows, and with
    zero injections its own z, since the matching can differ from one
    topology to the next. This is the integer form of `robust_placements`.

    `redundancy` = 2 asks for every bus to be seen by two PMUs, A x >= 2,
    so losing any one PMU still leaves every bus seen: the integer form of
    `pmu_loss_placements`. With zero injections that is not enough, as the
    matching has to hold with each PMU removed in turn. So there each bus
    j gets a block of its own: A with column j zeroed, and its own z. The
    block is written for every bus, not only the chosen ones, since with
    x_j = 0 it is the same as the block with nothing lost. That is n_buses
    times the z of `redundancy` = 1, and n_buses times again with
    `outages`. Losing two or more PMUs with zero injections is not
    covered.

    `channel_loss` asks for every bus to stay seen when one PMU loses one
    current channel, the integer form of `channel_loss_placements`. A PMU
    on bus i still measures V_i, and otherwise bus i needs two channels
    that reach it: 2 x_i + sum_j n_ij x_j >= 2, with n_ij the number of
    branches between i and j. Not covered with zero injections.
    """
    if redundancy < 1:
        raise ValueError(f"redundancy must be at least 1, got {redundancy}")
    if redundancy > 2 and zero_injection:
        raise ValueError("redundancy above 2 does not cover zero injections")
    if channel_loss and zero_injection:
        raise ValueError("channel_loss does not cover zero injections")
    n_buses = len(net.bus)
    if zero_injection is True:
        zero_injection = zero_injection_buses(net)
    lost = [None]
    if zero_injection and redundancy == 2:
        lost += list(range(n_buses))
        redundancy = 1
    blocks = []  # per network and lost PMU: (A, (zero injection bus, bus) pairs)
    for each in [net, *outages]:
        A = coverage_matrix(each)
        pairs = []
        for k in zero_injection or ():
            pairs.extend((k, i) for i in np.flatnonzero(A[k]))
        for j in lost:
            A_j = A
            if j is not None:
                A_j = A.copy()
                A_j[:, j] = 0
            blocks.append((A_j, pairs))
    n_vars = n_buses + sum(len(p) for _, p in blocks)
    # columns: x (one per bus), then each network's z in turn. Sparse, as
    # case300 has 411 outages, each with its own z.
    cons, col = [], n_buses
    for A, pairs in blocks:
        z_cols = np.arange(col, col + len(pairs))
        col += len(pairs)
        a_rows, a_cols = np.nonzero(A)
        rows = np.concatenate([a_rows, [i for _, i in pairs]])
        cols = np.concatenate([a_cols, z_cols])
        seen = coo_array((np.ones(len(rows)), (rows, cols)), (n_buses, n_vars))
        cons.append(LinearConstraint(seen.tocsr(), redundancy, np.inf))
        zi = sorted({k for k, _ in pairs})
        if zi:
            once_rows = [zi.index(k) for k, _ in pairs]
            shape = (len(zi), n_vars)
            once = coo_array((np.ones(len(pairs)), (once_rows, z_cols)), shape)
            cons.append(LinearConstraint(once.tocsr(), -np.inf, 1))
    if channel_loss:
        for each in [net, *outages]:
            reach = 2 * np.eye(n_buses) + branch_counts(each)
            cons.append(LinearConstraint(coo_array(reach).tocsr(), 2, np.inf))
    cost = np.zeros(n_vars)
    cost[:n_buses] = 1
    found, size = [], None
    while len(found) < max_solutions:
        out = milp(
            cost,
            constraints=cons,
            integrality=np.ones(n_vars),
            bounds=Bounds(0, 1),
        )
        if out.status == 2:  # no placement of this size left
            break
        if not out.success:
            raise RuntimeError(f"MILP failed: {out.message}")
        buses = tuple(int(b) for b in np.flatnonzero(out.x[:n_buses] > 0.5))
        if size is None:
            size = len(buses)
        elif len(buses) > size:
            break
        found.append(buses)
        cut = np.zeros(n_vars)
        cut[list(buses)] = 1
        cons.append(LinearConstraint(cut, -np.inf, size - 1))
    return size, found
