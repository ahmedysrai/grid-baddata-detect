import copy
from itertools import combinations

import numpy as np
import pandapower.networks as pn
import pytest
from pandapower.estimation.algorithm.matrix_base import BaseAlgebra
from pandapower.estimation.state_estimation import StateEstimation
from scipy.linalg import null_space

from gridbad.measurements import full_measurement_set, load_measurements
from gridbad.security import (
    brute_force_indices,
    dc_jacobian,
    greedy_protection,
    qv_jacobian,
    security_index,
    security_indices,
    weakest,
    weakest_attacks,
)

# Sandberg, Teixeira and Johansson (KTH, 2010), eq. (8): four buses, lines
# 1-2, 1-3, 2-4 with X = 1, bus 1 the reference, states (d2, d3, d4).
# Rows: P1 injection, P12, P21, P24, P13.
SANDBERG_4BUS = np.array(
    [[-1, -1, 0], [-1, 0, 0], [1, 0, 0], [1, 0, -1], [0, -1, 0]], dtype=float
)


def test_matches_sandberg_table_1():
    np.testing.assert_array_equal(security_indices(SANDBERG_4BUS), [2, 3, 3, 1, 2])


def test_brute_force_matches_sandberg_and_caps():
    np.testing.assert_array_equal(
        brute_force_indices(SANDBERG_4BUS, 3), [2, 3, 3, 1, 2]
    )
    # max_size 1 only finds the critical P24; the rest read "more than 1"
    np.testing.assert_array_equal(
        brute_force_indices(SANDBERG_4BUS, 1), [2, 2, 2, 1, 2]
    )
    out = brute_force_indices(SANDBERG_4BUS, 3, protected=[4])
    np.testing.assert_array_equal(out, [3, 3, 3, 1, np.inf])


def test_brute_force_finds_what_a_small_big_m_misses():
    H = np.array([[1, -1], [0, 1], [1, -(1 - 1e-5)], [1, -(1 - 1e-5)]])
    assert brute_force_indices(H, 3)[0] == 2


def test_attack_is_in_range_of_h_and_hits_meter_k():
    H = dc_jacobian(pn.case14())
    alpha, a = security_index(H, 18)
    c = np.linalg.lstsq(H, a, rcond=None)[0]
    np.testing.assert_allclose(H @ c, a, atol=1e-9)
    assert a[18] == 1.0
    assert np.count_nonzero(a) == alpha


def test_protecting_p13_raises_p1_index():
    # With P13 fixed, d3 = 0, so moving P1 moves P12 and P21 too; d4 can
    # follow d2 to keep P24 still. Worked by hand: 3 meters.
    assert security_index(SANDBERG_4BUS, 0, protected=[4])[0] == 3
    assert security_index(SANDBERG_4BUS, 3, protected=[3])[0] == np.inf


def test_no_smaller_attack_on_case14_dc():
    # The lowest index on the 54-meter set is 4 (around the 7-8
    # transformer). Check every set of 3 meters: none has an attack that
    # leaves all other rows still.
    H = dc_jacobian(pn.case14())
    alphas = security_indices(H)
    assert alphas.min() == 4
    for S in combinations(range(len(H)), 3):
        rest = np.delete(H, S, axis=0)
        N = null_space(rest)
        assert N.size == 0 or np.abs(H[list(S)] @ N).max() < 1e-9


def test_small_big_m_misses_a_large_ratio_attack():
    # Zeroing the two copies of row 2 needs |H_1 c| = 1e5 for H_0 c = 1.
    H = np.array([[1, -1], [0, 1], [1, -(1 - 1e-5)], [1, -(1 - 1e-5)]])
    assert security_index(H, 0, big_m=1e3)[0] == 3
    assert security_index(H, 0, big_m=1e6)[0] == 2


def test_large_big_m_raises_instead_of_miscounting():
    # At M = 1e5 HiGHS's integrality tolerance lets a y round to 0 while
    # its row still moves by up to 0.1, so the MILP picks a support that
    # has no exact attack. That has to raise, not return a count.
    H = dc_jacobian(pn.case14())
    with pytest.raises(RuntimeError, match="does not admit"):
        security_indices(H, big_m=1e5)


def _best_score(H, protected):
    scores = []
    for j in range(len(H)):
        if j in protected:
            continue
        low, count = weakest(security_indices(H, sorted(protected + [j])))
        scores.append((low, -count))
    return max(scores)


def _ring_dc():
    # Six buses in a ring with a 1-4 chord, all X = 1, bus 1 the
    # reference. P flow at both ends of every line, then P injection.
    lines = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)]
    A = np.zeros((len(lines), 6))
    for i, (f, t) in enumerate(lines):
        A[i, f], A[i, t] = 1, -1
    return np.vstack([A, -A, A.T @ A])[:, 1:]


def test_greedy_step_matches_trying_every_meter():
    # The full search tries every meter; the greedy one only the attack
    # supports. On the ring, also from a start with two meters protected.
    ring = _ring_dc()
    for H, start in [(SANDBERG_4BUS, []), (ring, []), (ring, [0, 14])]:
        (_, low, count), *_ = greedy_protection(H, 1, protected=start)
        assert (low, -count) == _best_score(H, start)


def test_greedy_reaches_full_protection_at_rank():
    # Once the protected rows have rank n, H c = 0 there forces c = 0, so
    # nothing can be attacked; with fewer than n rows a nonzero c exists.
    steps = greedy_protection(SANDBERG_4BUS, 5)
    assert len(steps) == 3
    assert steps[-1][1] == np.inf
    assert all(np.isfinite(s[1]) for s in steps[:-1])
    lows = [s[1] for s in steps]
    assert lows == sorted(lows)


def test_weakest_counts_ties_and_ignores_protected():
    assert weakest(np.array([3, np.inf, 2, 2])) == (2, 2)
    assert weakest(np.array([np.inf, np.inf])) == (np.inf, 0)


def test_weakest_attacks_on_sandberg_and_two_blocks():
    # P24 is critical in the four-bus case, so its attack is itself.
    assert weakest_attacks(SANDBERG_4BUS) == (1, [(3,)])
    # Two states measured twice each: four meters at index 2, two attacks.
    H = np.array([[1, 0], [2, 0], [0, 1], [0, 3]], dtype=float)
    assert weakest_attacks(H) == (2, [(0, 1), (2, 3)])
    assert weakest_attacks(SANDBERG_4BUS, protected=[0, 3, 4]) == (np.inf, [])


def test_case14_dc_weakest_attack_is_the_transformer_to_bus_8():
    # Bus 8 hangs off bus 7 by one transformer, so moving its angle moves
    # the flow at both ends and the two bus injections: one attack, four
    # meters: rows 18 and 38 are branch 7-8 at both ends (20 branches, the
    # transformers after the lines), 46 and 47 the injections at buses 7
    # and 8.
    low, attacks = weakest_attacks(dc_jacobian(pn.case14()))
    assert low == 4
    assert attacks == [(18, 38, 46, 47)]


def test_qv_jacobian_is_the_estimators_dq_dv_at_flat_start(case14_pf):
    net = copy.deepcopy(case14_pf)
    meas = full_measurement_set(net)
    load_measurements(net, meas)
    se = StateEstimation(net, algorithm="wls")
    se.estimate()
    n_buses = len(net.bus)
    flat = np.r_[np.zeros(n_buses - 1), np.ones(n_buses)]
    H_ac = BaseAlgebra(se.solver.eppci).create_hx_jacobian(flat).toarray()
    H_ac = H_ac[:, n_buses - 1 :]  # the |V| columns
    H = qv_jacobian(net)
    # rows of H: Q bus, Q branch (lines then transformers), |V| bus
    first = {"bus": 0, "line": n_buses, "trafo": n_buses + len(net.line)}
    checked = 0
    for i, row in enumerate(meas.loc[se.solver.pp_meas_indices].itertuples()):
        if row.meas_type == "v":
            mine = H[n_buses + len(net.line) + len(net.trafo) + row.element]
        elif row.meas_type == "q":
            # pandapower flips the measured bus value to generator
            # convention, so its rows have the same sign as these
            mine = H[first[row.element_type] + row.element]
        else:
            continue
        np.testing.assert_allclose(H_ac[i], mine, atol=1e-9)
        checked += 1
    assert checked == 48


def test_case14_qv_weakest_attack_is_bus_8_voltage():
    # The same leaf as on the P side, plus the |V| meter at bus 8: Q
    # injection at buses 7 and 8 (rows 6, 7), Q on transformer 7-8 (row
    # 14 + 18) and |V| bus 8 (row 34 + 7).
    low, attacks = weakest_attacks(qv_jacobian(pn.case14()))
    assert low == 4
    assert attacks == [(6, 7, 32, 41)]


def test_case14_qv_first_pick_is_bus_7_injection():
    # Protecting Q injection at bus 7 (row 6) breaks the bus 8 attack and
    # leaves 29 meters at 6, the same lowest index and count that
    # security_index.py gives for QV 48 with that meter protected. Q
    # injection at bus 8 (row 7) scores the same; a tie keeps the lower row.
    ((j, low, count),) = greedy_protection(qv_jacobian(pn.case14()), 1)
    assert (j, low, count) == (6, 6, 29)
