import copy
from itertools import combinations

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pytest
from pandapower.toolbox import reindex_buses

from gridbad.measurements import full_measurement_set, load_measurements
from gridbad.placement import (
    best_placements,
    channel_loss_placements,
    ilp_placements,
    outage_cases,
    pinned_states,
    pmu_jacobian,
    pmu_loss_placements,
    robust_placements,
    survives_channel_loss,
    zero_injection_buses,
    zero_injection_jacobian,
)
from gridbad.wls import estimate

N_STATES = 27  # 14 magnitudes, 13 angles


def state_index(bus, quantity):
    # same layout as attack.state_position with the slack at bus 0
    return bus - 1 if quantity == "va" else 13 + bus


def states_of(buses):
    out = {state_index(b, "vm") for b in buses}
    return out | {state_index(b, "va") for b in buses if b != 0}


def pinned(net, buses, model):
    H = pmu_jacobian(net, buses, model)
    return set(np.flatnonzero(pinned_states(H, N_STATES)))


def neighbours(net):
    adj = {b: {b} for b in net.bus.index}
    pairs = [*net.line[["from_bus", "to_bus"]].values]
    pairs += [*net.trafo[["hv_bus", "lv_bus"]].values]
    for a, b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def test_angle_pmu_pins_only_its_own_angle(case14_pf):
    assert pinned(case14_pf, [13], "angle") == {state_index(13, "va")}


def test_phasor_pmu_pins_angle_and_magnitude(case14_pf):
    assert pinned(case14_pf, [13], "phasor") == states_of([13])


def test_current_pmu_on_slack_pins_neighbours(case14_pf):
    # the slack angle is not a state, its magnitude is
    assert pinned(case14_pf, [0], "currents") == states_of([0, 1, 4])


@pytest.mark.parametrize("n_pmus", [2, 3])
def test_current_pmus_pin_exactly_the_covered_buses(case14_pf, n_pmus):
    adj = neighbours(case14_pf)
    for buses in combinations(range(14), n_pmus):
        covered = set().union(*(adj[b] for b in buses))
        assert pinned(case14_pf, buses, "currents") == states_of(covered), buses


def test_four_current_pmus_needed_on_case14(case14_pf):
    best3, _ = best_placements(case14_pf, 3)
    best4, placements = best_placements(case14_pf, 4)
    assert best3 < N_STATES
    assert best4 == N_STATES
    # buses 2, 6, 7, 9 in the IEEE numbering
    assert (1, 5, 6, 8) in placements


def test_unknown_model_raises(case14_pf):
    with pytest.raises(ValueError):
        pmu_jacobian(case14_pf, [0], "voltage")


def test_bus_7_is_the_only_zero_injection_bus(case14_pf):
    assert zero_injection_buses(case14_pf) == [6]


def test_zero_injection_rows_match_estimator_jacobian(case14_pf):
    # pandapower's own h(x) Jacobian for the bus 7 P and Q meters, taken at a
    # noise-free estimate, which sits on the power flow state
    net = copy.deepcopy(case14_pf)
    meas = full_measurement_set(case14_pf)
    load_measurements(net, meas)
    res = estimate(net)
    rows = meas.loc[res.meas_index]
    at_bus_7 = (rows.element_type == "bus").to_numpy() & (rows.element == 6).to_numpy()
    H_p = res.H[at_bus_7 & (rows.meas_type == "p").to_numpy()]
    H_q = res.H[at_bus_7 & (rows.meas_type == "q").to_numpy()]
    np.testing.assert_allclose(
        zero_injection_jacobian(case14_pf, [6]), np.vstack([H_p, H_q]), atol=1e-6
    )


def test_zero_injection_lets_three_current_pmus_pin_everything(case14_pf):
    best, placements = best_placements(case14_pf, 3, zero_injection=True)
    assert best == N_STATES
    # buses 2, 6, 9: without the constraint these leave bus 8 open
    assert placements == [(1, 5, 8)]
    assert not pinned(case14_pf, (1, 5, 8), "currents") >= states_of([7])


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_placement_holds_at_other_loads(scale):
    # H_pmu is taken at one operating point; the count should not depend on it
    net = pn.case14()
    net.load.p_mw *= scale
    net.load.q_mvar *= scale
    net.gen.p_mw *= scale
    pp.runpp(net, numba=False)
    H = pmu_jacobian(net, (1, 5, 8), "currents")
    H_zi = zero_injection_jacobian(net, [6])
    assert pinned_states(np.vstack([H, H_zi]), N_STATES).all()
    assert not pinned_states(H, N_STATES).all()


@pytest.fixture(scope="module")
def outages(case14_pf):
    return outage_cases(case14_pf)


def test_outage_cases_skip_the_radial_transformer(case14_pf, outages):
    # IEEE bus 8 hangs off bus 7 on one transformer; every other branch can go
    assert len(outages) == len(case14_pf.line) + len(case14_pf.trafo) - 1
    radial = case14_pf.trafo.index[case14_pf.trafo.lv_bus == 7]
    assert all(not (k == "trafo" and i in radial) for k, i, _ in outages)


def test_current_pmu_sees_nothing_through_an_open_line(outages):
    # line 0 is IEEE 1-2; with it open, a PMU at bus 1 only reaches bus 5
    net = next(n for k, i, n in outages if (k, i) == ("line", 0))
    assert pinned(net, [0], "currents") == states_of([0, 4])


def test_three_pmus_with_zero_injection_lose_states_on_some_outages(outages):
    lost = 0
    for _, _, net in outages:
        H = np.vstack(
            [
                pmu_jacobian(net, (1, 5, 8), "currents"),
                zero_injection_jacobian(net, [6]),
            ]
        )
        lost += not pinned_states(H, N_STATES).all()
    assert lost == 8


def test_seven_pmus_cover_every_single_outage(case14_pf, outages):
    nets = [case14_pf] + [n for _, _, n in outages]
    assert robust_placements(nets, 6, zero_injection=True) == []
    assert len(robust_placements(nets, 7, zero_injection=True)) == 20


def test_renumbered_buses_are_refused():
    # with buses 1..14 the slack is ppc row 0 but net bus 1, so bus numbers
    # can no longer be used as ppc rows
    net = pn.case14()
    reindex_buses(net, {b: b + 1 for b in net.bus.index})
    pp.runpp(net, numba=False)
    with pytest.raises(ValueError, match="0..N-1"):
        pmu_jacobian(net, [1], "currents")
    with pytest.raises(ValueError, match="0..N-1"):
        zero_injection_jacobian(net, [7])


def test_seven_pmus_survive_losing_any_one_with_zero_injection(case14_pf):
    assert pmu_loss_placements([case14_pf], 6, zero_injection=True) == []
    found = pmu_loss_placements([case14_pf], 7, zero_injection=True)
    assert len(found) == 4
    assert pmu_loss_placements([case14_pf], 8, zero_injection=False) == []
    assert len(pmu_loss_placements([case14_pf], 9, zero_injection=False)) == 8


def test_pmu_loss_search_matches_brute_force(case14_pf):
    # every 7-bus placement, each of its PMUs dropped in turn, checked
    # directly against the null space instead of through robust_placements
    rows = {b: pmu_jacobian(case14_pf, [b], "currents") for b in range(14)}
    H_zi = zero_injection_jacobian(case14_pf, [6])
    expected = [
        buses
        for buses in combinations(range(14), 7)
        if all(
            pinned_states(
                np.vstack([*(rows[b] for b in buses if b != lost), H_zi]), N_STATES
            ).all()
            for lost in buses
        )
    ]
    found = pmu_loss_placements([case14_pf], 7, zero_injection=True)
    assert [tuple(int(b) for b in f) for f in found] == expected


def test_a_branch_and_a_pmu_lost_together_need_almost_every_bus(case14_pf, outages):
    # a two-link bus like IEEE 1 with one link open is seen only from
    # itself or the other end, so that pair must both carry PMUs
    nets = [case14_pf] + [n for _, _, n in outages]
    assert pmu_loss_placements(nets, 12, zero_injection=True) == []
    found = pmu_loss_placements(nets, 13, zero_injection=True)
    # all but bus 7 or bus 8 (0-based 6, 7); 7 is the zero injection bus
    missing = sorted(int(b) for f in found for b in set(range(14)) - set(f))
    assert len(found) == 2 and missing == [6, 7]


def test_losing_a_pmu_needs_two_to_start_with(case14_pf):
    with pytest.raises(ValueError, match="two PMUs"):
        pmu_loss_placements([case14_pf], 1)


def ieee_to_ppc(buses):
    return tuple(b - 1 for b in buses)


# Placements published for case14, in IEEE bus numbers. Patel et al. (Int.
# J. on Emerging Technologies 11(2), 2020), Tables 4 and 5, found by a
# binary sine cosine search; the search here should find each of them.
PUBLISHED = [
    ("line", False, (1, 3, 6, 8, 9, 11, 13)),
    ("line", True, (1, 3, 6, 8, 9, 10, 13)),
    ("pmu", False, (1, 2, 4, 6, 7, 8, 9, 10, 13)),
    ("pmu", True, (2, 4, 5, 6, 9, 10, 13)),
]


@pytest.mark.parametrize("contingency, zero_injection, buses", PUBLISHED)
def test_published_contingency_placements_are_found(
    case14_pf, outages, contingency, zero_injection, buses
):
    # the published count is the minimum, and the published set is among ours
    if contingency == "line":
        nets = [case14_pf] + [n for _, _, n in outages]
        search = robust_placements
    else:
        nets = [case14_pf]
        search = pmu_loss_placements
    assert search(nets, len(buses) - 1, zero_injection=zero_injection) == []
    found = search(nets, len(buses), zero_injection=zero_injection)
    assert ieee_to_ppc(buses) in found


@pytest.mark.parametrize(
    "backup", [(1, 4, 6, 7, 9), (1, 3, 6, 7, 9), (3, 5, 6, 7, 9), (4, 5, 6, 7, 9)]
)
def test_main_and_backup_sets_survive_a_pmu_loss(case14_pf, backup):
    # Almunif and Fan (USF, 2019), section 4.4: main set {2, 8, 10, 13} and
    # a disjoint backup that observes the system without it. That asks more
    # than surviving any one loss, yet each union is one of the eight
    # nine-PMU placements found here.
    main = (2, 8, 10, 13)
    _, optimal = best_placements(case14_pf, 4)
    assert ieee_to_ppc(main) in optimal
    assert ieee_to_ppc(backup) in robust_placements([case14_pf], 5)
    union = tuple(sorted(ieee_to_ppc(main + backup)))
    assert union in pmu_loss_placements([case14_pf], 9)


def test_ilp_finds_every_four_pmu_placement_on_case14(case14_pf):
    _, brute = best_placements(case14_pf, 4)
    size, found = ilp_placements(case14_pf, max_solutions=50)
    assert size == 4
    assert sorted(found) == sorted(brute)


def test_ilp_placement_pins_every_state_on_case57():
    net = pn.case57()
    pp.runpp(net, numba=False)
    _, (buses,) = ilp_placements(net)
    n_states = 2 * len(net.bus) - 1
    assert pinned_states(pmu_jacobian(net, buses), n_states).all()
    # one PMU fewer: dropping any of them leaves some bus unseen
    for drop in buses:
        rest = [b for b in buses if b != drop]
        assert not pinned_states(pmu_jacobian(net, rest), n_states).all()


def test_ilp_with_zero_injection_matches_the_rank_search_on_case14(case14_pf):
    # bus 7 is the only zero injection; brute force gives {2, 6, 9} alone
    best, brute = best_placements(case14_pf, 3, zero_injection=True)
    assert best == N_STATES
    size, found = ilp_placements(case14_pf, max_solutions=50, zero_injection=True)
    assert size == 3
    assert found == brute == [ieee_to_ppc((2, 6, 9))]


def test_ilp_with_zero_injection_pins_every_state_on_case57():
    # 15 zero injection buses, some next to each other (36, 37 and 40)
    net = pn.case57()
    pp.runpp(net, numba=False)
    zi = zero_injection_jacobian(net, zero_injection_buses(net))
    size, (buses,) = ilp_placements(net, zero_injection=True)
    assert size < 17  # 17 without the zero injections
    n_states = 2 * len(net.bus) - 1

    def pins_all(placement):
        H = np.vstack([pmu_jacobian(net, placement), zi])
        return pinned_states(H, n_states).all()

    assert pins_all(buses)
    for drop in buses:
        assert not pins_all([b for b in buses if b != drop])


@pytest.mark.parametrize("zero_injection, count", [(False, 6), (True, 20)])
def test_ilp_with_outages_matches_the_outage_search(
    case14_pf, outages, zero_injection, count
):
    # seven PMUs either way on case14: bus 7 does not save one once any
    # branch can be lost, but it does let 14 more seven-PMU sets through
    nets = [case14_pf] + [n for _, _, n in outages]
    size, found = ilp_placements(
        case14_pf,
        max_solutions=50,
        zero_injection=zero_injection,
        outages=nets[1:],
    )
    brute = robust_placements(nets, 7, zero_injection=zero_injection)
    assert size == 7 and len(found) == count
    assert sorted(found) == sorted(brute)


def test_ilp_with_redundancy_matches_the_pmu_loss_search(case14_pf, outages):
    size, found = ilp_placements(case14_pf, max_solutions=50, redundancy=2)
    assert size == 9
    assert sorted(found) == sorted(pmu_loss_placements([case14_pf], 9))
    # a branch and a PMU together: without bus 7 as zero injection every
    # bus needs a PMU (13 with it, see the brute force test above)
    nets = [n for _, _, n in outages]
    size, found = ilp_placements(case14_pf, 50, outages=nets, redundancy=2)
    assert found == [tuple(range(14))]


def test_ilp_with_redundancy_and_zero_injection_matches_the_search(case14_pf, outages):
    # seven PMUs, the four sets of the brute force test above. A x >= 2
    # with the base z gives eight, and the loss blocks without column j
    # zeroed give three, the base answer.
    size, found = ilp_placements(
        case14_pf, max_solutions=50, zero_injection=True, redundancy=2
    )
    brute = pmu_loss_placements([case14_pf], 7, zero_injection=True)
    assert size == 7 and len(found) == 4
    assert sorted(found) == sorted(brute)
    nets = [n for _, _, n in outages]
    size, found = ilp_placements(
        case14_pf, 50, zero_injection=True, outages=nets, redundancy=2
    )
    expected = pmu_loss_placements([case14_pf, *nets], 13, zero_injection=True)
    assert size == 13 and sorted(found) == sorted(expected)


def test_ilp_refuses_losing_two_pmus_with_zero_injection(case14_pf):
    with pytest.raises(ValueError, match="zero injection"):
        ilp_placements(case14_pf, zero_injection=True, redundancy=3)


def test_unsolved_outages_give_the_same_program(case14_pf, outages):
    # the integer program reads only in_service, so the power flow per
    # outage can be skipped (it fails for some outages on case57)
    unsolved = outage_cases(case14_pf, solve=False)
    assert [(k, i) for k, i, _ in unsolved] == [(k, i) for k, i, _ in outages]
    nets = [n for _, _, n in unsolved]
    assert ilp_placements(case14_pf, 50, outages=nets) == ilp_placements(
        case14_pf, 50, outages=[n for _, _, n in outages]
    )


@pytest.mark.parametrize("zero_injection", [False, True])
def test_channel_loss_matches_a_null_space_per_channel(case14_pf, zero_injection):
    H_zi = zero_injection_jacobian(case14_pf, [6] if zero_injection else [])

    def direct(buses):
        for k in buses:
            rest = [pmu_jacobian(case14_pf, [b]) for b in buses if b != k]
            own = pmu_jacobian(case14_pf, [k])
            for row in range(2, len(own), 2):
                left = np.delete(own, [row, row + 1], axis=0)
                H = np.vstack([*rest, left, H_zi])
                if not pinned_states(H, N_STATES).all():
                    return False
        return True

    found = robust_placements([case14_pf], 7, zero_injection=zero_injection)
    sets = found[::10]
    expected = [direct(b) for b in sets]
    assert [survives_channel_loss(case14_pf, b, zero_injection) for b in sets] == (
        expected
    )
    kept = channel_loss_placements(case14_pf, 7, zero_injection)
    assert len(kept) == (20 if zero_injection else 2)
    assert all(direct(b) for b in kept)


def test_channel_loss_without_zero_injection_needs_a_pmu_on_bus_8(case14_pf):
    # Bus 8 (7 here) has one branch, so no second channel can reach it.
    # The outage sweep skips that branch, as its loss islands the bus.
    found = channel_loss_placements(case14_pf, 7)
    outage_sets = [n for _, _, n in outage_cases(case14_pf)]
    covers = robust_placements([case14_pf, *outage_sets], 7)
    assert len(found) == 2 and len(covers) == 6
    assert found == [f for f in covers if 7 in f]
    assert channel_loss_placements(case14_pf, 6) == []


def test_ilp_with_channel_loss_matches_the_search(case14_pf):
    size, found = ilp_placements(case14_pf, 50, channel_loss=True)
    assert size == 7
    assert sorted(found) == channel_loss_placements(case14_pf, 7)


def test_ilp_channel_loss_placement_passes_the_rank_test_on_case57():
    net = pn.case57()
    pp.runpp(net, numba=False)
    size, (buses,) = ilp_placements(net, channel_loss=True)
    assert size == 28
    assert survives_channel_loss(net, buses)
    for b in buses:
        assert not survives_channel_loss(net, [k for k in buses if k != b])


def test_a_second_circuit_covers_a_lost_channel(case14_pf):
    # double the transformer to bus 8 and a PMU on bus 7 reaches it twice,
    # so the sets with a PMU on 7 count as well as those on 8
    net = copy.deepcopy(case14_pf)
    (leaf,) = net.trafo.index[net.trafo.lv_bus.eq(7) | net.trafo.hv_bus.eq(7)]
    net.trafo.loc[net.trafo.index.max() + 1] = net.trafo.loc[leaf]
    pp.runpp(net, numba=False)
    size, found = ilp_placements(net, 50, channel_loss=True)
    assert size == 7 and len(found) == 6
    assert sorted(found) == channel_loss_placements(net, 7)


def test_ilp_refuses_channel_loss_with_zero_injection(case14_pf):
    with pytest.raises(ValueError, match="zero injections"):
        ilp_placements(case14_pf, zero_injection=True, channel_loss=True)
