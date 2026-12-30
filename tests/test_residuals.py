import copy
import functools

import numpy as np
import pandapower.networks as pn
import pytest
from pandapower.estimation.state_estimation import StateEstimation
from scipy.stats import norm

from gridbad.measurements import add_noise, full_measurement_set, load_measurements
from gridbad.residuals import (
    estimated_errors,
    hti_identify,
    hti_thresholds,
    left_out_readings,
    lnr_identify,
    normalised_residuals,
    residual_correlation,
    sensitivity_diagonal,
    sidak_lnr_threshold,
)
from gridbad.wls import estimate, meter_units

CASE14 = pn.case14()


def run(meas):
    net = copy.deepcopy(CASE14)
    load_measurements(net, meas)
    return estimate(net)


def row(meas, meas_type, element_type, element):
    mask = (
        (meas.meas_type == meas_type)
        & (meas.element_type == element_type)
        & (meas.element == element)
    )
    return meas.index[mask][0]


def test_sensitivity_trace_is_degrees_of_freedom(case14_pf, rng):
    res = run(add_noise(full_measurement_set(case14_pf), rng))
    s_ii = sensitivity_diagonal(res)
    assert s_ii.sum() == pytest.approx(res.n_meas - res.n_states, abs=1e-8)
    assert np.all((s_ii > 0) & (s_ii < 1))


def test_meas_index_follows_dropped_rows(case14_pf):
    meas = full_measurement_set(case14_pf).drop([5, 40])
    res = run(meas)
    assert sorted(res.meas_index) == sorted(meas.index)


def test_no_redundancy_means_every_measurement_is_critical(case14_pf, rng):
    # V everywhere plus P injection at the 13 non-slack buses: m = n = 27
    meas = full_measurement_set(case14_pf)
    keep = (meas.meas_type == "v") | (
        (meas.meas_type == "p") & (meas.element_type == "bus") & (meas.element != 0)
    )
    meas = add_noise(meas[keep], rng)
    res = run(meas)
    assert res.n_meas == res.n_states
    assert np.isnan(normalised_residuals(res)).all()
    assert left_out_readings(res, meas).isna().all()
    removed, _ = lnr_identify(copy.deepcopy(CASE14), meas)
    assert removed == []


@pytest.mark.parametrize(
    "target", [("p", "bus", 3), ("q", "line", 2), ("v", "bus", 13)]
)
def test_single_error_without_noise(case14_pf, target):
    # With e = k s_i on measurement i only, r_i = S_ii e_i in the linear
    # model, so its normalised residual is k sqrt(S_ii) and it is the largest.
    meas = full_measurement_set(case14_pf)
    i = row(meas, *target)
    k = 10
    s_ii = sensitivity_diagonal(run(meas))
    meas.loc[i, "value"] += k * meas.loc[i, "std_dev"]
    res = run(meas)
    rn = normalised_residuals(res)
    pos = np.flatnonzero(res.meas_index == i)[0]
    assert np.nanargmax(rn) == pos
    assert rn[pos] == pytest.approx(k * np.sqrt(s_ii[pos]), rel=0.05)


def test_lnr_removes_the_bad_measurement_like_pandapower(case14_pf, rng):
    meas = add_noise(full_measurement_set(case14_pf), rng)
    i = row(meas, "q", "line", 2)
    meas.loc[i, "value"] += 20 * meas.loc[i, "std_dev"]

    removed, res = lnr_identify(copy.deepcopy(CASE14), meas)
    assert removed == [i]
    assert np.nanmax(normalised_residuals(res)) <= 3.0

    net = copy.deepcopy(CASE14)
    load_measurements(net, meas)
    se = StateEstimation(net, tolerance=1e-8, algorithm="wls")
    assert se.perform_rn_max_test()
    assert set(meas.index) - set(net.measurement.index) == {i}


@pytest.mark.parametrize(
    "targets",
    [
        # far apart: |V| at bus 14 and Q flow on line 2-3 (indices 13 and 2)
        [("v", "bus", 13), ("q", "line", 2)],
        # conforming: P flow on line 2-4 at bus 2 and the bus 2 P injection
        # (indices 3 and 1), the pattern one extra MW leaving bus 2 on that
        # line would give
        [("p", "line", 3), ("p", "bus", 1)],
    ],
)
def test_lnr_removes_two_bad_measurements(case14_pf, targets):
    meas = full_measurement_set(case14_pf)
    bad = [row(meas, *t) for t in targets]
    for i in bad:
        meas.loc[i, "value"] += 20 * meas.loc[i, "std_dev"]
    removed, res = lnr_identify(copy.deepcopy(CASE14), meas)
    assert sorted(removed) == sorted(bad)
    assert np.nanmax(normalised_residuals(res)) <= 3.0


def test_lnr_weighs_the_remaining_rows_before_every_estimate(case14_pf):
    meas = full_measurement_set(case14_pf)
    bad = [row(meas, "v", "bus", 13), row(meas, "q", "line", 2)]
    for i in bad:
        meas.loc[i, "value"] += 40 * meas.loc[i, "std_dev"]
    seen = []

    def weigh(net, rows):
        seen.append(rows.index)
        return rows.std_dev * 2  # doubles on every call

    removed, res = lnr_identify(copy.deepcopy(CASE14), meas, weigh=weigh)
    assert sorted(removed) == sorted(bad)
    assert [len(meas.index.difference(rows)) for rows in seen] == [0, 1, 2]
    assert meas.index.difference(seen[-1]).tolist() == sorted(bad)
    np.testing.assert_allclose(res.std[res.meas_index == 0], 8 * meas.std_dev[0])


def test_sidak_threshold_single_measurement_is_two_sided_quantile():
    assert sidak_lnr_threshold(1, 0.05) == pytest.approx(1.95996, abs=1e-4)


def test_sidak_threshold_matches_independent_false_alarm_rate():
    t = sidak_lnr_threshold(82, 0.05)
    p_one = 2 * norm.sf(t)
    assert 1 - (1 - p_one) ** 82 == pytest.approx(0.05)
    assert 3.3 < t < 3.5


def flows_and_voltages(meas):
    """|V| everywhere and branch flows, no bus injections: 54 meters."""
    return meas[(meas.element_type != "bus") | (meas.meas_type == "v")]


def test_residual_correlation_full_set(case14_pf, rng):
    res = run(add_noise(full_measurement_set(case14_pf), rng))
    rho = residual_correlation(res)
    assert np.allclose(rho, rho.T)
    assert np.allclose(np.diag(rho), 1.0)
    assert np.nanmax(np.abs(rho - np.eye(res.n_meas))) < 1.0


def test_critical_pair_has_correlation_one(case14_pf):
    # Without injections, the bus 8 condenser is reached only through
    # transformer 7-8: its Q flow and |V| at bus 8 (index 7) back each
    # other up and nothing else does, and the P flow on it is critical.
    meas = flows_and_voltages(full_measurement_set(case14_pf))
    res = run(meas)
    rho = residual_correlation(res)
    labels = list(res.meas_index)
    q = labels.index(row(meas, "q", "trafo", 3))
    v = labels.index(row(meas, "v", "bus", 7))
    p = labels.index(row(meas, "p", "trafo", 3))
    assert abs(rho[q, v]) == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(rho[p]).all()


def test_estimated_error_of_one_suspect_is_closed_form(case14_pf, rng):
    # With one suspect, e_hat = r_i / S_ii with sd s_i / sqrt(S_ii), so the
    # test ratio is the normalised residual.
    res = run(add_noise(full_measurement_set(case14_pf), rng))
    s_ii = sensitivity_diagonal(res)
    i = 20
    e_hat, sigma = estimated_errors(res, [i])
    assert e_hat[0] == pytest.approx(res.residual[i] / s_ii[i])
    assert sigma[0] == pytest.approx(res.std[i] / np.sqrt(s_ii[i]))
    rn = normalised_residuals(res)
    assert abs(e_hat[0]) / sigma[0] == pytest.approx(rn[i])


def test_estimated_errors_recover_a_correlated_pair(case14_pf):
    # P flows on lines 1-2 and 1-5 have rho about -0.98 on the thin set.
    # Their residuals look alike, but solving S_ss e = r_s still splits
    # the two errors; only the uncertainty of the split is large.
    meas = flows_and_voltages(full_measurement_set(case14_pf))
    a, b = row(meas, "p", "line", 0), row(meas, "p", "line", 1)
    meas.loc[a, "value"] += 20 * meas.loc[a, "std_dev"]
    meas.loc[b, "value"] -= 20 * meas.loc[b, "std_dev"]
    res = run(meas)
    labels = list(res.meas_index)
    pos = [labels.index(a), labels.index(b)]
    e_hat, sigma = estimated_errors(res, pos)
    assert e_hat / res.std[pos] == pytest.approx([20, -20], rel=0.1)
    assert np.all(sigma > 5 * res.std[pos])


def test_hti_clears_a_pair_lnr_leaves_in(case14_pf):
    # +20 sd on P trafo 4-7 at bus 4 and -20 sd on P trafo 7-9 at bus 7:
    # both say 20 MW more flows into bus 7. LNR blames the injections at
    # buses 4, 7 and 9 and keeps one bad flow; HTI finds the two flows.
    meas = full_measurement_set(case14_pf)
    a, b = row(meas, "p", "trafo", 0), row(meas, "p", "trafo", 4)
    meas.loc[a, "value"] += 20 * meas.loc[a, "std_dev"]
    meas.loc[b, "value"] -= 20 * meas.loc[b, "std_dev"]
    lnr_removed, _ = lnr_identify(copy.deepcopy(CASE14), meas)
    assert not {a, b} <= set(lnr_removed)
    removed, res = hti_identify(copy.deepcopy(CASE14), meas)
    assert sorted(removed) == sorted([a, b])
    assert np.nanmax(normalised_residuals(res)) <= 3.0


def test_hti_skips_the_second_meter_of_a_critical_pair(case14_pf):
    # Error on |V| bus 8 of the thin set: Q trafo 7-8 has the same
    # normalised residual and both together make S_ss singular. HTI keeps
    # one as a suspect instead of failing; which one cannot be told apart.
    meas = flows_and_voltages(full_measurement_set(case14_pf))
    v = row(meas, "v", "bus", 7)
    meas.loc[v, "value"] += 20 * meas.loc[v, "std_dev"]
    removed, _ = hti_identify(copy.deepcopy(CASE14), meas)
    assert len(removed) == 1
    assert removed[0] in {v, row(meas, "q", "trafo", 3)}


def test_hti_removes_nothing_from_clean_data(case14_pf, rng):
    meas = add_noise(full_measurement_set(case14_pf), rng)
    removed, _ = hti_identify(copy.deepcopy(CASE14), meas)
    assert removed == []


def test_hti_threshold_for_one_suspect(case14_pf, rng):
    # One suspect: sd = s_i / sqrt(S_ii), so nu = k sqrt(S_ii) - z(1 - beta).
    res = run(add_noise(full_measurement_set(case14_pf), rng))
    s_ii = sensitivity_diagonal(res)
    i = int(np.argmin(s_ii))
    _, sigma = estimated_errors(res, [i])
    nu = hti_thresholds(sigma, res.std[[i]], error_size=5.0, miss_prob=0.01)
    assert nu[0] == pytest.approx(5.0 * np.sqrt(s_ii[i]) - norm.isf(0.01))
    assert hti_thresholds(sigma, res.std[[i]], error_size=40.0)[0] == 3.0
    assert hti_thresholds(sigma, res.std[[i]], error_size=1.0)[0] == 0.0


def test_hti_fixed_miss_probability_removes_both_of_a_close_pair(case14_pf):
    # P trafo 4-7 and 7-9 on the thin set, rho about 0.999, both +20 sd.
    # At a fixed level the joint estimates are too loose to pass 3 and one
    # is cleared, leaving a bad meter in. With nu set for a 1% chance of
    # missing 20 sd, the loose estimates get low thresholds and both go.
    # The second one's pivot (1 - rho^2) S_jj is 2e-4, so the default
    # stand-by check keeps it off the suspect list; this needs a looser one.
    meas = flows_and_voltages(full_measurement_set(case14_pf))
    a, b = row(meas, "p", "trafo", 0), row(meas, "p", "trafo", 4)
    for i in (a, b):
        meas.loc[i, "value"] += 20 * meas.loc[i, "std_dev"]
    loose = {"standby_tol": 1e-4}
    removed, _ = hti_identify(copy.deepcopy(CASE14), meas, **loose)
    assert len(set(removed) & {a, b}) == 1
    removed, _ = hti_identify(copy.deepcopy(CASE14), meas, error_size=20.0)
    assert len(set(removed) & {a, b}) == 1
    net = copy.deepcopy(CASE14)
    removed, res = hti_identify(net, meas, error_size=20.0, **loose)
    assert sorted(removed) == sorted([a, b])
    assert np.nanmax(normalised_residuals(res)) <= 3.0


@pytest.mark.filterwarnings("ignore::scipy.sparse.linalg.MatrixRankWarning")
def test_hti_puts_a_weakly_observable_suspect_on_standby(case14_pf):
    # +20 sd on P trafo 4-7, full set. P bus 7, P bus 8 and P trafo 7-8
    # become suspects with it; bus 8's only branch is trafo 7-8, so with
    # all three gone its angle is seen only through Q-V coupling. Their
    # joint estimates are loose enough that the fixed miss probability
    # thresholds drop to 0 and all three would go. The stand-by check
    # keeps the last of them off the suspect list.
    meas = full_measurement_set(case14_pf)
    a = row(meas, "p", "trafo", 0)
    meas.loc[a, "value"] += 20 * meas.loc[a, "std_dev"]
    with pytest.raises(RuntimeError, match="converge"):
        hti_identify(copy.deepcopy(CASE14), meas, error_size=20.0, standby_tol=0.0)
    removed, _ = hti_identify(copy.deepcopy(CASE14), meas, error_size=20.0)
    assert removed == [a]


@pytest.mark.parametrize(
    "identify",
    # The virtual rows' pivot is about 3e-3, so HTI's default stand-by
    # check would keep them off the suspect list anyway.
    [lnr_identify, functools.partial(hti_identify, standby_tol=1e-4)],
)
def test_zero_injection_rows_are_never_removed(case14_pf, rng, identify):
    # The thin set has no injection meters, so zero_injection=[6] adds
    # virtual P and Q rows for bus 7 (56 rows). Virtual P bus 7 and
    # P trafo 7-8 then have rho -1, so an error on the flow gives both
    # about the same r_N, and with this noise draw the virtual row's is
    # the larger. The flow is the only one that can go.
    meas = add_noise(flows_and_voltages(full_measurement_set(case14_pf)), rng)
    i = row(meas, "p", "trafo", 3)
    meas.loc[i, "value"] += 20 * meas.loc[i, "std_dev"]
    removed, res = identify(copy.deepcopy(CASE14), meas, zero_injection=[6])
    assert removed == [i]
    assert res.n_meas == len(meas) + 1
    assert (res.meas_index < 0).sum() == 2


def test_left_out_reading_is_what_the_others_predict(case14_pf, rng):
    meas = add_noise(full_measurement_set(case14_pf), rng)
    meas["std_dev"] = meas.std_dev * rng.uniform(0.5, 3.0, len(meas))
    meas = meas.sample(frac=1, random_state=3)
    predicted = left_out_readings(run(meas), meas)
    assert predicted.index.equals(meas.index)

    net = copy.deepcopy(CASE14)
    for meas_type, element_type in (("p", "bus"), ("q", "line"), ("v", "bus")):
        label = row(meas, meas_type, element_type, 3)
        load_measurements(net, meas.drop(label))
        res = estimate(net)
        # h at the estimate without the meter, for the full set
        load_measurements(net, meas)
        full = estimate(net)
        (i,) = np.flatnonzero(full.meas_index == label)
        want = full.h(res.x)[i] * meter_units(full, meas)[i]
        # the two agree to first order in the noise
        gap = abs(meas.value[label] - want)
        assert predicted[label] == pytest.approx(want, abs=0.02 * gap)
