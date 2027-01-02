import copy
import functools
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridbad.measurements import (
    full_measurement_set,
    growing_power_std,
    load_measurements,
)
from gridbad.residuals import (
    hti_identify,
    left_out_readings,
    lnr_identify,
    sensitivity_matrix,
)
from gridbad.wls import estimate, meter_units

EXPERIMENTS = Path(__file__).resolve().parent.parent / "experiments"
SCRIPTS = sorted(EXPERIMENTS.glob("*.py"))


def load_script(path):
    spec = importlib.util.spec_from_file_location(f"experiments_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# CI runs only the tests, so a renamed function in gridbad would otherwise
# break a script without anything going red.
@pytest.mark.parametrize("path", SCRIPTS, ids=[p.stem for p in SCRIPTS])
def test_experiment_script_imports(path):
    assert callable(load_script(path).main)


@pytest.fixture(scope="module")
def conforming_pair():
    return load_script(EXPERIMENTS / "conforming_pair.py")


@pytest.mark.parametrize("method", ["LNR", "HTI"])
def test_tied_pair_needs_the_full_set(case14_pf, conforming_pair, method):
    cp = conforming_pair
    full = full_measurement_set(case14_pf)
    thin = full[(full.element_type != "bus") | (full.meas_type == "v")]
    ((a, b, rho),) = cp.top_pairs(copy.deepcopy(cp.CASE14), thin, 1)
    assert cp.label(thin, a, case14_pf) == "Q trafo 7-8"
    assert cp.label(thin, b, case14_pf) == "|V| bus 8"
    assert rho == pytest.approx(1.0)

    identify = cp.METHODS[method]
    both = [(a, 1), (b, 1)]
    # thin set: the two residuals are the same up to scale, so one removal
    # explains both and the |V| error stays in with J passing
    removed, _, dvm, j_ok = cp.run_case(case14_pf, thin, both, 20.0, identify)
    assert len(removed) == 1
    assert j_ok
    assert dvm > 0.05
    # full set: the bus 8 injections break the tie and both come out
    removed, dva, dvm, j_ok = cp.run_case(case14_pf, full, both, 20.0, identify)
    assert set(removed) == {a, b}
    assert j_ok
    assert dva < 1e-6 and dvm < 1e-6


@pytest.mark.parametrize("method", ["LNR", "HTI"])
def test_zero_injection_splits_the_tied_pair(case14_pf, conforming_pair, method):
    # Same pair and errors as above on the thin set, with bus 7 as a zero
    # injection: rho falls from 1 to about 0.48 and both errors come out.
    cp = conforming_pair
    full = full_measurement_set(case14_pf)
    thin = full[(full.element_type != "bus") | (full.meas_type == "v")]
    ((a, b, _),) = cp.top_pairs(copy.deepcopy(cp.CASE14), thin, 1)
    zi = cp.ZERO_INJECTION_BUSES
    rho = cp.pair_rho(copy.deepcopy(cp.CASE14), thin, a, b, zi)
    assert 0.4 < rho < 0.6
    identify = functools.partial(cp.METHODS[method], zero_injection=zi)
    both = [(a, 1), (b, 1)]
    removed, dva, dvm, j_ok = cp.run_case(case14_pf, thin, both, 20.0, identify)
    assert set(removed) == {a, b}
    assert j_ok
    assert dva < 1e-6 and dvm < 1e-6


def test_pair_weight_values_against_the_estimator(case14_pf):
    # Two bad meters: the left-out value of each has the other's error in it,
    # times -S_ij / S_ii, and none of its own.
    script = load_script(EXPERIMENTS / "detection_noise_pairs.py")
    meas = full_measurement_set(case14_pf)
    net = copy.deepcopy(case14_pf)
    base = script.linear_model(net, meas, meas.std_dev)
    rows = (meas.element_type == "bus") & (meas.meas_type == "p")
    a, b = meas.index[rows][3:5]  # buses 4 and 5, joined by line 4-5
    errors = pd.Series(0.0, index=meas.index)
    errors[a], errors[b] = 3.0, -2.0
    values = script.weight_values(base, meas, errors)

    used = meas.assign(value=meas.value + errors)
    used["std_dev"] = growing_power_std(used, script.P)
    load_measurements(net, used)
    res = estimate(net)
    # 0.02 MW or 2e-4 pu is what the linear model leaves out at this size
    close = {"p": 0.02, "q": 0.02, "v": 2e-4}
    gap = np.abs(values["left out"] - left_out_readings(res, used))
    assert (gap < meas.meas_type.map(close)).all()

    S = sensitivity_matrix(res)
    (i,), (j,) = (np.flatnonzero(res.meas_index == label) for label in (a, b))
    shift = values["left out"][a] - meas.value[a]
    assert shift == pytest.approx(-S[i, j] / S[i, i] * errors[b], abs=0.01)
    assert abs(shift) > 0.3


@pytest.mark.parametrize(
    "ends,errors,flow_goes_first",
    [
        ((3, 4), (60.0, -60.0), True),
        ((3, 4), (60.0, 60.0), False),
        # weights from the readings would keep the flow meter here
        ((5, 10), (66.0, -44.0), True),
    ],
)
def test_linear_identification_removes_what_the_estimator_does(
    case14_pf, ends, errors, flow_goes_first
):
    # Errors in MW on the P injections at the two ends of a line. With
    # opposite signs the good flow meter between them can go first.
    script = load_script(EXPERIMENTS / "detection_noise_identify.py")
    meas = full_measurement_set(case14_pf)
    net = copy.deepcopy(case14_pf)
    base = script.linear_model(net, meas, meas.std_dev)
    H = pd.DataFrame(base.H * meter_units(base, meas)[:, None], base.meas_index)
    line = list(zip(net.line.from_bus, net.line.to_bus)).index(ends)
    pair = list(script.branch_end_pairs(net, meas)[line])
    rng = np.random.default_rng(3)
    e = rng.standard_normal(len(meas)) * growing_power_std(meas, script.P)
    e[pair] += errors
    rows = meas.assign(value=meas.value + e)

    weigh = functools.partial(script.left_out_std, floor=meas.std_dev)
    removed, _ = lnr_identify(net, rows, script.THR_RN, weigh=weigh)
    H = H.loc[meas.index].to_numpy()
    linear = script.identify(H, meas, e.to_numpy()[None, :], "left out")[0]
    assert sorted(removed) == meas.index[linear].tolist()

    flow = (meas.element_type == "line") & (meas.element == line)
    (between,) = meas.index[flow & (meas.meas_type == "p")]
    if flow_goes_first:
        assert removed[0] == between
    else:
        assert set(pair) <= set(removed) and between not in removed


@pytest.mark.parametrize(
    "seed,names_both",
    [
        (1, (True, True)),
        # the fixed level clears bus 5 and keeps two good flow meters
        (2, (False, True)),
    ],
)
def test_linear_hti_removes_what_the_estimator_does(case14_pf, seed, names_both):
    # 60 MW up and down on the P injections at buses 4 and 5, joined by a line
    script = load_script(EXPERIMENTS / "detection_noise_hti.py")
    ident = load_script(EXPERIMENTS / "detection_noise_identify.py")
    meas = full_measurement_set(case14_pf)
    net = copy.deepcopy(case14_pf)
    res = script.in_meter_units(script.linear_model(net, meas, meas.std_dev), meas)
    line = list(zip(net.line.from_bus, net.line.to_bus)).index((3, 4))
    pair = list(ident.branch_end_pairs(net, meas)[line])
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(len(meas)) * growing_power_std(meas, script.P)
    e[pair] += (60.0, -60.0)
    rows = meas.assign(value=meas.value + e)
    rows["std_dev"] = script.left_out_std(net, rows, meas.std_dev)

    suspects, *linear = script.hti_linear(res, meas, e.to_numpy()[None, :])
    assert set(pair) < set(meas.index[suspects[0]])
    for b, out, both in zip(script.ERROR_SIZES.values(), linear, names_both):
        removed, _ = hti_identify(net, rows, threshold=script.THR_RN, error_size=b)
        assert sorted(removed) == meas.index[out[0]].tolist()
        assert (set(removed) == set(pair)) == both


def test_shifted_state_makes_bus_5_a_suspect(case14_pf):
    # The linear model at the true state leaves bus 5 off the suspect list and
    # removes good flow meters in its place. The estimator finds both.
    script = load_script(EXPERIMENTS / "detection_noise_hti.py")
    meas = full_measurement_set(case14_pf)
    net = copy.deepcopy(case14_pf)
    buses = (meas.element_type == "bus") & (meas.meas_type == "p")
    pair = meas.index[buses][3:5]
    errors = pd.Series(0.0, index=meas.index)
    errors[pair] = (62.0, -59.0)
    rng = np.random.default_rng(15)
    noise = rng.standard_normal(len(meas)) * growing_power_std(meas, script.P)

    at_true = script.in_meter_units(script.linear_model(net, meas, meas.std_dev), meas)
    suspects, *_ = script.hti_linear(at_true, meas, (noise + errors).to_numpy()[None])
    assert pair[1] not in meas.index[suspects[0]]

    res, there, left = script.shifted_model(net, meas, errors)
    assert np.allclose(there.value + left, meas.value + errors)
    suspects, *linear = script.hti_linear(res, there, (noise + left).to_numpy()[None])
    assert pair[1] in meas.index[suspects[0]]

    rows = meas.assign(value=meas.value + noise + errors)
    rows["std_dev"] = script.left_out_std(net, rows, meas.std_dev)
    for b, out in zip(script.ERROR_SIZES.values(), linear):
        removed, _ = hti_identify(net, rows, threshold=script.THR_RN, error_size=b)
        assert sorted(removed) == meas.index[out[0]].tolist() == list(pair)


def test_switch_needs_the_other_two_meters_as_suspects(case14_pf):
    script = load_script(EXPERIMENTS / "detection_noise_switch.py")
    meas = full_measurement_set(case14_pf)
    ends = script.flow_ends(case14_pf, meas)
    assert len(ends) == 40
    line = list(zip(case14_pf.line.from_bus, case14_pf.line.to_bus)).index((3, 4))
    on_line = (meas.element_type == "line") & (meas.element == line)
    k = np.flatnonzero(on_line & (meas.meas_type == "p"))
    ((flow, a, b),) = ends[ends[:, 0] == k]
    assert meas.element.iloc[[a, b]].tolist() == [3, 4]
    assert set(meas.meas_type.iloc[[flow, a, b]]) == {"p"}

    draws = [  # removed, suspects, switch on flows, switch on any
        ([flow], [a, b], True, True),
        ([flow], [flow, a], False, False),
        ([a], [flow, b], False, True),
        ([b], [flow, a], False, True),
        ([a], [a, b], False, False),
        ([], [flow, a, b], False, False),
    ]
    removed = np.zeros((len(draws), len(meas)), dtype=bool)
    suspects = np.zeros_like(removed)
    for k, (out, listed, *_) in enumerate(draws):
        removed[k, out] = True
        suspects[k, listed] = True
    expected = [[d[2] for d in draws], [d[3] for d in draws]]
    assert script.switches(removed, suspects, ends).tolist() == expected


def test_switch_finds_both_ends_where_lnr_removes_the_flow(case14_pf):
    # 60 MW up and down on the P injections at buses 4 and 5
    script = load_script(EXPERIMENTS / "detection_noise_switch.py")
    meas = full_measurement_set(case14_pf)
    net = copy.deepcopy(case14_pf)
    ends = script.flow_ends(net, meas)
    buses = (meas.element_type == "bus") & (meas.meas_type == "p")
    pair = meas.index[buses][3:5]
    rng = np.random.default_rng(1)
    e = rng.standard_normal(len(meas)) * growing_power_std(meas, script.P)
    e[meas.index.get_indexer(pair)] += (60.0, -60.0)

    rows = meas.assign(value=meas.value + e)
    (lnr, _, flow, either), use_hti = script.identify_rows(net, meas, rows, ends)
    assert use_hti.all() and meas.index[flow].tolist() == list(pair)
    assert (either == flow).all()
    assert lnr[ends[:, 0]].any()

    e[meas.index.get_indexer(pair)] = 0.0
    rows = meas.assign(value=meas.value + e)
    (lnr, _, *switched), use_hti = script.identify_rows(net, meas, rows, ends)
    assert not use_hti.any() and (switched == lnr).all()


def test_switch_on_any_catches_a_good_injection_removed_at_the_far_end(case14_pf):
    # 19 MW on P line 9-10 and 23 MW on P bus 10, which point at P bus 9
    script = load_script(EXPERIMENTS / "detection_noise_switch.py")
    meas = full_measurement_set(case14_pf)
    net = copy.deepcopy(case14_pf)
    ends = script.flow_ends(net, meas)
    at_10 = (meas.element_type == "bus") & (meas.meas_type == "p") & (meas.element == 9)
    flow, far, near = ends[ends[:, 2] == np.flatnonzero(at_10)][0]
    rng = np.random.default_rng(1)
    e = rng.standard_normal(len(meas)) * growing_power_std(meas, script.P)
    e.iloc[[flow, near]] += (19.0, 23.0)

    rows = meas.assign(value=meas.value + e)
    (lnr, _, on_flow, on_any), use_hti = script.identify_rows(net, meas, rows, ends)
    assert lnr[far] and use_hti.tolist() == [False, True]
    assert (on_flow == lnr).all()
    assert np.flatnonzero(on_any).tolist() == sorted([flow, near])
