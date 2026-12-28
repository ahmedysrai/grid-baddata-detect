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
from gridbad.residuals import left_out_readings, sensitivity_matrix
from gridbad.wls import estimate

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
