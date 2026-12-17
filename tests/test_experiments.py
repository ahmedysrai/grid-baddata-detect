import copy
import functools
import importlib.util
from pathlib import Path

import pytest

from gridbad.measurements import full_measurement_set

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
