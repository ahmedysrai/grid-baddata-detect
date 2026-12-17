"""Two bad measurements whose residuals look alike, on a thinner meter set.

    python experiments/conforming_pair.py [--k 20] [--seed N] [--beta-size 20]
                                          [--zero-injection]

The thin set is |V| at every bus plus P and Q at one end of every branch,
with no bus injections: 54 meters for 27 states. The script ranks the
non-critical pairs of that set by residual correlation |rho| and takes the
top five. For each pair it adds k sd errors (a alone, b alone, both with
residuals that add, both with residuals that cancel) and runs the LNR
removal loop and hypothesis testing identification (HTI) on the same
data, then HTI again with per-meter thresholds set for a 1% chance of
missing an error of --beta-size sd (HTI-b). For each it prints what was
removed, how far the final estimate is from the true state and whether J
passes the 95% chi-square test, then repeats the same cases on the full
set of 82.

With --zero-injection every estimate after the pair ranking has bus 7
(nothing on it but branches) as a zero injection: on the thin set that
adds virtual P and Q rows there, on the full set they replace its two
injection meters. The pairs are still the top five of the plain thin set,
so the cases match the run without it.

No noise unless --seed is given, so every miss comes from the errors.
"""

import argparse
import copy
import functools
import itertools
import warnings

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.chi2 import chi2_threshold
from gridbad.measurements import add_noise, full_measurement_set, load_measurements
from gridbad.residuals import hti_identify, lnr_identify, residual_correlation
from gridbad.wls import estimate

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

CASE14 = pn.case14()
N_PAIRS = 5
ZERO_INJECTION_BUSES = [6]  # bus 7


def label(meas, i, net):
    r = meas.loc[i]
    kind = {"v": "|V|", "p": "P", "q": "Q"}[r.meas_type]
    if r.element_type == "bus":
        return f"{kind} bus {r.element + 1}"
    tab = net.line if r.element_type == "line" else net.trafo
    a, b = ("from_bus", "to_bus") if r.element_type == "line" else ("hv_bus", "lv_bus")
    name = "line" if r.element_type == "line" else "trafo"
    return f"{kind} {name} {tab[a][r.element] + 1}-{tab[b][r.element] + 1}"


def top_pairs(net, meas, n):
    load_measurements(net, meas)
    res = estimate(net)
    rho = residual_correlation(res)
    iu = np.triu_indices(res.n_meas, 1)
    vals = np.nan_to_num(np.abs(rho[iu]), nan=0.0)
    order = np.argsort(-vals, kind="stable")[:n]
    return [
        (res.meas_index[iu[0][k]], res.meas_index[iu[1][k]], rho[iu][k]) for k in order
    ]


def pair_rho(net, meas, a, b, zero_injection=None):
    load_measurements(net, meas)
    res = estimate(net, zero_injection=zero_injection)
    rho = residual_correlation(res)
    idx = list(res.meas_index)
    return rho[idx.index(a), idx.index(b)]


METHODS = {"LNR": lnr_identify, "HTI": hti_identify}


def run_case(truth, meas, errors, k, identify):
    bad = meas.copy()
    for i, sign in errors:
        bad.loc[i, "value"] += sign * k * bad.loc[i, "std_dev"]
    net = copy.deepcopy(CASE14)
    removed, res = identify(net, bad)
    dva = np.abs(res.va_degree - truth.res_bus.va_degree.to_numpy()).max()
    dvm = np.abs(res.vm_pu - truth.res_bus.vm_pu.to_numpy()).max()
    j_ok = res.J <= chi2_threshold(res.n_meas, res.n_states)
    return removed, dva, dvm, j_ok


def report(truth, meas, pairs, k, title, zero_injection=None):
    print(f"\n{title}: m = {len(meas)}")
    tally = {m: [0, 0] for m in METHODS}
    for a, b, _ in pairs:
        rho = pair_rho(copy.deepcopy(CASE14), meas, a, b, zero_injection)
        s = 1 if rho >= 0 else -1
        print(
            f"a = {label(meas, a, truth)}, b = {label(meas, b, truth)}, rho {rho:+.4f}"
        )
        cases = {
            "a": [(a, 1)],
            "b": [(b, 1)],
            "both, adding": [(a, 1), (b, s)],
            "both, cancelling": [(a, 1), (b, -s)],
        }
        for (name, errors), (method, identify) in itertools.product(
            cases.items(), METHODS.items()
        ):
            name = f"{name}, {method}"
            try:
                removed, dva, dvm, j_ok = run_case(truth, meas, errors, k, identify)
            except RuntimeError as err:
                print(f"  {name:22s} no result: {err}")
                continue
            tally[method][0] += 1
            wanted = {i for i, _ in errors}
            left = wanted - set(removed)
            extra = [label(meas, i, truth) for i in removed if i not in wanted]
            verdict = "ok" if not left and not extra else "MISS"
            tally[method][1] += verdict == "ok"
            print(
                f"  {name:22s} {verdict:4s} removed {len(removed)}"
                f" (bad left in: {len(left)}, good removed: {len(extra)})"
                f"  max err {dva:.3f} deg, {dvm:.4f} pu, J {'passes' if j_ok else 'flags'}"
                + (f"  [{', '.join(extra)}]" if extra else "")
            )
    for method, (n, ok) in tally.items():
        print(f"{method}: {ok} of {n} cases clean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=20.0, help="error size in sd")
    ap.add_argument("--seed", type=int, default=None, help="add noise")
    ap.add_argument(
        "--beta-size",
        type=float,
        default=20.0,
        help="error size (sd) for HTI with a 1%% miss probability, 0 to skip",
    )
    ap.add_argument(
        "--zero-injection", action="store_true", help="bus 7 as a zero injection"
    )
    args = ap.parse_args()
    if args.beta_size > 0:
        METHODS["HTI-b"] = functools.partial(hti_identify, error_size=args.beta_size)
    zi = ZERO_INJECTION_BUSES if args.zero_injection else None
    if zi:
        for name, identify in METHODS.items():
            METHODS[name] = functools.partial(identify, zero_injection=zi)

    truth = pn.case14()
    pp.runpp(truth, numba=False)
    full = full_measurement_set(truth)
    if args.seed is not None:
        full = add_noise(full, np.random.default_rng(args.seed))
    thin = full[(full.element_type != "bus") | (full.meas_type == "v")]

    pairs = top_pairs(copy.deepcopy(CASE14), thin, N_PAIRS)
    print(f"k = {args.k:g} sd, noise seed {args.seed}, zero injection {zi}")
    report(truth, thin, pairs, args.k, "thin set (|V| and branch flows)", zi)
    report(truth, full, pairs, args.k, "full set", zi)


if __name__ == "__main__":
    main()
