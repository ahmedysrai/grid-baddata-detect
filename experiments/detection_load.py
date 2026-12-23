"""Do the gross error detection rates change with the load?

    python experiments/detection_load.py [--trials 200] [--jobs 4] [--seed 0]

detection_rate.py runs at the base load only. In the linearised model both
tests see an error of k standard deviations on meter i through k^2 S_ii
alone (gridbad.rates), so what the load can change is S_ii. For case14
with loads and generation scaled by 0.5 to 2 the script prints:

- the predicted flag rates next to the ones detection_rate.py measured
  (copied from NOTES.md, 2026-11-21);
- the error each test flags half the time, for the three targets of
  detection_rate.py, and the largest change over all 82 meters;
- the meters that need the largest errors at the base load;
- a check with the estimator at scales 0.5, 1 and 2: each target gets the
  error the chi-square test, and then the largest normalised residual
  (LNR) test, should flag half the time at the base load.

The thresholds are the chi-square 95% point and the Sidak value. Trial t
uses the same noise at every scale and for every target, whatever --jobs
is. Writes figures/detection_load.png. About 2.5
minutes with four processes.
"""

import argparse
import multiprocessing
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.chi2 import chi2_threshold
from gridbad.measurements import add_noise, full_measurement_set, load_measurements
from gridbad.rates import (
    chi2_flag_rate,
    format_rate,
    half_rate_errors,
    residual_flag_rate,
)
from gridbad.residuals import (
    normalised_residuals,
    sensitivity_diagonal,
    sidak_lnr_threshold,
)
from gridbad.wls import estimate

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = pathlib.Path(__file__).resolve().parent.parent / "figures" / "detection_load.png"
SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
CHECKED = (0.5, 1.0, 2.0)
ALPHA = 0.05
M, N = 82, 27
THR_J = chi2_threshold(M, N, 1 - ALPHA)
THR_RN = sidak_lnr_threshold(M, ALPHA)
# (meas_type, element_type, element) as in detection_rate.py, and its
# chi-square and LNR rates at k = 2, 4, 6, 8, 10
KS = (2, 4, 6, 8, 10)
TARGETS = {
    "P injection, bus 4": ("p", "bus", 3),
    "Q flow, line 2-3": ("q", "line", 2),
    "V magnitude, bus 14": ("v", "bus", 13),
}
MEASURED = {
    "P injection, bus 4": (
        (0.06, 0.08, 0.17, 0.47, 0.72),
        (0.04, 0.17, 0.47, 0.81, 0.95),
    ),
    "Q flow, line 2-3": (
        (0.06, 0.29, 0.73, 0.96, 1.00),
        (0.07, 0.56, 0.97, 1.00, 1.00),
    ),
    "V magnitude, bus 14": (
        (0.04, 0.30, 0.79, 0.98, 1.00),
        (0.06, 0.64, 0.98, 1.00, 1.00),
    ),
}


def scaled_case14(factor):
    net = pn.case14()
    net.load.p_mw *= factor
    net.load.q_mvar *= factor
    net.gen.p_mw *= factor
    pp.runpp(net, numba=False)
    return net


def sensitivity(net, meas):
    """S_ii at the noise-free estimate, in the order of `meas`. Leaves the
    rows of `meas` loaded in `net`.
    """
    load_measurements(net, meas)
    res = estimate(net)
    return pd.Series(sensitivity_diagonal(res), index=res.meas_index)[meas.index]


def name_of(net, row):
    quantity = "|V|" if row.meas_type == "v" else row.meas_type.upper()
    if row.element_type == "bus":
        return f"{quantity} bus {row.element + 1}"
    ends = (
        ("from_bus", "to_bus") if row.element_type == "line" else ("hv_bus", "lv_bus")
    )
    a, b = net[row.element_type].loc[row.element, list(ends)]
    return f"{quantity} {row.element_type} {a + 1}-{b + 1}"


def start_worker(cases, errors, seed):
    global CASES, ERRORS, SEED
    CASES, ERRORS, SEED = cases, errors, seed


def one_trial(job):
    """Flags (chi-square, LNR) for no error and for each (label, k)."""
    scale, t = job
    net, base = CASES[scale]
    noisy = add_noise(base, np.random.default_rng([SEED, t])).value
    flags = []
    for label, k in [(None, 0.0), *ERRORS]:
        z = noisy.copy()
        if label is not None:
            z[label] += k * base.std_dev[label]
        # writing the values into the loaded table is twice as fast as
        # load_measurements for every estimate
        net.measurement["value"] = z
        res = estimate(net)
        flags.append((res.J > THR_J, np.nanmax(normalised_residuals(res)) > THR_RN))
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cases = {}
    for s in SCALES:
        net = scaled_case14(s)
        cases[s] = (net, full_measurement_set(net))
    s_ii = {s: sensitivity(net, meas) for s, (net, meas) in cases.items()}
    net, meas = cases[1.0]
    assert len(meas) == M and 2 * len(net.bus) - 1 == N
    labels = {}
    for name, (mt, et, el) in TARGETS.items():
        mask = (meas.meas_type == mt) & (meas.element_type == et) & (meas.element == el)
        labels[name] = meas.index[mask][0]

    print("base load, predicted rate (measured by detection_rate.py)")
    print(f"{'':<20} {'':<5}" + "".join(f"{f'k = {k}':>13}" for k in KS))
    for name, label in labels.items():
        s = s_ii[1.0][label]
        predicted = (
            chi2_flag_rate(s, KS, M - N, THR_J),
            residual_flag_rate(s, np.array(KS), THR_RN),
        )
        for test, p, q in zip(("chi2", "LNR"), predicted, MEASURED[name]):
            cells = "".join(f"  {a:.2f} ({b:.2f})" for a, b in zip(p, q))
            print(f"{name:<20} {test:<5}{cells}")

    half = {}
    for s in SCALES:
        sizes = half_rate_errors(s_ii[s], M - N, THR_J, THR_RN)
        half[s] = [pd.Series(k, index=s_ii[s].index) for k in sizes]
    ratio = (half[1.0][0] / half[1.0][1]).iloc[0]
    print(f"\nerror flagged half the time, sd (chi-square is {ratio:.3f} x LNR)")
    print("scale  " + "  ".join(f"{n:>19}" for n in TARGETS) + "   largest change")
    for s in SCALES:
        cells = [f"{half[s][0][i]:.2f} / {half[s][1][i]:.2f}" for i in labels.values()]
        change = half[s][1] / half[1.0][1] - 1
        worst = change.abs().idxmax()
        note = f"{change[worst]:+.1%} {name_of(net, meas.loc[worst])}"
        print(
            f"{s:>5.2f}  "
            + "  ".join(f"{c:>19}" for c in cells)
            + f"   {note if s != 1.0 else '-'}"
        )

    print("\nhardest meters at the base load: S_ii, chi-square / LNR error in sd")
    for i, s in s_ii[1.0].sort_values().head(6).items():
        chi, own = half[1.0][0][i], half[1.0][1][i]
        print(f"  {name_of(net, meas.loc[i]):<16} {s:.3f}  {chi:5.2f} / {own:5.2f}")

    errors = [(i, half[1.0][test][i]) for i in labels.values() for test in (0, 1)]
    jobs = [(s, t) for s in CHECKED for t in range(args.trials)]
    checked = {s: cases[s] for s in CHECKED}
    with multiprocessing.Pool(
        args.jobs, start_worker, (checked, errors, args.seed)
    ) as pool:
        flags = np.array(pool.map(one_trial, jobs, chunksize=10))
    counts = flags.reshape(len(CHECKED), args.trials, -1, 2).sum(axis=1)

    n = args.trials
    print(f"\nestimator, {n} draws per scale, seed {args.seed}: flagged (95% interval)")
    for a, s in enumerate(CHECKED):
        chi, lnr = (format_rate(c, n) for c in counts[a, 0])
        print(f"scale {s}: no error      chi-square {chi}, LNR {lnr}")
        for b, (name, i) in enumerate(labels.items()):
            chi = format_rate(counts[a, 1 + 2 * b, 0], n)
            lnr = format_rate(counts[a, 2 + 2 * b, 1], n)
            want = chi2_flag_rate(s_ii[s][i], errors[2 * b][1], M - N, THR_J)
            own = residual_flag_rate(s_ii[s][i], errors[2 * b + 1][1], THR_RN)
            print(
                f"  {name:<20} chi-square {chi}, predicted {want:.2f}; "
                f"LNR {lnr}, predicted {own:.2f}"
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 4))
    for c, (name, i) in enumerate(labels.items()):
        ax1.plot(SCALES, [half[s][0][i] for s in SCALES], f"C{c}o-", ms=3, label=name)
        ax1.plot(SCALES, [half[s][1][i] for s in SCALES], f"C{c}s--", ms=3)
    ax1.set_ylim(
        0, 1.35 * max(half[s][0][labels["P injection, bus 4"]] for s in SCALES)
    )
    ax1.set_xlabel("load and generation scale")
    ax1.set_ylabel("error flagged half the time (sd)")
    ax1.set_title("chi-square solid, LNR dashed", fontsize=9)
    ax1.legend(fontsize=7)
    for s, colour in ((0.5, "C3"), (2.0, "C4")):
        change = 100 * (half[s][1] / half[1.0][1] - 1)
        ax2.plot(np.sort(change), np.arange(1, M + 1), color=colour, label=f"scale {s}")
    ax2.set_xlabel("change from base load (%)")
    ax2.set_ylabel("meters at or below")
    ax2.set_title(f"change in that error, all {M} meters", fontsize=9)
    ax2.legend(fontsize=7)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG.relative_to(FIG.parent.parent)}")


if __name__ == "__main__":
    main()
