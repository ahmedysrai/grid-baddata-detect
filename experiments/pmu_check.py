"""Does one PMU angle catch the stealthy bus 14 attack?

    python experiments/pmu_check.py [--trials 50] [--calib 500] [--seed 0]

Same exact AC attack as stealthy_attack.py (shift the estimated angle of
bus 14 by c degrees), but the measurement set now has one PMU voltage angle
on top of the 82 SCADA meters, and the attacker cannot write to it: its
entry of a is set to zero. Three placements are compared: no PMU, a PMU at
bus 9 (a neighbour of bus 14) and a PMU at bus 14 itself. The first draw is
also run with the attacker owning the bus 14 PMU, as a check that the
attack is then invisible again.

Thresholds are set per placement, since the PMU row changes m: the 95%
points of J(x) and the largest normalised residual over --calib clean
draws from a separate noise stream. Failed estimates count as flagged, as
in stealthy_attack.py. Prints the fraction of --trials noise draws flagged
by each test with its 95% Wilson interval and writes figures/pmu_check.png
(bars are the same intervals). About 8 minutes with the defaults.
"""

import argparse
import copy
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.attack import ac_attack, apply_attack, meters_touched, state_position
from gridbad.chi2 import chi2_threshold
from gridbad.measurements import (
    add_noise,
    full_measurement_set,
    load_measurements,
    pmu_angle_measurements,
)
from gridbad.rates import empirical_thresholds, format_rate, wilson_interval
from gridbad.residuals import normalised_residuals, sidak_lnr_threshold
from gridbad.wls import estimate

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

CASE14 = pn.case14()
TARGET_BUS = 13  # bus 14 in the IEEE numbering
# label -> PMU buses (0-based)
PLACEMENTS = {"no PMU": [], "PMU at bus 9": [8], "PMU at bus 14": [13]}
SHIFTS_DEG = (0, 0.25, 0.5, 1, 2, 5)
FIG = pathlib.Path(__file__).resolve().parent.parent / "figures" / "pmu_check.png"


def run(meas):
    net = copy.deepcopy(CASE14)
    load_measurements(net, meas)
    return estimate(net)


def flags(res, thresholds):
    """(chi-square fired, LNR fired) at the given (J, max r_N) thresholds."""
    j_thr, rn_thr = thresholds
    return res.J > j_thr, np.nanmax(normalised_residuals(res)) > rn_thr


def measurement_set(scada, truth, buses, rng):
    """SCADA rows with noise plus PMU angle rows at `buses`, own noise."""
    noisy = add_noise(scada, rng)
    pmu = add_noise(pmu_angle_measurements(truth, buses), rng)
    return pd.concat([noisy, pmu], ignore_index=True)


def attack(meas, clean, shift, pmu_rows, sn_mva, owns_pmu=False):
    c = np.zeros(clean.n_states)
    c[state_position(clean, TARGET_BUS, "va")] = np.radians(shift)
    a = ac_attack(clean, c)
    if not owns_pmu:
        a[np.isin(clean.meas_index, pmu_rows)] = 0.0
    try:
        return run(apply_attack(meas, clean, a, sn_mva)), a
    except RuntimeError:
        return None, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--calib", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    truth = pn.case14()
    pp.runpp(truth, numba=False)
    scada = full_measurement_set(truth)

    thresholds = {}
    print(f"{args.calib} clean draws per placement, 95% points (textbook value)")
    for label, buses in PLACEMENTS.items():
        calib_rng = np.random.default_rng([args.seed, 1])
        calib = [
            run(measurement_set(scada, truth, buses, calib_rng))
            for _ in range(args.calib)
        ]
        thresholds[label] = empirical_thresholds(
            [r.J for r in calib], [np.nanmax(normalised_residuals(r)) for r in calib]
        )
        m, n = calib[0].n_meas, calib[0].n_states
        print(
            f"  {label:<14} J {thresholds[label][0]:5.1f} "
            f"({chi2_threshold(m, n):.1f}), max r_N {thresholds[label][1]:.2f} "
            f"({sidak_lnr_threshold(m):.2f})"
        )

    rng = np.random.default_rng(args.seed)

    flagged = {(p, s): np.zeros(2) for p in PLACEMENTS for s in SHIFTS_DEG}
    failures = 0
    for trial in range(args.trials):
        # one noise draw per trial, shared by all placements; the PMU rows
        # get their own noise after it
        noisy = add_noise(scada, rng)
        for label, buses in PLACEMENTS.items():
            pmu = add_noise(pmu_angle_measurements(truth, buses), rng)
            meas = pd.concat([noisy, pmu], ignore_index=True)
            pmu_rows = meas.index[len(noisy) :]
            clean = run(meas)
            for shift in SHIFTS_DEG:
                if shift == 0:
                    res = clean
                else:
                    res, _ = attack(meas, clean, shift, pmu_rows, truth.sn_mva)
                if res is None:
                    failures += 1
                    flagged[label, shift] += 1
                else:
                    flagged[label, shift] += flags(res, thresholds[label])
            if trial == 0 and buses == [TARGET_BUS]:
                print(f"first draw, PMU at bus 14, clean J = {clean.J:.1f}")
                print(" shift  PMU owned  meters      J   max r_N")
                for owns in (False, True):
                    res, a = attack(meas, clean, 2, pmu_rows, truth.sn_mva, owns)
                    rn = np.nanmax(normalised_residuals(res))
                    n = len(meters_touched(a))
                    print(
                        f"{2:>5}  {'yes' if owns else 'no':<9} {n:>6} {res.J:>7.1f} {rn:>8.2f}"
                    )

    t = args.trials
    print(f"\nfraction flagged over {t} draws, 95% Wilson interval")
    print(f"shift  {'placement':<14} {'chi-square':<17}  LNR")
    for shift in SHIFTS_DEG:
        for p in PLACEMENTS:
            k_chi, k_lnr = flagged[p, shift].astype(int)
            print(
                f"{shift:>5}  {p:<14} {format_rate(k_chi, t):<17}  "
                f"{format_rate(k_lnr, t)}"
            )
    print(f"estimator failures: {failures}")

    fig, axes = plt.subplots(1, 2, figsize=(6, 4), sharey=True)
    for ax, test, name in zip(axes, (0, 1), ("chi-square", "LNR")):
        for label in PLACEMENTS:
            k = np.array([flagged[label, s][test] for s in SHIFTS_DEG])
            lo, hi = wilson_interval(k, t)
            rate = k / t
            ax.errorbar(
                SHIFTS_DEG,
                rate,
                yerr=[rate - lo, hi - rate],
                marker="o",
                ms=3,
                capsize=2,
                label=label,
            )
        ax.axhline(0.05, color="grey", lw=0.8, ls=":")
        ax.set_title(name)
        ax.set_xlabel("angle shift at bus 14 (deg)")
    axes[0].set_ylabel("fraction of draws flagged")
    axes[0].legend()
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
