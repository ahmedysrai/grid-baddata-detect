"""What if the meter noise grows with the reading?

    python experiments/detection_noise.py [--trials 200] [--jobs 4] [--seed 0]

The other experiments give every P and Q meter 1 MW of noise, whatever it
reads. Here the std dev is sqrt(1 + (p z)^2) MW for a meter reading z MW,
with p from 0 to 5%, and |V| keeps its 0.004 pu. The estimator is weighted
in one of three ways:

- flat: 1 MW on every P and Q meter, as before, so the weights are wrong;
- true: the std devs the noise was drawn with;
- reading: the same formula applied to the noisy reading, which is all an
  operator has.

From the linearised model r = S e the script prints the false alarm rates
of flat weights at the textbook thresholds, the meters whose normalised
residual spreads most, the thresholds that would bring both tests back to
5%, and the error in MW the largest normalised residual (LNR) test then
flags half the time against the error it needs with the true weights. The
clean rates are checked with the estimator for all three weightings.
Trial t
draws the same standard normals in every case, whatever --jobs is. Writes
figures/detection_noise.png. About 50 s with four processes.
"""

import argparse
import multiprocessing
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from detection_load import TARGETS, name_of, scaled_case14

from gridbad.chi2 import chi2_threshold
from gridbad.measurements import (
    add_noise,
    full_measurement_set,
    growing_power_std,
    load_measurements,
)
from gridbad.rates import (
    empirical_thresholds,
    format_rate,
    mismatched_noise,
    sample_clean_tests,
)
from gridbad.residuals import (
    normalised_residuals,
    sensitivity_diagonal,
    sidak_lnr_threshold,
)
from gridbad.wls import estimate

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = pathlib.Path(__file__).resolve().parent.parent / "figures" / "detection_noise.png"
FRACTIONS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
SCALES = (0.5, 1.0, 2.0)
CHECKED = ((0.02, 1.0), (0.02, 2.0), (0.05, 1.0))  # (fraction, load scale)
WEIGHTS = ("flat", "true", "reading")
ALPHA = 0.05
DRAWS = 50000
M, N = 82, 27
THR_J = chi2_threshold(M, N, 1 - ALPHA)
THR_RN = sidak_lnr_threshold(M, ALPHA)


def linear_model(net, meas, std):
    """Estimate from the noise-free readings with weights from `std`.
    Leaves the rows of `meas` loaded in `net`.
    """
    load_measurements(net, meas.assign(std_dev=std))
    return estimate(net)


def lnr_half_error(res, std, thr_rn):
    """Error, in MW, Mvar or pu, that moves each meter's own normalised
    residual to `thr_rn`. Its distribution is symmetric about that shift
    whatever the noise is, so this is the error flagged half the time.
    """
    s_ii = pd.Series(sensitivity_diagonal(res), index=res.meas_index)[std.index]
    return thr_rn * std / np.sqrt(s_ii)


def start_worker(cases, seed):
    global CASES, SEED
    CASES, SEED = cases, seed


def clean_trial(job):
    """Flags (chi-square, LNR) of one clean draw under each weighting."""
    case, t = job
    net, meas = CASES[case]
    noisy = add_noise(meas, np.random.default_rng([SEED, t]))
    flat = full_measurement_set(net).assign(value=noisy.value)
    weights = {
        "flat": flat.std_dev,
        "true": meas.std_dev,
        "reading": growing_power_std(flat, case[0]),
    }
    flags = []
    for name in WEIGHTS:
        net.measurement["value"] = noisy.value
        net.measurement["std_dev"] = weights[name]
        res = estimate(net)
        flags.append((res.J > THR_J, np.nanmax(normalised_residuals(res)) > THR_RN))
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    table = {}
    checked = {}
    print("flat weights, linear model, no bad data")
    print("scale   p      mean J   chi-square     LNR   thresholds for 5%")
    for scale in SCALES:
        net = scaled_case14(scale)
        meas = full_measurement_set(net)
        flat = linear_model(net, meas, meas.std_dev)
        order = flat.meas_index
        for p in FRACTIONS:
            std = growing_power_std(meas, p)
            per_unit = flat.std * (std / meas.std_dev)[order].to_numpy()
            mean_J, sd_rn = mismatched_noise(flat, per_unit)
            J, max_rn = sample_clean_tests(flat, per_unit, DRAWS, rng)
            thr = empirical_thresholds(J, max_rn, ALPHA)
            alarms = np.mean(J > THR_J), np.mean(max_rn > THR_RN)
            true = linear_model(net, meas, std)
            table[scale, p] = {
                "alarms": alarms,
                "sd_rn": pd.Series(sd_rn, index=order)[meas.index],
                "flat": lnr_half_error(flat, meas.std_dev, thr[1]),
                "true": lnr_half_error(true, std, THR_RN),
            }
            print(
                f"{scale:>5.1f} {p:>5.1%} {mean_J:>9.1f} {alarms[0]:>10.3f} "
                f"{alarms[1]:>9.3f}   {thr[0]:6.1f} / {thr[1]:.2f}"
            )
            if (p, scale) in CHECKED:
                checked[p, scale] = (net, meas.assign(std_dev=std))

    net = scaled_case14(1.0)
    meas = full_measurement_set(net)
    for p in (0.02, 0.05):
        sd = table[1.0, p]["sd_rn"].sort_values(ascending=False).head(5)
        cells = ", ".join(f"{name_of(net, meas.loc[i])} {v:.2f}" for i, v in sd.items())
        print(f"\nwidest r_N at p = {p:.0%}, base load (sd, 1 if the weights fit):")
        print(f"  {cells}")

    labels = {}
    for name, (mt, et, el) in TARGETS.items():
        mask = (meas.meas_type == mt) & (meas.element_type == et) & (meas.element == el)
        labels[name] = meas.index[mask][0]
    print("\nLNR, error flagged half the time at 5% false alarms, base load")
    print("(MW, Mvar or 1e-3 pu; flat weights / true weights)")
    print("    p " + "".join(f"{n:>22}" for n in TARGETS) + "   ratio, all meters")
    for p in FRACTIONS:
        a, b = table[1.0, p]["flat"], table[1.0, p]["true"]
        cells = ""
        for name, i in labels.items():
            unit = 1000 if TARGETS[name][0] == "v" else 1
            cells += f"{f'{a[i] * unit:.1f} / {b[i] * unit:.1f}':>22}"
        ratio = a / b
        below = [name_of(net, meas.loc[i]) for i in ratio.index[ratio < 0.99]]
        print(
            f"{p:>5.1%} {cells}   {ratio.min():.2f} to {ratio.max():.2f}, "
            f"median {ratio.median():.2f}, below 1: {', '.join(below) or 'none'}"
        )

    jobs = [(case, t) for case in CHECKED for t in range(args.trials)]
    with multiprocessing.Pool(args.jobs, start_worker, (checked, args.seed)) as pool:
        flags = np.array(pool.map(clean_trial, jobs, chunksize=10))
    n = args.trials
    counts = flags.reshape(len(CHECKED), n, len(WEIGHTS), 2).sum(axis=1)
    print(f"\nestimator, {n} clean draws, seed {args.seed}: flagged (95% interval)")
    for (p, scale), row in zip(CHECKED, counts):
        chi, lnr = table[scale, p]["alarms"]
        print(f"p = {p:.0%}, scale {scale}; flat predicted {chi:.2f} / {lnr:.2f}")
        for name, (a, b) in zip(WEIGHTS, row):
            print(
                f"  {name:<8} chi-square {format_rate(a, n)}, LNR {format_rate(b, n)}"
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 4))
    percent = [100 * p for p in FRACTIONS]
    for c, scale in enumerate(SCALES):
        chi, lnr = zip(*(table[scale, p]["alarms"] for p in FRACTIONS))
        ax1.plot(percent, chi, f"C{c}o-", ms=3, label=f"load x {scale:g}")
        ax1.plot(percent, lnr, f"C{c}s--", ms=3)
    ax1.axhline(ALPHA, color="0.5", lw=0.8)
    ax1.set_ylabel("false alarm rate, flat weights")
    ax1.set_title("chi-square solid, LNR dashed", fontsize=9)
    # with flat weights every meter needs the same factor, thr / 3.42
    start = {i: table[1.0, 0.0]["true"][i] for i in labels.values()}
    first = next(iter(start))
    sizes = [table[1.0, p]["flat"][first] / start[first] for p in FRACTIONS]
    ax2.plot(percent, sizes, "ko-", ms=3, label="flat weights, any meter")
    for c, (name, i) in enumerate(labels.items()):
        sizes = [table[1.0, p]["true"][i] / start[i] for p in FRACTIONS]
        ax2.plot(percent, sizes, f"C{c}s--", ms=3, label=name)
    ax2.set_ylim(0, None)
    ax2.set_ylabel("LNR half-rate error, p = 0 is 1")
    ax2.set_title("flat weights solid, true weights dashed", fontsize=9)
    for ax in (ax1, ax2):
        ax.set_xlabel("noise growth p (% of reading)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG.relative_to(FIG.parent.parent)}")


if __name__ == "__main__":
    main()
