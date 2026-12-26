"""Gross errors when the meter noise grows with the reading.

    python experiments/detection_noise_errors.py [--trials 200] [--jobs 4]
                                                 [--seed 0]

detection_noise.py runs clean draws only. Here one meter also has a gross
error, with the same noise (std dev sqrt(1 + (p z)^2) MW on a P or Q meter
reading z MW) and the same three ways to weight the estimator:

- flat: 1 MW on every P and Q meter, with both thresholds raised until the
  clean false alarm rate is back at 5%;
- true: the std devs the noise was drawn with;
- reading: the formula applied to the reading, which now includes the
  error, so an error that makes the reading larger also lowers the weight
  of the meter it sits on.

Every error is given both signs, "up" where it makes |z| larger and "down"
where it makes it smaller. Its size is the one the largest normalised
residual (LNR) test flags half the time with the true weights, and twice
that. The script prints how often each test fires and how often the
largest residual is on the bad meter, from draws of r = S e for p = 2 and
5%, and checks p = 2% with the estimator. Trial t uses the same noise in
every case, whatever --jobs is. Writes figures/detection_noise_errors.png.
About 4 minutes with four processes.
"""

import argparse
import multiprocessing
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from detection_load import scaled_case14
from detection_noise import THR_J, THR_RN, linear_model, lnr_half_error

from gridbad.measurements import full_measurement_set, growing_power_std
from gridbad.rates import (
    empirical_thresholds,
    format_rate,
    sample_tests,
    wilson_interval,
)
from gridbad.residuals import normalised_residuals
from gridbad.wls import estimate

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "detection_noise_errors.png"
)
# (meas_type, element_type, element), the first three as in detection_rate.py
TARGETS = {
    "P injection, bus 4": ("p", "bus", 3),
    "Q flow, line 2-3": ("q", "line", 2),
    "V magnitude, bus 14": ("v", "bus", 13),
    "P flow, line 1-2": ("p", "line", 0),
}
FRACTIONS = (0.02, 0.05)
CHECKED = 0.02
SIZES = (1, 2)  # times the half-rate error
CURVE = np.linspace(-3, 3, 25)
PLOTTED = ("P flow, line 1-2", "P injection, bus 4")
WEIGHTS = ("flat", "true", "reading")
DRAWS = 20000


def start_worker(net, meas, noise_std, errors, thresholds, seed):
    global NET, MEAS, NOISE_STD, ERRORS, THRESHOLDS, SEED
    NET, MEAS, NOISE_STD, ERRORS = net, meas, noise_std, errors
    THRESHOLDS, SEED = thresholds, seed


def weight_std(name, meas, reading, p):
    """Std devs the estimator is weighted with, given what the meters read."""
    if name == "flat":
        return meas.std_dev
    value = meas.value if name == "true" else reading
    return growing_power_std(meas.assign(value=value), p)


def one_trial(t):
    """(chi-square fired, LNR fired, LNR fired on the bad meter) for each
    error and weighting.
    """
    draw = np.random.default_rng([SEED, t]).standard_normal(len(MEAS))
    noisy = MEAS.value + draw * NOISE_STD
    out = []
    for label, error in ERRORS:
        reading = noisy.copy()
        reading[label] += error
        for name in WEIGHTS:
            NET.measurement["value"] = reading
            NET.measurement["std_dev"] = weight_std(name, MEAS, reading, CHECKED)
            res = estimate(NET)
            rn = normalised_residuals(res)
            thr_j, thr_rn = THRESHOLDS[name]
            fired = np.nanmax(rn) > thr_rn
            named = res.meas_index[np.nanargmax(rn)] == label
            out.append((res.J > thr_j, fired, fired and named))
    return out


def predict(net, meas, p, label, error, name, thresholds, rng):
    """The same three rates from draws of r = S e. The weights follow the
    error but not the noise, and H is the one at the true state.
    """
    reading = meas.value.copy()
    reading[label] += error
    std = weight_std(name, meas, reading, p)
    return predict_with_std(net, meas, p, label, error, std, thresholds, rng)


def predict_with_std(net, meas, p, label, error, std, thresholds, rng):
    res = linear_model(net, meas, std)
    order = res.meas_index
    per_unit = res.std / std[order].to_numpy()
    (i,) = np.flatnonzero(order == label)
    bias = np.zeros(res.n_meas)
    bias[i] = error * per_unit[i]
    true_std = growing_power_std(meas, p)[order].to_numpy() * per_unit
    J, max_rn, row = sample_tests(res, true_std, DRAWS, rng, bias)
    fired = max_rn > thresholds[1]
    return np.mean(J > thresholds[0]), np.mean(fired), np.mean(fired & (row == i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    net = scaled_case14(1.0)
    meas = full_measurement_set(net)
    labels = {}
    for name, (mt, et, el) in TARGETS.items():
        mask = (meas.meas_type == mt) & (meas.element_type == et) & (meas.element == el)
        labels[name] = meas.index[mask][0]

    predicted = {}
    halves = {}
    thresholds = {}
    for p in FRACTIONS:
        noise_std = growing_power_std(meas, p)
        flat = linear_model(net, meas, meas.std_dev)
        per_unit = flat.std * (noise_std / meas.std_dev)[flat.meas_index].to_numpy()
        J, max_rn, _ = sample_tests(flat, per_unit, 50000, rng)
        flat_thr = empirical_thresholds(J, max_rn)
        thresholds[p] = {**dict.fromkeys(WEIGHTS, (THR_J, THR_RN)), "flat": flat_thr}
        half = lnr_half_error(linear_model(net, meas, noise_std), noise_std, THR_RN)
        halves[p] = half
        print(f"p = {p:.0%}, flat thresholds {flat_thr[0]:.1f} / {flat_thr[1]:.2f}")
        print("chi-square / LNR / LNR on the bad meter, r = S e")
        print(f"{'':<30}" + "".join(f"{w:>20}" for w in WEIGHTS))
        for target, label in labels.items():
            away = np.sign(meas.value[label])
            unit, scale = {"p": ("MW", 1), "q": ("Mvar", 1), "v": ("e-3 pu", 1000)}[
                TARGETS[target][0]
            ]
            for size in SIZES:
                for sign, way in ((1, "up"), (-1, "down")):
                    error = sign * away * size * half[label]
                    rates = [
                        predict(net, meas, p, label, error, w, thresholds[p][w], rng)
                        for w in WEIGHTS
                    ]
                    predicted[p, target, size, way] = (label, error, rates)
                    cells = "".join(
                        f"{' / '.join(f'{x:.2f}' for x in r):>20}" for r in rates
                    )
                    head = f"{target} {error * scale:+.1f} {unit}"
                    print(f"{head:<30}{cells}")
        print()

    cases = [key for key in predicted if key[0] == CHECKED]
    errors = [predicted[key][:2] for key in cases]
    noise_std = growing_power_std(meas, CHECKED)
    linear_model(net, meas, meas.std_dev)
    initargs = (net, meas, noise_std, errors, thresholds[CHECKED], args.seed)
    with multiprocessing.Pool(args.jobs, start_worker, initargs) as pool:
        flags = np.array(pool.map(one_trial, range(args.trials), chunksize=2))
    n = args.trials
    counts = flags.reshape(n, len(cases), len(WEIGHTS), 3).sum(axis=0)
    print(f"estimator, p = {CHECKED:.0%}, {n} draws, seed {args.seed}")
    outside = 0
    for key, row in zip(cases, counts):
        _, target, size, way = key
        print(f"{target}, {size} x half-rate error, {way}")
        for name, k, want in zip(WEIGHTS, row, predicted[key][2]):
            print(f"  {name:<8}" + ", ".join(format_rate(c, n) for c in k))
            lo, hi = wilson_interval(k, n)
            outside += np.sum((want < lo) | (want > hi))
    print(f"{outside} of {counts.size} intervals miss the predicted rate")

    p = FRACTIONS[-1]
    fig, axes = plt.subplots(1, 2, figsize=(6, 4), sharey=True)
    for ax, target in zip(axes, PLOTTED):
        label = labels[target]
        away = np.sign(meas.value[label])
        for c, w in enumerate(WEIGHTS):
            rates = [
                predict(
                    net,
                    meas,
                    p,
                    label,
                    away * size * halves[p][label],
                    w,
                    thresholds[p][w],
                    rng,
                )[1]
                for size in CURVE
            ]
            ax.plot(CURVE, rates, f"C{c}o-", ms=3, label=f"{w} weights")
        ax.set_title(f"{target}, p = {p:.0%}", fontsize=9)
        ax.set_xlabel(f"error / {halves[p][label]:.1f} MW, > 0 raises |z|")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("LNR flag rate")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG.relative_to(FIG.parent.parent)}")


if __name__ == "__main__":
    main()
