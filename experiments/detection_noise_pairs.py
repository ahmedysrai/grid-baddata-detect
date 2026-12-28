"""Do weights from the other meters still work with two bad meters?

    python experiments/detection_noise_pairs.py [--trials 200] [--jobs 4]
                                                [--seed 0]

detection_noise_weights.py computes the weight of meter i from the value
the other meters predict for it, z_i - r_i / S_ii, which has none of the
error on meter i in it. It does have the error on any other meter j,
multiplied by -S_ij / S_ii. Here every pair of the 82 meters is bad at
once, with the same noise (p = 5%) and the same three weightings:

- true: from the noise-free values, which nobody has;
- reading: from the readings, errors included;
- left out: from the value the other meters predict.

Each meter of a pair has the error the largest normalised residual (LNR)
test flags half the time when it is the only one, or twice that, in all
four sign combinations. The scan takes the LNR flag rate from draws of
r = S e with the same noise in every case, so the differences between
weightings are far less noisy than the rates. The pairs in CHECKED also go
through the estimator. Writes figures/detection_noise_pairs.png. About 3
minutes with four processes.
"""

import argparse
import dataclasses
import itertools
import multiprocessing
import os
import pathlib
import warnings

# --jobs processes with a full set of BLAS threads each take 6 times as long
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from detection_load import name_of, scaled_case14
from detection_noise import THR_RN, linear_model, lnr_half_error

from gridbad.measurements import full_measurement_set, growing_power_std
from gridbad.rates import format_rate, sample_tests, wilson_interval
from gridbad.residuals import (
    left_out_readings,
    normalised_residuals,
    sensitivity_matrix,
)
from gridbad.wls import estimate, meter_units

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "detection_noise_pairs.png"
)
P = 0.05
SIZES = (1, 2)  # times the error LNR flags half the time on its own
WEIGHTS = ("true", "reading", "left out")
SCAN_DRAWS = 1000
DRAWS = 20000
# pairs and signs run through the estimator, each also with both signs flipped
CHECKED = (
    (("P bus 4", "P bus 5"), (1, -1)),
    (("Q bus 1", "Q bus 2"), (1, 1)),
    (("P bus 1", "P line 1-2"), (1, 1)),
)
LISTED = 6


def weight_values(base, meas, errors):
    """The value each weighting puts in the std dev formula, without noise,
    in the order of `meas`. `base` is the estimate from the noise-free
    readings and `errors` the gross errors, in the units of the meters.
    """
    reading = meas.value + errors
    order = base.meas_index
    first = growing_power_std(meas.assign(value=reading), P)
    units = meter_units(base, meas)
    e = errors[order].to_numpy() / units
    S = sensitivity_matrix(with_std(base, meas, first))
    left_out = reading[order] - S @ e / np.diag(S) * units
    return {"true": meas.value, "reading": reading, "left out": left_out[meas.index]}


def with_std(base, meas, std):
    """`base` with other std devs, given in the units of the meters. H stays
    the one at the true state.
    """
    per_unit = std[base.meas_index].to_numpy() / np.abs(meter_units(base, meas))
    return dataclasses.replace(base, std=per_unit)


def flag_rates(base, meas, errors, draws, seed):
    """For each weighting: the LNR flag rate, the rate at which it fires on a
    meter in error, the row of z it fires on most often and the rate of that.
    The same seed gives the same noise.
    """
    bias = errors[base.meas_index].to_numpy() / meter_units(base, meas)
    true_std = with_std(base, meas, growing_power_std(meas, P)).std
    out = []
    for value in weight_values(base, meas, errors).values():
        res = with_std(base, meas, growing_power_std(meas.assign(value=value), P))
        rng = np.random.default_rng(seed)
        _, max_rn, row = sample_tests(res, true_std, draws, rng, bias)
        fired = max_rn > THR_RN
        counts = np.bincount(row[fired], minlength=base.n_meas)
        on_bad = counts[bias != 0].sum()
        top = counts.argmax()
        out.append(np.array([counts.sum(), on_bad, top * draws, counts[top]]) / draws)
    return np.array(out)


def pair_errors(meas, half, pair, signs, size):
    """Errors on two meters; sign +1 makes |z| larger (or z, if it reads 0)."""
    errors = pd.Series(0.0, index=meas.index)
    for label, sign in zip(pair, signs):
        away = -1.0 if meas.value[label] < 0 else 1.0
        errors[label] = sign * away * size * half[label]
    return errors


def start_worker(net, base, meas, half, checked, seed):
    global NET, BASE, MEAS, HALF, CHECKED_ERRORS, SEED
    NET, BASE, MEAS, HALF, CHECKED_ERRORS, SEED = net, base, meas, half, checked, seed


def scan_one(case):
    errors = pair_errors(MEAS, HALF, *case)
    return flag_rates(BASE, MEAS, errors, SCAN_DRAWS, SEED)[:, 0]


def one_trial(t):
    """(LNR fired, LNR fired on a bad meter) for each error case and weighting."""
    draw = np.random.default_rng([SEED, t]).standard_normal(len(MEAS))
    noisy = MEAS.value + draw * growing_power_std(MEAS, P)
    out = []
    for errors in CHECKED_ERRORS:
        reading = noisy + errors
        values = {"true": MEAS.value, "reading": reading}
        NET.measurement["value"] = reading
        for name in WEIGHTS:
            std = growing_power_std(MEAS.assign(value=values[name]), P)
            NET.measurement["std_dev"] = std
            res = estimate(NET)
            if name == "reading":
                used = MEAS.assign(value=reading, std_dev=std)
                values["left out"] = left_out_readings(res, used)
            rn = normalised_residuals(res)
            fired = np.nanmax(rn) > THR_RN
            out.append((fired, fired and errors[res.meas_index[np.nanargmax(rn)]] != 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    net = scaled_case14(1.0)
    meas = full_measurement_set(net)
    names = {row.Index: name_of(net, row) for row in meas.itertuples()}
    label_of = {name: label for label, name in names.items()}
    true_std = growing_power_std(meas, P)
    half = lnr_half_error(linear_model(net, meas, true_std), true_std, THR_RN)
    base = linear_model(net, meas, meas.std_dev)

    signs = list(itertools.product((1, -1), repeat=2))
    cases = list(itertools.product(itertools.combinations(meas.index, 2), signs, SIZES))
    checked = [
        (tuple(label_of[name] for name in pair), (flip * a, flip * b), 1)
        for pair, (a, b) in CHECKED
        for flip in (1, -1)
    ]
    errors = [pair_errors(meas, half, *case) for case in checked]
    initargs = (net, base, meas, half, errors, args.seed)
    with multiprocessing.Pool(args.jobs, start_worker, initargs) as pool:
        rates = np.array(pool.map(scan_one, cases, chunksize=50))
        flags = np.array(pool.map(one_trial, range(args.trials), chunksize=2))

    def describe(case):
        return " and ".join(
            f"{names[label]} {'up' if sign > 0 else 'down'}"
            for label, sign in zip(case[0], case[1])
        )

    size_of = np.array([case[2] for case in cases])
    for size in SIZES:
        here = np.flatnonzero(size_of == size)
        true = rates[here, 0]
        print(f"\n{size} x half-rate error, {len(here)} cases, p = {P:.0%}")
        print(f"true weights: median {np.median(true):.2f}, min {true.min():.2f}")
        for w in (1, 2):
            d = rates[here, w] - true
            lo, mid, hi = np.quantile(d, (0.01, 0.5, 0.99))
            print(
                f"{WEIGHTS[w]} - true: median {mid:+.3f}, 1 to 99% {lo:+.2f} to "
                f"{hi:+.2f}, min {d.min():+.2f}, max {d.max():+.2f}, "
                f"off by over 0.05 in {np.mean(np.abs(d) > 0.05):.1%}"
            )
            for k in here[np.argsort(d)[:LISTED]]:
                cells = " / ".join(f"{x:.2f}" for x in rates[k])
                print(f"  {describe(cases[k]):<42}{cells}")

    n = args.trials
    counts = flags.reshape(n, len(checked), len(WEIGHTS), 2).sum(axis=0)
    print(f"\nLNR / LNR on a bad meter, {DRAWS} draws of r = S e, then the")
    print(f"estimator with {n} draws, seed {args.seed}")
    outside = 0
    for case, error, row in zip(checked, errors, counts):
        print(describe(case))
        for name, k, found in zip(
            WEIGHTS, row, flag_rates(base, meas, error, DRAWS, args.seed)
        ):
            want, top = found[:2], names[base.meas_index[round(found[2])]]
            print(
                f"  {name:<9}{want[0]:.2f} / {want[1]:.2f}   "
                + ", ".join(format_rate(c, n) for c in k)
                + f"   mostly {top} ({found[3]:.2f})"
            )
            lo, hi = wilson_interval(k, n)
            outside += np.sum((want < lo) | (want > hi))
    print(f"{outside} of {counts.size} intervals miss the predicted rate")

    fig, axes = plt.subplots(1, 2, figsize=(6, 4), sharex=True, sharey=True)
    for ax, w in zip(axes, (1, 2)):
        for size, colour in zip(SIZES, ("C0", "C1")):
            here = size_of == size
            ax.plot(
                rates[here, 0],
                rates[here, w],
                ".",
                color=colour,
                ms=2,
                alpha=0.4,
                rasterized=True,
                label=f"{size} x half-rate error",
            )
        ax.plot([0, 1], [0, 1], "k-", lw=0.8)
        ax.set_title(f"{WEIGHTS[w]} weights", fontsize=9)
        ax.set_xlabel("LNR flag rate, true weights")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("LNR flag rate, these weights")
    axes[0].legend(fontsize=7, markerscale=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG.relative_to(FIG.parent.parent)}")


if __name__ == "__main__":
    main()
