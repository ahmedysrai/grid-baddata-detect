"""Can the weights be computed from something better than the reading?

    python experiments/detection_noise_weights.py [--trials 200] [--jobs 4]
                                                  [--seed 0]

The noise is the one of detection_noise.py at p = 5%: a P or Q meter
reading z MW has a std dev of sqrt(1 + (p z)^2) MW. detection_noise_errors.py
found that weights computed from the reading hide part of an error that
raises |z|. This script puts another value in the formula:

- true: the noise-free value, which nobody has;
- reading: the reading itself, error included;
- fitted: h(x_hat) of a first estimate with the reading weights, then a
  second estimate with the new ones;
- left out: from the same first estimate, z_i - r_i / S_ii, the value the
  other meters predict for meter i;
- forecast: the value at 0.8, 0.9, 1.1 or 1.2 times the load and
  generation, a forecast that is off by the same factor everywhere and
  has never seen the reading.

One meter has the error the largest normalised residual (LNR) test flags
half the time with the true weights, with both signs: "up" makes |z|
larger. The rates come from draws of r = S e for four meters. The two
P meters of the figure, and clean data, are also run through the estimator.
Trial t uses the same noise in every case, whatever --jobs is. Writes
figures/detection_noise_weights.png. About 5 minutes with four processes.
"""

import argparse
import itertools
import multiprocessing
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from detection_load import scaled_case14
from detection_noise import THR_J, THR_RN, linear_model, lnr_half_error
from detection_noise_errors import PLOTTED, TARGETS, predict_with_std

from gridbad.measurements import full_measurement_set, growing_power_std
from gridbad.rates import format_rate, wilson_interval
from gridbad.residuals import (
    left_out_readings,
    normalised_residuals,
    sensitivity_matrix,
)
from gridbad.wls import estimate, fitted_readings, meter_units

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "detection_noise_weights.png"
)
P = 0.05
SCALES = (0.8, 0.9, 1.1, 1.2)
CHECKED = ("true", "reading", "fitted", "left out", "forecast 0.9", "forecast 1.1")
CURVE = np.linspace(-2.5, 2.5, 21)
PASSES = (1, 2, 5)


def std_from(meas, value):
    return growing_power_std(meas.assign(value=value), P)


def value_from_fit(net, meas, label, error, passes=1, left_out=False):
    """h(x_hat) with the error on `label` and no noise, on the linear model:
    the fit moves by (I - S) e. With `left_out`, z_i - r_i / S_ii instead.
    """
    bias = pd.Series(0.0, index=meas.index)
    bias[label] = error
    value = meas.value + bias
    for _ in range(passes):
        weighted = meas.assign(std_dev=std_from(meas, value))
        res = linear_model(net, meas, weighted.std_dev)
        units = meter_units(res, weighted)
        e = bias[res.meas_index].to_numpy() / units
        S = sensitivity_matrix(res)
        r = S @ e / (np.diag(S) if left_out else 1.0)
        value = meas.value + pd.Series((e - r) * units, res.meas_index)
    return value


def weight_values(net, meas, forecasts, label, error):
    """The value each weighting puts in the formula, without noise."""
    reading = meas.value.copy()
    reading[label] += error
    return {
        "true": meas.value,
        "reading": reading,
        "fitted": value_from_fit(net, meas, label, error),
        "left out": value_from_fit(net, meas, label, error, left_out=True),
        **forecasts,
    }


def start_worker(net, meas, forecasts, errors, seed):
    global NET, MEAS, FORECASTS, ERRORS, SEED
    NET, MEAS, FORECASTS, ERRORS, SEED = net, meas, forecasts, errors, seed


def one_trial(t):
    """(chi-square fired, LNR fired, LNR fired on the bad meter) for each
    error and each weighting in CHECKED.
    """
    draw = np.random.default_rng([SEED, t]).standard_normal(len(MEAS))
    noisy = MEAS.value + draw * growing_power_std(MEAS, P)
    out = []
    for label, error in ERRORS:
        reading = noisy.copy()
        reading[label] += error
        values = {"true": MEAS.value, "reading": reading, **FORECASTS}
        NET.measurement["value"] = reading
        for name in CHECKED:
            std = std_from(MEAS, values[name])
            NET.measurement["std_dev"] = std
            res = estimate(NET)
            if name == "reading":
                used = MEAS.assign(value=reading, std_dev=std)
                values["fitted"] = fitted_readings(res, used)
                values["left out"] = left_out_readings(res, used)
            rn = normalised_residuals(res)
            fired = np.nanmax(rn) > THR_RN
            named = res.meas_index[np.nanargmax(rn)] == label
            out.append((res.J > THR_J, fired, fired and named))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    net = scaled_case14(1.0)
    meas = full_measurement_set(net)
    forecasts = {
        f"forecast {s}": full_measurement_set(scaled_case14(s)).value for s in SCALES
    }
    true_std = growing_power_std(meas, P)
    half = lnr_half_error(linear_model(net, meas, true_std), true_std, THR_RN)
    thresholds = (THR_J, THR_RN)

    def rates(value, label, error):
        std = std_from(meas, value)
        return predict_with_std(net, meas, P, label, error, std, thresholds, rng)

    labels = {}
    for target, (mt, et, el) in TARGETS.items():
        mask = (meas.meas_type == mt) & (meas.element_type == et) & (meas.element == el)
        labels[target] = meas.index[mask][0]

    print(f"p = {P:.0%}, chi-square / LNR / LNR on the bad meter, r = S e")
    predicted = {}
    first = next(iter(labels.values()))
    cases = [("clean", "", first, 0.0)]
    for target, label in labels.items():
        error = np.sign(meas.value[label]) * half[label]
        cases += [(target, "up", label, error), (target, "down", label, -error)]
    for target, way, label, error in cases:
        unit = 1000 if target.startswith("V") else 1
        print(f"{target} {way} {error * unit:+.1f}{' e-3 pu' if unit > 1 else ''}")
        for name, value in weight_values(net, meas, forecasts, label, error).items():
            r = predicted[target, way, name] = rates(value, label, error)
            print(f"  {name:<14}" + " / ".join(f"{x:.2f}" for x in r))

    print("\nLNR up / down after more passes")
    for target, left_out in itertools.product(PLOTTED, (False, True)):
        label = labels[target]
        cells = ""
        for passes in PASSES:
            pair = []
            for error in np.sign(meas.value[label]) * half[label] * np.array([1, -1]):
                value = value_from_fit(net, meas, label, error, passes, left_out)
                pair.append(rates(value, label, error)[1])
            cells += f"   {passes}: {pair[0]:.2f} / {pair[1]:.2f}"
        print(f"  {target}, {'left out' if left_out else 'fitted'}{cells}")

    checked = [c for c in cases if c[0] == "clean" or c[0] in PLOTTED]
    errors = [c[2:] for c in checked]
    linear_model(net, meas, meas.std_dev)
    initargs = (net, meas, forecasts, errors, args.seed)
    with multiprocessing.Pool(args.jobs, start_worker, initargs) as pool:
        flags = np.array(pool.map(one_trial, range(args.trials), chunksize=2))
    n = args.trials
    counts = flags.reshape(n, len(checked), len(CHECKED), 3).sum(axis=0)
    print(f"\nestimator, {n} draws, seed {args.seed}")
    outside = total = 0
    for (target, way, _, _), row in zip(checked, counts):
        print(f"{target} {way}")
        for name, k in zip(CHECKED, row):
            # with no bad meter there is nothing for the LNR test to name
            k = k[:2] if target == "clean" else k
            print(f"  {name:<14}" + ", ".join(format_rate(c, n) for c in k))
            want = np.array(predicted[target, way, name][: len(k)])
            lo, hi = wilson_interval(k, n)
            outside += np.sum((want < lo) | (want > hi))
            total += len(k)
    print(f"{outside} of {total} intervals miss the predicted rate")

    styles = {
        "true": "k-",
        "reading": "C0o-",
        "fitted": "C1s-",
        "left out": "C4^",
        "forecast 0.9": "C2--",
        "forecast 1.1": "C3--",
    }
    fig, axes = plt.subplots(1, 2, figsize=(6, 4), sharey=True)
    for ax, target in zip(axes, PLOTTED):
        label = labels[target]
        curves = {name: [] for name in styles}
        for size in CURVE:
            error = np.sign(meas.value[label]) * size * half[label]
            values = weight_values(net, meas, forecasts, label, error)
            for name in styles:
                curves[name].append(rates(values[name], label, error)[1])
        for name, style in styles.items():
            ax.plot(CURVE, curves[name], style, ms=3, lw=1.2, label=name)
        ax.set_title(f"{target}, p = {P:.0%}", fontsize=9)
        ax.set_xlabel(f"error / {half[label]:.1f} MW, > 0 raises |z|")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("LNR flag rate")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG.relative_to(FIG.parent.parent)}")


if __name__ == "__main__":
    main()
