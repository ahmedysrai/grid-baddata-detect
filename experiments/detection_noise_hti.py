"""Does estimating the errors together find both bad meters?

    python experiments/detection_noise_hti.py [--draws 30] [--trials 100]
                                              [--jobs 4] [--seed 0]

The pairs, signs and sizes of detection_noise_identify.py, with p = 5% noise
and weights from the value the other meters predict. Three ways to name the
bad meters:

- LNR: remove the largest normalised residual and test again, computing the
  weights again each time;
- HTI: hypothesis testing identification at a fixed level, with the LNR
  threshold for clearing a suspect;
- HTI-b: the same with a threshold per suspect, set so that an error of 40 sd
  is missed 1% of the time.

Both HTI versions compute the weights once and remove everything in one step.
A bad meter they leave in either was never a suspect or was cleared, and the
two are counted apart. The groups run on the linear model, every case on noise
of its own. For HTI it is linearised at the state the two errors alone pull the
estimate to, for LNR at the true state, since removing a meter moves the
estimate again. The pairs in CHECKED also go through the estimator, and the
script counts the draws on which HTI agrees with it from either state. Writes
figures/detection_noise_hti.png. About 5 minutes with four processes.
"""

import argparse
import dataclasses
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
from detection_noise_identify import (
    CHECKED,
    CHECKED_SIZE,
    SIZES,
    grouped_cases,
    identify,
    left_out_std,
    outcomes,
    residuals,
)
from detection_noise_pairs import P, pair_errors

from gridbad.measurements import (
    full_measurement_set,
    growing_power_std,
    load_measurements,
)
from gridbad.rates import format_rate
from gridbad.residuals import (
    hti_clear,
    hti_identify,
    hti_suspects,
    sensitivity_matrix,
)
from gridbad.wls import estimate, meter_units

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "detection_noise_hti.png"
)
METHODS = ("LNR", "HTI", "HTI-b")
ERROR_SIZES = {"HTI": None, "HTI-b": 40.0}  # b in sd, None for the fixed level
CLEAN_DRAWS = 1000


def in_meter_units(res, meas):
    """`res` with the rows of H in the units, signs and order of `meas`. Its
    residuals and std devs are left out, since every draw has its own.
    """
    H = pd.DataFrame(res.H * meter_units(res, meas)[:, None], res.meas_index)
    return dataclasses.replace(
        res,
        H=H.loc[meas.index].to_numpy(),
        meas_index=meas.index.to_numpy(),
        residual=None,
        std=None,
        h=None,
    )


def shifted_model(net, meas, errors):
    """The linear model at the state `errors` pull a noise-free estimate to.

    Returns the estimate as `in_meter_units` does, `meas` with the values h
    has there, and what is left of `errors` in the residuals. The readings are
    those values plus what is left plus noise, so `hti_linear` takes the three
    in place of the true state, the true values and the errors.
    """
    rows = meas.assign(value=meas.value + errors)
    rows["std_dev"] = left_out_std(net, rows, meas.std_dev)
    load_measurements(net, rows)
    res = estimate(net)
    left = pd.Series(res.residual * meter_units(res, rows), res.meas_index)
    left = left[meas.index]
    return in_meter_units(res, rows), meas.assign(value=rows.value - left), left


def hti_linear(res, meas, e):
    """Suspects, then what each HTI version removes, from every draw of the
    linear model: 3 x draws x meters.

    `res` is an estimate with H in the units, signs and order of `meas`, which
    holds the values h has there. `e` is what the readings differ from those
    by, draws x meters.
    """
    value, floor = meas.value.to_numpy(), meas.std_dev.to_numpy()
    grows = np.where(meas.meas_type.isin(["p", "q"]), P, 0.0)
    r, s_ii = residuals(
        res.H, e, np.hypot(floor, grows * (value + e)), np.ones(e.shape, dtype=bool)
    )
    left_out = value + e - r / s_ii
    out = np.zeros((1 + len(ERROR_SIZES), *e.shape), dtype=bool)
    for t, std in enumerate(np.hypot(floor, grows * left_out)):
        draw = dataclasses.replace(res, std=std)
        S = sensitivity_matrix(draw)
        draw = dataclasses.replace(draw, residual=S @ e[t])
        s = hti_suspects(draw, S=S)
        out[0, t, s] = True
        for k, b in enumerate(ERROR_SIZES.values(), 1):
            out[k, t, hti_clear(draw, s, THR_RN, b, S=S)] = True
    return out


def start_worker(net, res, meas, half, checked, seed):
    global NET, RES, MEAS, HALF, CHECKED_ERRORS, SHIFTED, SEED
    NET, RES, MEAS, HALF, CHECKED_ERRORS, SEED = net, res, meas, half, checked, seed
    SHIFTED = [shifted_model(net, meas, errors) for errors in checked]


def run_draws(errors, draws, stream):
    """What each method removes in every draw, methods x draws x meters, and
    the HTI suspects, draws x meters.
    """
    std = growing_power_std(MEAS, P).to_numpy()
    noise = np.random.default_rng(stream).standard_normal((draws, len(MEAS))) * std
    lnr = identify(RES.H, MEAS, noise + errors.to_numpy(), "left out")
    res, there, left = shifted_model(NET, MEAS, errors)
    suspects, *hti = hti_linear(res, there, noise + left.to_numpy())
    return np.stack([lnr, *hti]), suspects


def scan_one(job):
    """For each method: the three rates of `outcomes`, and the rate at which a
    bad meter was never a suspect.
    """
    k, case, draws = job
    errors = pair_errors(MEAS, HALF, *case)
    bad = errors.to_numpy() != 0
    removed, suspects = run_draws(errors, draws, [SEED, 1, k])
    unlisted = (~suspects[:, bad]).any(axis=1).mean()
    rates = [outcomes(out, bad).mean(axis=0) for out in removed]
    return np.column_stack([rates, [np.nan, unlisted, unlisted]])


def clean_draws(k):
    """How many of 100 draws without a gross error lose a meter, per method."""
    none = pd.Series(0.0, index=MEAS.index)
    return run_draws(none, 100, [SEED, 2, k])[0].any(axis=2).sum(axis=1)


def one_trial(t):
    """The outcomes of one noise draw in the estimator, per case and version,
    each followed by whether the linear model at the true state removes the
    same meters, and whether the one at the shifted state does.
    """
    draw = np.random.default_rng([SEED, 3, t]).standard_normal(len(MEAS))
    noise = draw * growing_power_std(MEAS, P)
    out = []
    for errors, (res, there, left) in zip(CHECKED_ERRORS, SHIFTED):
        e = noise + errors
        _, *at_true = hti_linear(RES, MEAS, e.to_numpy()[None, :])
        _, *shifted = hti_linear(res, there, (noise + left).to_numpy()[None, :])
        rows = MEAS.assign(value=MEAS.value + e)
        rows["std_dev"] = left_out_std(NET, rows, MEAS.std_dev)
        for b, *expected in zip(ERROR_SIZES.values(), at_true, shifted):
            labels, _ = hti_identify(NET, rows, threshold=THR_RN, error_size=b)
            removed = MEAS.index.isin(labels)[None, :]
            same = [(removed == linear).all() for linear in expected]
            out.append([*outcomes(removed, errors.to_numpy() != 0)[0], *same])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    net = scaled_case14(1.0)
    meas = full_measurement_set(net)
    label_of = {name_of(net, row): row.Index for row in meas.itertuples()}
    true_std = growing_power_std(meas, P)
    half = lnr_half_error(linear_model(net, meas, true_std), true_std, THR_RN)
    res = in_meter_units(linear_model(net, meas, meas.std_dev), meas)

    cases, groups = grouped_cases(net, meas, half, args.seed)
    checked = [
        (tuple(label_of[name] for name in pair), sign, CHECKED_SIZE)
        for pair, sign in CHECKED
    ]
    errors = [pair_errors(meas, half, *case) for case in checked]
    initargs = (net, res, meas, half, errors, args.seed)
    with multiprocessing.Pool(args.jobs, start_worker, initargs) as pool:
        jobs = [(k, case, args.draws) for k, case in enumerate(cases)]
        rates = np.array(pool.map(scan_one, jobs, chunksize=10))
        clean = sum(pool.map(clean_draws, range(CLEAN_DRAWS // 100), chunksize=1))
        flags = np.array(pool.map(one_trial, range(args.trials), chunksize=2))

    print(f"linear model, p = {P:.0%}, {args.draws} draws per case, seed {args.seed}")
    print(f"a meter removed with no gross error, {CLEAN_DRAWS} draws:")
    for name, k in zip(METHODS, clean):
        print(f"  {name:<6}{format_rate(k, CLEAN_DRAWS)}")
    print("a bad meter left in / a good one removed / exactly the two removed,")
    print("a bad meter not a suspect, and the cases where exactly the two go in")
    print("under half the draws")
    mean = {}
    for group in dict.fromkeys(g for g, _ in groups):
        for size in SIZES:
            here = [k for k, g in enumerate(groups) if g == (group, size)]
            mean[group, size] = rates[here].mean(axis=0)
            print(f"{group}, {size} x half-rate error, {len(here)} cases")
            low = (rates[here, :, 2] < 0.5).sum(axis=0)
            for name, row, k in zip(METHODS, mean[group, size], low):
                cells = " / ".join(f"{x:.2f}" for x in row[:3])
                unlisted = "    " if name == "LNR" else f"{row[3]:.2f}"
                print(f"  {name:<6}{cells}   {unlisted}   {k}")

    n = args.trials
    counts = flags.sum(axis=0).reshape(len(checked), len(ERROR_SIZES), 5)
    print(f"\nestimator, {n} draws, {CHECKED_SIZE} x half-rate error, then the draws")
    print(
        "in which the linear model at the true / shifted state removes the same meters"
    )
    for (pair, sign), rows in zip(CHECKED, counts):
        ends = (f"{p} {'up' if s > 0 else 'down'}" for p, s in zip(pair, sign))
        print(", ".join(ends))
        for name, k in zip(ERROR_SIZES, rows):
            cells = ", ".join(format_rate(c, n) for c in k[:3])
            print(f"  {name:<6}{cells}   {k[3]} / {k[4]} of {n}")

    shown = list(dict.fromkeys(g for g, _ in groups))
    fig, axes = plt.subplots(2, len(shown), figsize=(6, 4), sharex=True, sharey=True)
    for col, group in enumerate(shown):
        for ax, what in zip(axes[:, col], (0, 1)):
            for m, (name, style) in enumerate(zip(METHODS, ("C1-.", "C0--", "k-"))):
                y = [mean[group, size][m, what] for size in SIZES]
                ax.plot(range(len(SIZES)), y, style, marker="o", ms=3, label=name)
            ax.set_xticks(range(len(SIZES)), SIZES)
            ax.grid(alpha=0.3)
        axes[0, col].set_title(group.replace(", ", ",\n"), fontsize=8)
        axes[1, col].set_xlabel("error, x half-rate", fontsize=8)
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel("a bad meter left in", fontsize=8)
    axes[1, 0].set_ylabel("a good meter removed", fontsize=8)
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG.relative_to(FIG.parent.parent)}")


if __name__ == "__main__":
    main()
