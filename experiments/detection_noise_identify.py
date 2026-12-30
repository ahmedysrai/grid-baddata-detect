"""Which meters does repeated LNR removal take out when two are bad?

    python experiments/detection_noise_identify.py [--draws 200] [--trials 100]
                                                   [--jobs 4] [--seed 0]

detection_noise_pairs.py stops at the first flag. Here the meter with the
largest normalised residual is removed and the test repeated until nothing
is above the threshold, with p = 5% noise and four weightings:

- true: from the noise-free values, which nobody has;
- reading: from the readings, errors included;
- frozen: from the value the other meters predict, computed once with all
  82 meters in;
- left out: the same, computed again from the meters still in after every
  removal.

Two groups of pairs, all four sign combinations: the P or the Q injections
at the two ends of one branch, which were the worst pairs for detection, and
other pairs drawn at random. Errors are 2, 4 and 8 times the one the LNR test
flags half the time on its own. The groups run on the linear model, each
draw with weights from its own noisy readings; the pairs in CHECKED also go
through the estimator. Writes figures/detection_noise_identify.png. About 5
minutes with four processes.
"""

import argparse
import functools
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
from detection_noise_pairs import P, pair_errors

from gridbad.measurements import (
    full_measurement_set,
    growing_power_std,
    load_measurements,
)
from gridbad.rates import format_rate, wilson_interval
from gridbad.residuals import CRITICAL_TOL, left_out_readings, lnr_identify
from gridbad.wls import estimate, meter_units

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "detection_noise_identify.png"
)
SIZES = (2, 4, 8)  # times the error LNR flags half the time on its own
WEIGHTS = ("true", "reading", "frozen", "left out")
OTHER_PAIRS = 100
MAX_REMOVALS = 10
CHECKED = (
    (("P bus 4", "P bus 5"), (1, -1)),
    (("P bus 4", "P bus 5"), (1, 1)),
    (("Q bus 1", "Q bus 2"), (1, 1)),
)
CHECKED_SIZE = 4


def residuals(H, e, std, kept):
    """Residuals and S_ii of every draw, from the meters in `kept` (draws x
    meters). For a meter that is out, S_ii is 1 and the residual is its
    reading less what the others predict.
    """
    w = kept / std**2
    G = np.einsum("dm,mi,mj->dij", w, H, H, optimize=True)
    gain = np.linalg.inv(G)
    x = np.einsum("dij,dj->di", gain, (w * e) @ H)
    hgh = np.einsum("mi,dij,mj->dm", H, gain, H, optimize=True)
    return e - x @ H.T, 1.0 - w * hgh


def identify(H, meas, e, weighting):
    """Meters removed from each draw of the linear model, draws x meters.

    H and the total errors `e` are in the units and signs of `meas`, which
    holds the noise-free values.
    """
    value, floor = meas.value.to_numpy(), meas.std_dev.to_numpy()
    grows = np.where(meas.meas_type.isin(["p", "q"]), P, 0.0)

    def std_from(v):
        return np.hypot(floor, grows * v)

    kept = np.ones(e.shape, dtype=bool)
    std = np.broadcast_to(
        std_from(value if weighting == "true" else value + e), e.shape
    )
    reading_std = std
    active = np.arange(len(e))
    for k in range(MAX_REMOVALS):
        if weighting == "left out" or (weighting == "frozen" and k == 0):
            r, s_ii = residuals(H, e[active], reading_std[active], kept[active])
            left_out = (value + e)[active] - r / np.maximum(s_ii, CRITICAL_TOL)
            std = std.copy()
            std[active] = std_from(left_out)
        r, s_ii = residuals(H, e[active], std[active], kept[active])
        ok = kept[active] & (s_ii > CRITICAL_TOL)
        rn = np.zeros(r.shape)
        rn[ok] = np.abs(r[ok]) / (std[active][ok] * np.sqrt(s_ii[ok]))
        fired = rn.max(axis=1) > THR_RN
        active = active[fired]
        if not len(active):
            break
        kept[active, rn[fired].argmax(axis=1)] = False
    return ~kept


def left_out_std(net, rows, floor):
    """Std devs of `rows` from the values the other rows predict, after a
    first estimate weighted with the readings. `floor` is the constant part
    of the noise. Leaves the readings and their std devs loaded in `net`.
    """
    rows = rows.assign(std_dev=floor)
    first = rows.assign(std_dev=growing_power_std(rows, P))
    load_measurements(net, first)
    # a critical meter has no other source than its own reading
    value = left_out_readings(estimate(net), first).fillna(rows.value)
    return growing_power_std(rows.assign(value=value), P)


def start_worker(net, meas, H, half, checked, seed):
    global NET, MEAS, H_METER, HALF, CHECKED_ERRORS, SEED
    NET, MEAS, H_METER, HALF, CHECKED_ERRORS, SEED = net, meas, H, half, checked, seed


def outcomes(removed, bad):
    """(a bad meter left in, a good one removed, exactly the bad ones removed)
    for each row of `removed`.
    """
    missed = (~removed[:, bad]).any(axis=1)
    good_out = removed[:, ~bad].any(axis=1)
    return np.column_stack([missed, good_out, ~missed & ~good_out])


def scan_one(job):
    """Rates of the three outcomes for each weighting, and how often each
    meter was removed. The same noise in every case.
    """
    case, draws = job
    errors = pair_errors(MEAS, HALF, *case).to_numpy()
    true_std = growing_power_std(MEAS, P).to_numpy()
    noise = np.random.default_rng(SEED).standard_normal((draws, len(MEAS))) * true_std
    rates, removed = [], []
    for weighting in WEIGHTS:
        out = identify(H_METER, MEAS, noise + errors, weighting)
        rates.append(outcomes(out, errors != 0).mean(axis=0))
        removed.append(out.mean(axis=0))
    return np.array(rates), np.array(removed)


def one_trial(t):
    """The outcomes of one noise draw in the estimator, per case and weighting."""
    draw = np.random.default_rng([SEED, t]).standard_normal(len(MEAS))
    noisy = MEAS.value + draw * growing_power_std(MEAS, P)
    weigh = functools.partial(left_out_std, floor=MEAS.std_dev)
    out = []
    for errors in CHECKED_ERRORS:
        rows = MEAS.assign(value=noisy + errors)
        std = {
            "true": growing_power_std(MEAS, P),
            "reading": growing_power_std(rows, P),
            "frozen": weigh(NET, rows),
            "left out": rows.std_dev,
        }
        for name in WEIGHTS:
            labels, _ = lnr_identify(
                NET,
                rows.assign(std_dev=std[name]),
                threshold=THR_RN,
                max_removals=MAX_REMOVALS,
                weigh=weigh if name == "left out" else None,
            )
            removed = MEAS.index.isin(labels)[None, :]
            out.append(outcomes(removed, errors.to_numpy() != 0)[0])
    return out


def branch_end_pairs(net, meas):
    """Row labels of the P injections, and of the Q injections, at the two
    ends of every branch.
    """
    at_bus = meas[meas.element_type == "bus"]
    row = {(r.meas_type, r.element): r.Index for r in at_bus.itertuples()}
    ends = [*zip(net.line.from_bus, net.line.to_bus)]
    ends += [*zip(net.trafo.hv_bus, net.trafo.lv_bus)]
    return [tuple(sorted((row[q, a], row[q, b]))) for q in "pq" for a, b in ends]


def grouped_cases(net, meas, half, seed):
    """Every (pair, signs, size) to run and the (group, size) it counts in."""
    ends = branch_end_pairs(net, meas)
    rest = sorted(set(itertools.combinations(meas.index, 2)) - set(ends))
    picked = np.random.default_rng(seed).choice(len(rest), OTHER_PAIRS, False)
    cases, groups = [], []
    for pair in ends + [rest[k] for k in picked]:
        for sign in itertools.product((1, -1), repeat=2):
            errors = pair_errors(meas, half, pair, sign, 1)
            if pair not in ends:
                group = "other pairs"
            elif errors[pair[0]] * errors[pair[1]] > 0:
                group = "branch ends, same sign"
            else:
                group = "branch ends, opposite sign"
            for size in SIZES:
                cases.append((pair, sign, size))
                groups.append((group, size))
    return cases, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--trials", type=int, default=100)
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
    H = pd.DataFrame(base.H * meter_units(base, meas)[:, None], base.meas_index)
    H = H.loc[meas.index].to_numpy()

    cases, groups = grouped_cases(net, meas, half, args.seed)
    checked = [
        (tuple(label_of[name] for name in pair), sign, CHECKED_SIZE)
        for pair, sign in CHECKED
    ]
    errors = [pair_errors(meas, half, *case) for case in checked]
    initargs = (net, meas, H, half, errors, args.seed)
    with multiprocessing.Pool(args.jobs, start_worker, initargs) as pool:
        jobs = [(case, args.draws) for case in cases]
        rates = np.array([r for r, _ in pool.map(scan_one, jobs, chunksize=10)])
        predicted = pool.map(scan_one, [(case, 5000) for case in checked])
        flags = np.array(pool.map(one_trial, range(args.trials), chunksize=2))

    print(f"linear model, p = {P:.0%}, {args.draws} draws per case, seed {args.seed}")
    print("a bad meter left in / a good one removed / exactly the two removed,")
    print("and the cases where exactly the two go in under half the draws")
    mean = {}
    for group in dict.fromkeys(g for g, _ in groups):
        for size in SIZES:
            here = [k for k, g in enumerate(groups) if g == (group, size)]
            mean[group, size] = rates[here].mean(axis=0)
            print(f"{group}, {size} x half-rate error, {len(here)} cases")
            low = (rates[here, :, 2] < 0.5).sum(axis=0)
            for name, row, k in zip(WEIGHTS, mean[group, size], low):
                cells = " / ".join(f"{x:.2f}" for x in row)
                print(f"  {name:<9}{cells}   {k}")

    n = args.trials
    counts = flags.sum(axis=0).reshape(len(checked), len(WEIGHTS), 3)
    print(f"\n5000 draws of the linear model, then the estimator with {n} draws,")
    print(f"{CHECKED_SIZE} x half-rate error")
    outside = 0
    for (pair, sign), error, (want, removed), rows in zip(
        CHECKED, errors, predicted, counts
    ):
        print(
            ", ".join(
                f"{name} {'up' if s > 0 else 'down'} ({abs(error[label_of[name]]):.0f})"
                for name, s in zip(pair, sign)
            )
        )
        for name, w, out, k in zip(WEIGHTS, want, removed, rows):
            top = np.argsort(-out)[:4]
            print(
                f"  {name:<9}" + " / ".join(f"{x:.2f}" for x in w) + "   "
                "" + ", ".join(format_rate(c, n) for c in k)
            )
            print(
                "           removed: "
                + ", ".join(f"{names[meas.index[i]]} {out[i]:.2f}" for i in top)
            )
            lo, hi = wilson_interval(k, n)
            outside += np.sum((w < lo) | (w > hi))
    print(f"{outside} of {counts.size} intervals miss the predicted rate")

    shown = list(dict.fromkeys(g for g, _ in groups))
    fig, axes = plt.subplots(2, len(shown), figsize=(6, 4), sharex=True, sharey=True)
    for col, group in enumerate(shown):
        for ax, what in zip(axes[:, col], (0, 1)):
            for w, (name, style) in enumerate(
                zip(WEIGHTS, ("k-", "C3:", "C0--", "C1-."))
            ):
                y = [mean[group, size][w, what] for size in SIZES]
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
