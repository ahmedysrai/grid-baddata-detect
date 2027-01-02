"""Is LNR with HTI as a fallback better than either one on two bad meters?

    python experiments/detection_noise_switch.py [--draws 30] [--trials 100]
                                                 [--jobs 4] [--seed 0]

In detection_noise_hti.py LNR was ahead except on injections of opposite sign
at the two ends of a branch, where it takes out the good flow meter between
them. That leaves a trace: the meter LNR removed is a flow, and the injections
of the same kind at both of its ends have r_N above the HTI suspect level in
the first estimate. Here LNR runs first and its answer stands unless one of the
meters it removed is such a flow. Then HTI-b (an error of 40 sd missed 1% of
the time) starts again from all 82 meters and its answer is used. That is
"flow". "any" switches as well when LNR removed one of the two injections and
the flow and the other injection are the suspects.

The cases and noise of detection_noise_hti.py, plus one group more: a bad flow
meter and a bad injection at one of its ends, where removing the flow is right
and switching can do harm. The pairs in CHECKED also go through the estimator.
Writes figures/detection_noise_switch.png. About 10 minutes with four processes.
"""

import argparse
import functools
import itertools
import multiprocessing
import pathlib

# first, since it limits the BLAS threads before numpy loads
import detection_noise_hti as hti
import matplotlib.pyplot as plt
import numpy as np
from detection_load import name_of, scaled_case14
from detection_noise import THR_RN, linear_model, lnr_half_error
from detection_noise_identify import (
    CHECKED,
    CHECKED_SIZE,
    SIZES,
    grouped_cases,
    left_out_std,
    outcomes,
)
from detection_noise_pairs import P, pair_errors

from gridbad.measurements import (
    full_measurement_set,
    growing_power_std,
    load_measurements,
)
from gridbad.rates import format_rate
from gridbad.residuals import hti_identify, hti_suspects, lnr_identify
from gridbad.wls import estimate

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "detection_noise_switch.png"
)
METHODS = ("LNR", "HTI-b", "flow", "any")
FLOW_GROUP = "flow and one end"
# on the second, LNR takes out the good injection at the far end, bus 9
CHECKED = (
    *CHECKED,
    (("P line 4-5", "P bus 5"), (1, 1)),
    (("P line 9-10", "P bus 10"), (1, 1)),
)


def flow_ends(net, meas):
    """Positions in `meas` of every P and Q flow meter and of the injections
    of the same kind at the two ends of its branch, flows x 3.
    """
    at = {
        (r.element_type, r.meas_type, r.element): k
        for k, r in enumerate(meas.itertuples())
    }
    branches = [
        ("line", net.line.from_bus, net.line.to_bus),
        ("trafo", net.trafo.hv_bus, net.trafo.lv_bus),
    ]
    return np.array(
        [
            (at[kind, q, i], at["bus", q, a], at["bus", q, b])
            for q in "pq"
            for kind, start, end in branches
            for i, a, b in zip(start.index, start, end)
        ]
    )


def switches(removed, suspects, ends):
    """Draws in which LNR removed a meter that has the other two of its row in
    `ends` among the suspects, 2 x draws: counting only removed flows, then
    any of the three. `removed` and `suspects` are draws x meters.
    """
    flow, a, b = ends.T
    at_flow = (removed[:, flow] & suspects[:, a] & suspects[:, b]).any(axis=1)
    at_a = (removed[:, a] & suspects[:, flow] & suspects[:, b]).any(axis=1)
    at_b = (removed[:, b] & suspects[:, flow] & suspects[:, a]).any(axis=1)
    return np.stack([at_flow, at_flow | at_a | at_b])


def flow_cases(meas, ends):
    """(pair, signs, size) for every flow meter with each of its end
    injections.
    """
    pairs = [(f, inj) for f, *both in ends for inj in both]
    return [
        (tuple(meas.index[list(pair)]), sign, size)
        for pair in pairs
        for sign in itertools.product((1, -1), repeat=2)
        for size in SIZES
    ]


def start_worker(ends, *args):
    global ENDS
    ENDS = ends
    hti.start_worker(*args)


def all_methods(errors, draws, stream):
    """What each of METHODS removes, methods x draws x meters, and the draws
    in which each rule of `switches` goes over to HTI-b.
    """
    (lnr, _, hti_b), suspects = hti.run_draws(errors, draws, stream)
    use_hti = switches(lnr, suspects, ENDS)
    switched = np.where(use_hti[:, :, None], hti_b, lnr)
    return np.stack([lnr, hti_b, *switched]), use_hti


def scan_one(job):
    """The rates of `outcomes` per method, and how often each rule switches."""
    k, case, draws = job
    errors = pair_errors(hti.MEAS, hti.HALF, *case)
    removed, use_hti = all_methods(errors, draws, [hti.SEED, 1, k])
    bad = errors.to_numpy() != 0
    return [outcomes(out, bad).mean(axis=0) for out in removed], use_hti.mean(axis=1)


def clean_draws(k):
    """How many of 100 draws without a gross error lose a meter, per method."""
    none = 0.0 * hti.MEAS.value
    return all_methods(none, 100, [hti.SEED, 2, k])[0].any(axis=2).sum(axis=1)


def identify_rows(net, meas, rows, ends):
    """What each of METHODS removes from one set of readings in the estimator,
    methods x meters, and whether each rule of `switches` goes over to HTI-b.
    """
    weigh = functools.partial(left_out_std, floor=meas.std_dev)
    labels, _ = lnr_identify(net, rows, threshold=THR_RN, weigh=weigh)
    lnr = meas.index.isin(labels)
    rows = rows.assign(std_dev=weigh(net, rows))
    load_measurements(net, rows)
    res = estimate(net)
    suspects = meas.index.isin(res.meas_index[hti_suspects(res)])
    labels, _ = hti_identify(
        net, rows, threshold=THR_RN, error_size=hti.ERROR_SIZES["HTI-b"]
    )
    hti_b = meas.index.isin(labels)
    use_hti = switches(lnr[None], suspects[None], ends)[:, 0]
    return np.stack([lnr, hti_b, *np.where(use_hti[:, None], hti_b, lnr)]), use_hti


def one_trial(t):
    """Per checked case and method, the outcomes of one noise draw in the
    estimator and whether that method ends on the answer of HTI-b.
    """
    draw = np.random.default_rng([hti.SEED, 3, t]).standard_normal(len(hti.MEAS))
    noisy = hti.MEAS.value + draw * growing_power_std(hti.MEAS, P)
    out = []
    for errors in hti.CHECKED_ERRORS:
        rows = hti.MEAS.assign(value=noisy + errors)
        removed, use_hti = identify_rows(hti.NET, hti.MEAS, rows, ENDS)
        flags = outcomes(removed, errors.to_numpy() != 0)
        out.append(np.column_stack([flags, [False, True, *use_hti]]))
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
    res = hti.in_meter_units(linear_model(net, meas, meas.std_dev), meas)
    ends = flow_ends(net, meas)

    cases, groups = grouped_cases(net, meas, half, args.seed)
    extra = flow_cases(meas, ends)
    cases += extra
    groups += [(FLOW_GROUP, size) for *_, size in extra]
    checked = [
        (tuple(label_of[name] for name in pair), sign, CHECKED_SIZE)
        for pair, sign in CHECKED
    ]
    errors = [pair_errors(meas, half, *case) for case in checked]
    initargs = (ends, net, res, meas, half, errors, args.seed)
    with multiprocessing.Pool(args.jobs, start_worker, initargs) as pool:
        jobs = [(k, case, args.draws) for k, case in enumerate(cases)]
        scanned = pool.map(scan_one, jobs, chunksize=10)
        clean = sum(pool.map(clean_draws, range(hti.CLEAN_DRAWS // 100), chunksize=1))
        flags = np.array(pool.map(one_trial, range(args.trials), chunksize=2))
    rates = np.array([r for r, _ in scanned])
    switched = np.array([s for _, s in scanned])

    print(f"linear model, p = {P:.0%}, {args.draws} draws per case, seed {args.seed}")
    print(f"a meter removed with no gross error, {hti.CLEAN_DRAWS} draws:")
    for name, k in zip(METHODS, clean):
        print(f"  {name:<7}{format_rate(k, hti.CLEAN_DRAWS)}")
    print("a bad meter left in / a good one removed / exactly the two removed,")
    print("and the cases where exactly the two go in under half the draws")
    shown = list(dict.fromkeys(g for g, _ in groups))
    mean = {}
    for group, size in itertools.product(shown, SIZES):
        here = [k for k, g in enumerate(groups) if g == (group, size)]
        mean[group, size] = rates[here].mean(axis=0)
        print(
            f"{group}, {size} x half-rate error, {len(here)} cases, "
            f"switched in {' / '.join(f'{x:.2f}' for x in switched[here].mean(axis=0))}"
        )
        low = (rates[here, :, 2] < 0.5).sum(axis=0)
        for name, row, k in zip(METHODS, mean[group, size], low):
            print(f"  {name:<7}" + " / ".join(f"{x:.2f}" for x in row) + f"   {k}")

    n = args.trials
    print(f"\nestimator, {n} draws, {CHECKED_SIZE} x half-rate error")
    for (pair, sign), rows in zip(CHECKED, flags.sum(axis=0).astype(int)):
        each = (f"{p} {'up' if s > 0 else 'down'}" for p, s in zip(pair, sign))
        print(", ".join(each) + f", switched in {rows[2, 3]} / {rows[3, 3]}")
        for name, k in zip(METHODS, rows):
            print(f"  {name:<7}" + ", ".join(format_rate(c, n) for c in k[:3]))

    fig, axes = plt.subplots(1, len(shown), figsize=(6, 3), sharey=True)
    for ax, group in zip(axes, shown):
        for m, (name, style) in enumerate(zip(METHODS, ("C1-.", "C0--", "C2:", "k-"))):
            y = [mean[group, size][m, 2] for size in SIZES]
            ax.plot(range(len(SIZES)), y, style, marker="o", ms=3, label=name)
        ax.set_xticks(range(len(SIZES)), SIZES)
        ax.grid(alpha=0.3)
        ax.set_title(group.replace(", ", ",\n"), fontsize=8)
        ax.set_xlabel("error, x half-rate", fontsize=8)
    axes[0].set_ylim(0, 1.03)
    axes[0].set_ylabel("exactly the two removed", fontsize=8)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG.relative_to(FIG.parent.parent)}")


if __name__ == "__main__":
    main()
