"""Which case14 meters to protect, and how fast the lowest index rises.

    python experiments/protection.py [--picks 8] [--side dc|qv|both] [--check]

Greedy protection (gridbad.security.greedy_protection) on the meter sets
of security_index.py. DC: Sandberg et al.'s 54 meters, and this repo's
34 P meters with the bus 7 zero injection already protected. QV: the 48
reactive meters (Q injection, Q from-end flow, |V| at every bus), with
nothing and with the bus 7 Q injection protected at the start. Each step
protects one meter, up to --picks. Protecting n rows of full rank
(13 angles on the DC side, 14 voltages on the QV side) leaves no attack
at all (H_p c = 0 forces c = 0), so the question is how far fewer picks
get. Steps past about eight are slow (ten minutes each on
the 54 set) because the remaining attacks touch 25 or more meters and the
MILPs get harder.

Prints the meter picked at each step with the lowest index, how many
meters sit at it and how many distinct attacks reach them
(gridbad.security.weakest_attacks), and writes figures/protection.png.
The lowest index only rises once every one of those attacks is broken.
--check also tries every meter at the first two steps on the 54 set and
prints the best score found that way next to the greedy one (a few
minutes). --side qv runs the QV sets instead and writes
figures/protection_qv.png; --picks 6 there takes about 50 min.
"""

import argparse
import pathlib
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.security import (
    dc_jacobian,
    greedy_protection,
    qv_jacobian,
    security_indices,
    weakest,
    weakest_attacks,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

ZI_BUS = 6  # bus 7
FIGURES = pathlib.Path(__file__).resolve().parent.parent / "figures"


def dc_labels(net):
    br = net._ppc["branch"][:, :2].real.astype(int) + 1
    return (
        [f"P {f}-{t}" for f, t in br]
        + [f"P {t}-{f}" for f, t in br]
        + [f"P inj {b + 1}" for b in range(len(net.bus))]
    )


def qv_labels(net):
    br = net._ppc["branch"][:, :2].real.astype(int) + 1
    n = len(net.bus)
    return (
        [f"Q inj {b + 1}" for b in range(n)]
        + [f"Q {f}-{t}" for f, t in br]
        + [f"|V| {b + 1}" for b in range(n)]
    )


def at_lowest(H, protected):
    """Lowest index, meters at it, and distinct attacks those meters share."""
    low, attacks = weakest_attacks(H, protected)
    meters = set().union(*attacks) if attacks else set()
    return low, len(meters), len(attacks)


def run(name, H, labels, picks_max, start=()):
    t0 = time.time()
    low, count, n_att = at_lowest(H, list(start))
    print(f"\n{name}: m = {len(H)}, protected at start {len(start)}")
    print(f"  0 picks: lowest {low:.0f} ({count} meters, {n_att} attacks)")
    lows, picks = [low], []
    for i in range(1, picks_max + 1):
        steps = greedy_protection(H, 1, protected=list(start) + picks)
        if not steps:
            break
        j, low, count = steps[0]
        picks.append(j)
        if np.isfinite(low):
            again = at_lowest(H, list(start) + picks)
            assert again[:2] == (low, count), (again, low, count)
            shown = f"lowest {low:.0f} ({count} meters, {again[2]} attacks)"
        else:
            shown = "none attackable"
        print(f"  {i:2d} picks: + {labels[j]:<10} {shown}")
        lows.append(low)
    print(f"  {time.time() - t0:.0f} s")
    return lows, picks


def check(H, picks):
    chosen = []
    for step in range(2):
        scores = []
        for j in range(len(H)):
            if j not in chosen:
                low, count = weakest(security_indices(H, sorted(chosen + [j])))
                scores.append((low, -count))
        best = max(scores)
        greedy = weakest(security_indices(H, sorted(chosen + [picks[step]])))
        print(
            f"  step {step + 1}: every meter {best[0]:.0f}/{-best[1]}, "
            f"greedy {greedy[0]:.0f}/{greedy[1]}"
        )
        chosen.append(picks[step])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", type=int, default=8)
    ap.add_argument("--side", choices=["dc", "qv", "both"], default="dc")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    net = pn.case14()
    pp.runpp(net, numba=False)

    if args.side in ("dc", "both"):
        H = dc_jacobian(net)
        labels = dc_labels(net)
        n_br = len(net._ppc["branch"])
        ours = list(range(n_br)) + list(range(2 * n_br, len(H)))
        H34, lab34 = H[ours], [labels[i] for i in ours]
        zi = lab34.index(f"P inj {ZI_BUS + 1}")

        curves = {}
        curves["DC 54"], picks54 = run("DC 54", H, labels, args.picks)
        curves["DC 34 + ZI"], _ = run("DC 34 + ZI", H34, lab34, args.picks, [zi])
        if args.check:
            print("\nDC 54, best lowest/count over every meter vs greedy:")
            check(H, picks54)
        plot(
            curves, "case14 DC: lowest index as meters are protected", "protection.png"
        )

    if args.side in ("qv", "both"):
        H = qv_jacobian(net)
        labels = qv_labels(net)
        zi = labels.index(f"Q inj {ZI_BUS + 1}")
        curves = {}
        curves["QV 48"], _ = run("QV 48", H, labels, args.picks)
        curves["QV 48 + ZI"], _ = run("QV 48 + ZI", H, labels, args.picks, [zi])
        plot(
            curves,
            "case14 Q-V: lowest index as meters are protected",
            "protection_qv.png",
        )


def plot(curves, title, name):
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, lows in curves.items():
        lows = np.array(lows, dtype=float)
        k = np.flatnonzero(np.isfinite(lows))
        ax.step(k, lows[k], where="post", marker="o", label=label)
    ax.set_xlabel("meters protected by greedy pick (bus 7 ZI not counted)")
    ax.set_ylabel("lowest security index")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)
    print(f"\nwrote {FIGURES / name}")


if __name__ == "__main__":
    main()
