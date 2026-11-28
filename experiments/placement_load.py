"""Does the PMU placement from pmu_placement.py hold away from the base load?

    python experiments/placement_load.py [--scales 0.5 0.75 1 1.25 1.5 2]

H_pmu is evaluated at one power flow state, so the 11-24 and 11-25 counts
are for the base case only. Here every load (P and Q) and every generator
set point is scaled by the same factor, the power flow is solved again,
and for each scale the script prints:

- the most states three current PMUs (with the bus 7 zero injection) and
  four (without) pin, how many placements reach it, and whether {2, 6, 9}
  is still among the best three;
- the smallest singular value of the {2, 6, 9} rows with and without the
  bus 7 zero injection rows (how far each is from losing a direction);
- the bus 7 injection change, in MW per degree, of the one direction
  {2, 6, 9} leaves open (the 11-25 number was 11.46 at scale 1).

Writes figures/placement_load.png. About 15 seconds with the defaults.
"""

import argparse
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd
from scipy.linalg import null_space, svdvals

from gridbad.placement import (
    best_placements,
    pmu_jacobian,
    zero_injection_buses,
    zero_injection_jacobian,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = pathlib.Path(__file__).resolve().parent.parent / "figures" / "placement_load.png"
BEST3 = (1, 5, 8)  # IEEE buses 2, 6, 9


def scaled_case14(factor):
    net = pn.case14()
    net.load.p_mw *= factor
    net.load.q_mvar *= factor
    net.gen.p_mw *= factor
    pp.runpp(net, numba=False)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scales", type=float, nargs="+", default=[0.5, 0.75, 1, 1.25, 1.5, 2]
    )
    args = ap.parse_args()

    base = pn.case14()
    n_buses = len(base.bus)
    print(f"base load {base.load.p_mw.sum():.0f} MW, {base.load.q_mvar.sum():.1f} Mvar")
    print(
        "scale  load MW  best3  n   {2,6,9}  best4  n   "
        "smin plain  smin +ZI  bus 7 MW/deg"
    )
    rows = []
    for s in args.scales:
        net = scaled_case14(s)
        c3, p3 = best_placements(net, 3, "currents", zero_injection=True)
        c4, p4 = best_placements(net, 4, "currents")
        H = pmu_jacobian(net, BEST3, "currents")
        H_zi = zero_injection_jacobian(net, zero_injection_buses(net))
        s_plain = svdvals(H)[-1] if H.shape[0] >= H.shape[1] else 0.0
        s_zi = svdvals(np.vstack([H, H_zi]))[-1]
        c = null_space(H)[:, 0]
        c *= np.radians(1.0) / np.abs(c[: n_buses - 1]).max()
        dP = (H_zi @ c)[0] * net.sn_mva
        # sign of a null vector is arbitrary; report the size
        rows.append((s, s_plain, s_zi, abs(dP)))
        print(
            f"{s:>5.2f}  {net.load.p_mw.sum():>7.1f}  {c3:>5}  {len(p3):<3} "
            f"{'yes' if BEST3 in p3 else 'no':<8} {c4:>5}  {len(p4):<3} "
            f"{s_plain:>10.2e}  {s_zi:>8.3f}  {abs(dP):>12.2f}"
        )

    s, _, s_zi, dP = map(np.array, zip(*rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 4))
    ax1.plot(s, dP, marker="o")
    ax1.set_ylim(0, 1.1 * dP.max())
    ax1.set_xlabel("load and generation scale")
    ax1.set_title("bus 7 P per deg, open direction", fontsize=9)
    ax1.set_ylabel("MW")
    # zero would mean the zero injection rows had lost the bus 8 direction
    ax2.plot(s, s_zi, marker="s", color="C1")
    ax2.set_ylim(0, 1.1 * s_zi.max())
    ax2.set_xlabel("load and generation scale")
    ax2.set_title("smallest sv, {2, 6, 9} + ZI", fontsize=9)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
