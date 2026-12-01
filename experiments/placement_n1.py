"""Does the PMU placement survive the loss of one line or transformer?

    python experiments/placement_n1.py

placement_load.py moved the operating point but kept the topology, and the
rank of H_pmu mostly follows the topology. Here each branch of case14 is
taken out in turn (19 cases; the bus 7-8 transformer is skipped because
bus 8 hangs on it alone) and for each the script prints:

- how many of the 27 states the three current PMUs on buses 2, 6 and 9
  with the bus 7 zero injection still pin, and which buses they lose;
- the most any three PMUs with the zero injection pin in that case;
- for each bus added to {2, 6, 9}, in how many outage cases the four
  then pin every state;
- the fewest PMUs that pin every state in the base case and all 19
  outages, with and without the zero injection, and how many placements
  do it;
- for 3 to 7 PMUs with the zero injection, the most outage cases one
  placement covers in full.

Writes figures/placement_n1.png. About 1 minute.
"""

import pathlib
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.placement import (
    best_placements,
    outage_cases,
    pinned_states,
    pmu_jacobian,
    robust_placements,
    zero_injection_buses,
    zero_injection_jacobian,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = pathlib.Path(__file__).resolve().parent.parent / "figures" / "placement_n1.png"
BEST3 = (1, 5, 8)  # IEEE buses 2, 6, 9
N_BUSES = 14
N_STATES = 2 * N_BUSES - 1


def ieee(buses):
    return "{" + ", ".join(str(b + 1) for b in buses) + "}"


def branch_label(net, kind, idx):
    if kind == "line":
        a, b = net.line.from_bus[idx], net.line.to_bus[idx]
    else:
        a, b = net.trafo.hv_bus[idx], net.trafo.lv_bus[idx]
    return f"{kind} {a + 1}-{b + 1}"


def open_buses(mask):
    # angle states are buses 1..13 (0-based), magnitudes 0..13
    buses = {j + 1 for j in np.flatnonzero(~mask[: N_BUSES - 1])}
    buses |= {j for j in np.flatnonzero(~mask[N_BUSES - 1 :])}
    return sorted(buses)


def single_rows(net):
    return {b: pmu_jacobian(net, [b], "currents") for b in net.bus.index}


def main():
    base = pn.case14()
    pp.runpp(base, numba=False)
    cases = outage_cases(base)
    nets = [base] + [n for _, _, n in cases]
    rows = [single_rows(n) for n in nets]
    zi = [zero_injection_jacobian(n, zero_injection_buses(n)) for n in nets]

    def pins_all(buses, k):
        H = np.vstack([*(rows[k][b] for b in buses), zi[k]])
        return pinned_states(H, N_STATES)

    print(f"{len(cases)} single branch outages keep case14 connected")
    print("outage         {2,6,9}+ZI  open buses   best 3 +ZI")
    labels, kept, best = [], [], []
    for k, (kind, idx, net) in enumerate(cases, start=1):
        mask = pins_all(BEST3, k)
        b3, _ = best_placements(net, 3, "currents", zero_injection=True)
        labels.append(branch_label(base, kind, idx))
        kept.append(int(mask.sum()))
        best.append(b3)
        print(f"{labels[-1]:<14} {kept[-1]:>10}  {ieee(open_buses(mask)):<12} {b3:>10}")
    n_ok = sum(c == N_STATES for c in kept)
    print(f"{{2,6,9}}+ZI pins every state in {n_ok} of {len(cases)}")

    print("\nfourth PMU added to {2, 6, 9}, with ZI: outage cases fully pinned")
    for b in sorted(set(base.bus.index) - set(BEST3)):
        buses = (*BEST3, b)
        n_ok = sum(pins_all(buses, k).all() for k in range(1, len(nets)))
        print(f"  bus {b + 1:>2}: {n_ok}")

    print("\nfewest PMUs that pin every state in the base case and all outages")
    for use_zi in (True, False):
        for n in range(3, N_BUSES):
            found = robust_placements(nets, n, zero_injection=use_zi)
            if found:
                break
        tag = "with ZI   " if use_zi else "without ZI"
        print(f"  {tag}: {n} PMUs, {len(found)} placements, e.g. {ieee(found[0])}")

    print("\nmost outage cases one placement covers in full, with ZI")
    sizes, covered = list(range(3, 8)), []
    for n in sizes:
        top = 0
        for buses in combinations(base.bus.index, n):
            ok = sum(pins_all(buses, k).all() for k in range(1, len(nets)))
            top = max(top, ok)
        covered.append(top)
        print(f"  {n} PMUs: {top} of {len(cases)}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6, 4), gridspec_kw={"width_ratios": [3, 2]}
    )
    y = np.arange(len(labels))
    ax1.barh(y + 0.2, best, height=0.4, label="best 3 + ZI", color="C0")
    ax1.barh(y - 0.2, kept, height=0.4, label="{2, 6, 9} + ZI", color="C1")
    ax1.set_yticks(y, labels, fontsize=6)
    ax1.invert_yaxis()
    ax1.set_xlim(20, N_STATES)
    ax1.set_xlabel("states pinned (of 27)")
    ax1.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax2.plot(sizes, covered, marker="o")
    ax2.axhline(len(cases), color="0.6", lw=0.8)
    ax2.set_ylim(0, len(cases) + 1)
    ax2.set_xticks(sizes)
    ax2.set_xlabel("current PMUs, with bus 7 ZI")
    ax2.set_ylabel(f"outages fully pinned (of {len(cases)})")
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
