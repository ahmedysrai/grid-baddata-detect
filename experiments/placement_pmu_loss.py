"""Does the PMU placement survive losing one of its PMUs?

    python experiments/placement_pmu_loss.py

placement_n1.py took branches out. Here the branches stay and a PMU goes:
out of service, or taken over so its rows are no longer protected. The
script prints:

- what {2, 6, 9} with the bus 7 zero injection still pins after each of
  its three PMUs is lost;
- for 3 to 9 PMUs, with and without the zero injection, how many
  placements still pin every state after any one PMU is lost;
- which of those placements also cover every single branch outage, the
  20 seven-PMU sets from placement_n1.py;
- the fewest PMUs that cover one branch outage and one lost PMU at the
  same time.

Writes figures/placement_pmu_loss.png. About 45 seconds.
"""

import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.placement import (
    outage_cases,
    pinned_states,
    pmu_jacobian,
    pmu_loss_placements,
    robust_placements,
    zero_injection_buses,
    zero_injection_jacobian,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "placement_pmu_loss.png"
)
BEST3 = (1, 5, 8)  # IEEE buses 2, 6, 9
N_BUSES = 14
N_STATES = 2 * N_BUSES - 1
SIZES = range(3, 10)


def ieee(buses):
    return "{" + ", ".join(str(int(b) + 1) for b in buses) + "}"


def open_buses(mask):
    # angle states are buses 1..13 (0-based), magnitudes 0..13
    buses = {j + 1 for j in np.flatnonzero(~mask[: N_BUSES - 1])}
    buses |= {j for j in np.flatnonzero(~mask[N_BUSES - 1 :])}
    return sorted(buses)


def main():
    base = pn.case14()
    pp.runpp(base, numba=False)
    H_zi = zero_injection_jacobian(base, zero_injection_buses(base))

    print("{2, 6, 9} + ZI with one PMU lost")
    lost_labels, lost_pinned = [], []
    for lost in BEST3:
        rest = [b for b in BEST3 if b != lost]
        H = np.vstack([pmu_jacobian(base, rest, "currents"), H_zi])
        mask = pinned_states(H, N_STATES)
        lost_labels.append(f"bus {lost + 1} lost")
        lost_pinned.append(int(mask.sum()))
        print(
            f"  bus {lost + 1:>2} lost: {mask.sum():>2} of {N_STATES} pinned, "
            f"open buses {ieee(open_buses(mask))}"
        )

    print("\nplacements that pin every state after any one PMU is lost")
    counts = {True: [], False: []}
    for use_zi in (True, False):
        for n in SIZES:
            found = pmu_loss_placements([base], n, zero_injection=use_zi)
            counts[use_zi].append(len(found))
        tag = "with ZI   " if use_zi else "without ZI"
        print(
            f"  {tag}: " + "  ".join(f"{n}:{c}" for n, c in zip(SIZES, counts[use_zi]))
        )
    fewest = pmu_loss_placements([base], 7, zero_injection=True)
    print("  the seven-PMU sets with ZI:", ", ".join(ieee(f) for f in fewest))
    nine = pmu_loss_placements([base], 9, zero_injection=False)
    print("  the nine-PMU sets without ZI:", ", ".join(ieee(f) for f in nine))

    cases = outage_cases(base)
    nets = [base] + [n for _, _, n in cases]
    branch7 = set(robust_placements(nets, 7, zero_injection=True))
    both = [f for f in fewest if f in branch7]
    print(
        f"\n{len(branch7)} seven-PMU sets cover every branch outage with ZI; "
        f"{len(both)} of them also survive a lost PMU"
        + (": " + ", ".join(ieee(f) for f in both) if both else "")
    )

    print("\none branch outage and one lost PMU together")
    for use_zi in (True, False):
        for n in range(7, N_BUSES + 1):
            found = pmu_loss_placements(nets, n, zero_injection=use_zi)
            if found:
                break
        tag = "with ZI   " if use_zi else "without ZI"
        print(f"  {tag}: {n} PMUs, e.g. {ieee(found[0])}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6, 3), gridspec_kw={"width_ratios": [2, 3]}
    )
    ax1.bar(range(3), lost_pinned, color="C1")
    ax1.axhline(N_STATES, color="0.6", lw=0.8)
    ax1.set_xticks(range(3), lost_labels, fontsize=7)
    ax1.set_ylim(0, N_STATES + 1)
    ax1.set_ylabel("states pinned (of 27)")
    ax1.set_title("{2, 6, 9} + ZI", fontsize=8)
    ax2.plot(list(SIZES), counts[True], marker="o", label="with bus 7 ZI")
    ax2.plot(list(SIZES), counts[False], marker="s", label="without")
    ax2.set_yscale("symlog", linthresh=1)
    ax2.set_xticks(list(SIZES))
    ax2.set_xlabel("current PMUs")
    ax2.set_ylabel("placements that survive one loss")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
