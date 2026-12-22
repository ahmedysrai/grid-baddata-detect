"""Does the PMU placement survive losing one current channel?

    python experiments/placement_channel_loss.py

placement_pmu_loss.py drops all the rows of a PMU. Here one PMU loses one
branch current (a CT or its wiring) and keeps its voltage phasor and its
other currents. The script prints:

- for each current channel of {2, 6, 9} with the bus 7 zero injection,
  what is still pinned without it;
- for 4 to 9 PMUs on case14, with and without the zero injection, how many
  placements still pin every state after any one channel is lost, and how
  the seven-PMU ones compare with those that cover every branch outage;
- on the IEEE 14 to 300 bus cases, the fewest PMUs that survive a lost
  channel, from the integer program, next to the base case, a branch
  outage and a lost PMU, with a rank test on the first placement. The
  outage program is also solved with the branches that split the network
  put back in, which should give the channel count.

Writes figures/placement_channel_loss.png. About 1.5 minutes.
"""

import copy
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.placement import (
    channel_loss_placements,
    ilp_placements,
    outage_cases,
    pinned_states,
    pmu_jacobian,
    robust_placements,
    survives_channel_loss,
    zero_injection_buses,
    zero_injection_jacobian,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent
    / "figures"
    / "placement_channel_loss.png"
)
CASES = {
    "IEEE 14": "case14",
    "IEEE 30": "case_ieee30",
    "IEEE 57": "case57",
    "IEEE 118": "case118",
    "IEEE 300": "case300",
}
BEST3 = (1, 5, 8)  # IEEE buses 2, 6, 9
SIZES = range(4, 10)


def ieee(buses):
    return "{" + ", ".join(str(int(b) + 1) for b in buses) + "}"


def every_outage(net):
    """Copies of `net` with each branch out in turn, the ones that split the
    network included. Topology only, no power flow."""
    nets = []
    for kind in ("line", "trafo"):
        for idx in getattr(net, kind).index:
            out = copy.deepcopy(net)
            getattr(out, kind).loc[idx, "in_service"] = False
            nets.append(out)
    return nets


def case14_part(net):
    n_states = 2 * len(net.bus) - 1
    H_zi = zero_injection_jacobian(net, zero_injection_buses(net))
    print("{2, 6, 9} + ZI, states pinned without each current channel")
    for k in BEST3:
        rest = [b for b in BEST3 if b != k]
        own = pmu_jacobian(net, [k])
        counts = []
        for row in range(2, len(own), 2):
            left = np.delete(own, [row, row + 1], axis=0)
            H = np.vstack([pmu_jacobian(net, rest), left, H_zi])
            counts.append(int(pinned_states(H, n_states).sum()))
        print(f"  PMU on bus {k + 1}: {counts} of {n_states}")

    print("\nplacements that pin every state after any one channel is lost")
    solved = [net] + [n for _, _, n in outage_cases(net)]
    for use_zi in (False, True):
        found = {n: channel_loss_placements(net, n, use_zi) for n in SIZES}
        tag = "with ZI   " if use_zi else "without ZI"
        print(f"  {tag}: " + "  ".join(f"{n}:{len(f)}" for n, f in found.items()))
        outage = set(robust_placements(solved, 7, zero_injection=use_zi))
        both = outage & set(found[7])
        print(
            f"    seven PMUs: {len(outage)} sets cover every branch outage, "
            f"{len(both)} of them also a lost channel"
        )
        if not use_zi:
            print("    those are " + ", ".join(ieee(f) for f in found[7]))


def main():
    net = pn.case14()
    pp.runpp(net, numba=False)
    case14_part(net)

    print("\nfewest current PMUs, no zero injections")
    rows = []
    for name, fn in CASES.items():
        net = getattr(pn, fn)()
        pp.runpp(net, numba=False)
        kept = [n for _, _, n in outage_cases(net, solve=False)]
        every = every_outage(net)
        base, _ = ilp_placements(net)
        channel, (buses,) = ilp_placements(net, channel_loss=True)
        outage, _ = ilp_placements(net, outages=kept)
        all_out, _ = ilp_placements(net, outages=every)
        pmu, _ = ilp_placements(net, redundancy=2)
        ok = survives_channel_loss(net, buses)
        print(
            f"  {name}: base {base}, lost channel {channel}, branch outage "
            f"{outage} ({all_out} counting those that split the network, "
            f"{len(every) - len(kept)} here), lost PMU {pmu}; rank test {ok}"
        )
        rows.append((name, len(net.bus), base, outage, channel, pmu))

    cols = ["case", "buses", "base", "branch outage", "lost channel", "lost PMU"]
    df = pd.DataFrame(rows, columns=cols)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(df))
    for i, label in enumerate(cols[2:]):
        ax.bar(x + 0.2 * (i - 1.5), df[label] / df.buses, 0.2, label=label)
        for xi, count, buses in zip(x, df[label], df.buses):
            ax.text(
                xi + 0.2 * (i - 1.5),
                count / buses + 0.01,
                str(count),
                ha="center",
                fontsize=7,
            )
    ax.set_xticks(x, df.case)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("fewest PMUs / buses")
    ax.set_title("Current PMUs needed to survive one loss")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
