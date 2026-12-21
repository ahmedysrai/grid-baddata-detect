"""Current PMU placement that survives a branch outage or a lost PMU, on
the IEEE 14 to 300 bus cases, as an integer program.

    python experiments/placement_ilp_n1.py

placement_n1.py and placement_pmu_loss.py answer this by brute force on
case14 only. ilp_placements takes the outage topologies and a redundancy
instead. For each case the script prints the fewest PMUs:

- in the base case (as in placement_ilp.py);
- that survive the loss of any one PMU (every bus seen twice, A x >= 2),
  and the same with the zero injection buses (a block per lost PMU);
- that see every bus after any single branch outage that keeps the
  network connected, with and without the zero injection buses;
- that survive a branch outage and a lost PMU together.

Each first placement is then checked in the rank test on the AC Jacobian:
for PMU loss, with each PMU dropped in turn at the base power flow, with
and without the zero injection rows; for branch outages, in every outage
whose power flow converges, with the count of those that don't
(pandapower's default Newton-Raphson, 10 iterations). Without zero
injections there, since the rank test for those needs the power flow of
the outage too.

Writes figures/placement_ilp_n1.png. About 5 minutes, most of it the
rank checks on case300.
"""

import pathlib
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.placement import (
    ilp_placements,
    outage_cases,
    pinned_states,
    pmu_jacobian,
    zero_injection_buses,
    zero_injection_jacobian,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = (
    pathlib.Path(__file__).resolve().parent.parent / "figures" / "placement_ilp_n1.png"
)

CASES = {
    "IEEE 14": "case14",
    "IEEE 30": "case_ieee30",
    "IEEE 57": "case57",
    "IEEE 118": "case118",
    "IEEE 300": "case300",
}

SETUPS = {
    "base": {},
    "PMU loss": {"redundancy": 2},
    "PMU loss, ZI": {"redundancy": 2, "zero_injection": True},
    "branch outage": {"outages": True},
    "branch outage, ZI": {"outages": True, "zero_injection": True},
    "both": {"outages": True, "redundancy": 2},
}


def pins_all(net, buses, zero_injection=False):
    n_states = 2 * len(net.bus) - 1
    H = pmu_jacobian(net, buses)
    if zero_injection:
        H = np.vstack([H, zero_injection_jacobian(net, zero_injection_buses(net))])
    return bool(pinned_states(H, n_states).all())


def survives_pmu_loss(net, buses, zero_injection=False):
    return all(
        pins_all(net, [b for b in buses if b != d], zero_injection) for d in buses
    )


def outage_rank_check(net, buses):
    """(outages where the placement pins every state, outages checked,
    outages with no power flow solution)."""
    ok = checked = failed = 0
    for _, _, out in outage_cases(net, solve=False):
        try:
            pp.runpp(out, numba=False)
        except pp.LoadflowNotConverged:
            failed += 1
            continue
        checked += 1
        ok += pins_all(out, buses)
    return ok, checked, failed


def main():
    rows = []
    for name, fn in CASES.items():
        net = getattr(pn, fn)()
        pp.runpp(net, numba=False)
        outages = [n for _, _, n in outage_cases(net, solve=False)]
        row = {"case": name, "buses": len(net.bus), "outages": len(outages)}
        first = {}
        for label, kw in SETUPS.items():
            kw = dict(kw)
            if kw.get("outages"):
                kw["outages"] = outages
            t0 = time.perf_counter()
            size, (buses,) = ilp_placements(net, **kw)
            row[label] = size
            row[f"{label} s"] = time.perf_counter() - t0
            first[label] = buses
        loss_ok = survives_pmu_loss(net, first["PMU loss"])
        loss_zi_ok = survives_pmu_loss(net, first["PMU loss, ZI"], True)
        ok, checked, failed = outage_rank_check(net, first["branch outage"])
        rows.append(row)
        times = ", ".join(f"{row[f'{k} s']:.2f}" for k in SETUPS)
        print(
            f"{name}: {row['buses']} buses, {len(outages)} outages keep it "
            f"connected; PMUs: base {row['base']}, PMU loss {row['PMU loss']} "
            f"({row['PMU loss, ZI']} with ZI), "
            f"branch outage {row['branch outage']} "
            f"({row['branch outage, ZI']} with ZI), both {row['both']}; "
            f"solve s {times}"
        )
        print(
            f"  rank test: PMU loss placement survives every drop: {loss_ok} "
            f"({loss_zi_ok} with ZI); "
            f"outage placement pins all in {ok} of {checked} outages "
            f"({failed} with no power flow)"
        )

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, marker in zip(SETUPS, "osPd^v"):
        ax.plot(df.buses, df[label], marker + "-", label=label)
    ax.plot(df.buses, df.buses, ":", color="grey", label="every bus")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(df.buses, [str(b) for b in df.buses], minor=False)
    ax.set_xticks([], minor=True)
    ax.set_yticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    ax.set_yticks([], minor=True)
    ax.set_xlabel("buses")
    ax.set_ylabel("PMUs")
    ax.set_title("Current PMUs that see every bus, by contingency")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG}")
    return df


if __name__ == "__main__":
    main()
