"""Current PMU placement on the larger IEEE cases, as an integer program.

    python experiments/placement_ilp.py [--max-solutions 500]

The brute force rank search in placement.py stops being practical past
case14 (C(57, 17) subsets on case57). ilp_placements solves the
topological version instead: a bus is seen when it or a neighbour has a
current PMU, which is the rule the rank test reduces to on case14. For
case14, IEEE 30, 57, 118 and 300 the script prints:

- buses, branches, the fewest PMUs and the solve time;
- how many placements of that size the solution cuts find, up to
  --max-solutions;
- whether the first placement pins every state in the rank test
  (pinned_states on the AC Jacobian at the power flow point), and whether
  every PMU is needed in that test as well;
- the same rank check for the placement Theodorakatos, Manousakis and
  Korres report from MATLAB's bintprog (arXiv:1507.05258, Table 4), with
  buses numbered 1..N in ppc order as in their paper.

Writes figures/placement_ilp.png. About 2 minutes, most of it the
enumeration on the 118 and 300 bus cases.
"""

import argparse
import pathlib
import time
import warnings

import matplotlib.pyplot as plt
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.placement import ilp_placements, pinned_states, pmu_jacobian

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

FIG = pathlib.Path(__file__).resolve().parent.parent / "figures" / "placement_ilp.png"

CASES = {
    "IEEE 14": "case14",
    "IEEE 30": "case_ieee30",
    "IEEE 57": "case57",
    "IEEE 118": "case118",
    "IEEE 300": "case300",
}

# arXiv:1507.05258 Table 4 (bintprog), 1-based bus numbers
PAPER = {
    "IEEE 14": "2 6 7 9",
    "IEEE 30": "1 7 9 10 12 18 24 25 27 28",
    "IEEE 57": "1 4 6 13 19 22 25 27 29 32 36 39 41 45 47 51 54",
    "IEEE 118": """3 7 9 11 12 17 21 25 28 34 37 41 45 49 53 56 62 63 68 70 71
        76 79 85 86 89 92 96 100 105 110 114""",
    "IEEE 300": """1 2 3 11 12 15 17 22 23 25 26 27 33 37 38 43 48 49 53 54 55
        58 59 60 62 64 65 68 71 73 79 83 85 86 88 92 93 98 99 101 109 111 112
        113 116 118 119 128 132 135 138 139 143 145 152 157 163 167 173 183 187
        188 189 190 193 196 202 204 208 210 211 213 216 217 219 222 226 228
        267 268 269 270 272 273 274 276 294""",
}


def pins_all(net, buses):
    n_states = 2 * len(net.bus) - 1
    return bool(pinned_states(pmu_jacobian(net, buses), n_states).all())


def every_pmu_needed(net, buses):
    return not any(pins_all(net, [b for b in buses if b != d]) for d in buses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-solutions", type=int, default=500)
    args = ap.parse_args()

    rows = []
    for name, fn in CASES.items():
        net = getattr(pn, fn)()
        pp.runpp(net, numba=False)
        n_branches = len(net.line) + len(net.trafo)
        t0 = time.perf_counter()
        size, _ = ilp_placements(net)
        t_one = time.perf_counter() - t0
        _, found = ilp_placements(net, max_solutions=args.max_solutions)
        first = found[0]
        paper = [int(b) - 1 for b in PAPER[name].split()]
        rows.append(
            {
                "case": name,
                "buses": len(net.bus),
                "branches": n_branches,
                "pmus": size,
                "solve_s": t_one,
                "optima": len(found),
                "rank_ok": pins_all(net, first),
                "all_needed": every_pmu_needed(net, first),
                "paper_pmus": len(paper),
                "paper_rank_ok": pins_all(net, paper),
            }
        )
        r = rows[-1]
        more = "+" if len(found) == args.max_solutions else ""
        print(
            f"{name}: {r['buses']} buses, {n_branches} branches, "
            f"{size} PMUs in {t_one:.2f} s, {len(found)}{more} placements of "
            f"that size; rank test pins all: {r['rank_ok']}, every PMU "
            f"needed: {r['all_needed']}; paper's {len(paper)}: "
            f"{r['paper_rank_ok']}"
        )
        print("  first placement (1-based):", [b + 1 for b in first])

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df.buses, df.pmus, "o-", label="fewest current PMUs (ILP)")
    for _, r in df.iterrows():
        ax.annotate(
            f"{r.case}: {r.pmus}",
            (r.buses, r.pmus),
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=8,
        )
    ax.plot(df.buses, df.buses / 3, ":", color="grey", label="buses / 3")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(df.buses, [str(b) for b in df.buses], minor=False)
    ax.set_xticks([], minor=True)
    ax.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"])
    ax.set_yticks([], minor=True)
    ax.set_ylim(3, 130)
    ax.set_xlabel("buses")
    ax.set_ylabel("PMUs")
    ax.set_title("Current PMUs that see every bus")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"wrote {FIG}")
    return df


if __name__ == "__main__":
    main()
