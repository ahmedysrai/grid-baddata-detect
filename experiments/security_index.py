"""Security index of every meter on case14, DC model.

    python experiments/security_index.py

alpha_k (gridbad.security) is the fewest meters a stealthy a = H c has to
write when it changes meter k. Three measurement sets:

- "DC 54": Sandberg et al.'s case14 setup, P flow at both ends of every
  branch and P injection at every bus, DC H.
- "DC 34": the P meters of this repo's SCADA set, P injection at every
  bus and P flow at the from end of every branch.
- "DC 34 + ZI": the same with the bus 7 injection protected (it is a zero
  injection, so the operator knows it and the attacker cannot write it).

The AC Jacobian at the estimate does not work here: some MILPs take 10 to
95 s each, and on meters 14 and 18 the MILP settled on a direction that is
only nearly in the null space (smallest singular value 6e-5), which
security_index rejects. See NOTES.md 2026-12-05.

Each is solved with big-M 1e3 and 1e4 and the two must agree (see
security_index's docstring). Agreement cannot rule out an attack that
needs a larger ratio, so each is also checked against brute_force_indices
up to BRUTE meters, which has no big-M: where the brute force finds an
index the MILP must match it, and elsewhere the MILP must be above BRUTE.
Prints the count of meters at each index, the meters with the lowest
index, how many indices the brute force confirms, and writes
figures/security_index.png. About a minute.
"""

import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandas as pd

from gridbad.security import brute_force_indices, dc_jacobian, security_indices

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

ZI_BUS = 6  # bus 7
BRUTE = 4  # C(54, 4) null spaces, about 30 s
FIG = pathlib.Path(__file__).resolve().parent.parent / "figures" / "security_index.png"


def dc_labels(net):
    br = net._ppc["branch"][:, :2].real.astype(int) + 1
    n = len(net.bus)
    return (
        [f"P {f}-{t}" for f, t in br]
        + [f"P {t}-{f}" for f, t in br]
        + [f"P inj {b + 1}" for b in range(n)]
    )


def solve(name, H, labels, protected=()):
    a3 = security_indices(H, protected, big_m=1e3)
    a4 = security_indices(H, protected, big_m=1e4)
    if not np.array_equal(a3, a4):
        raise RuntimeError(f"{name}: big-M 1e3 and 1e4 disagree")
    brute = brute_force_indices(H, BRUTE, protected)
    found = brute <= BRUTE
    if not (np.array_equal(a3[found], brute[found]) and np.all(a3[~found] > BRUTE)):
        raise RuntimeError(f"{name}: MILP and brute force disagree")
    finite = a3[np.isfinite(a3)].astype(int)
    counts = np.bincount(finite)
    print(f"\n{name}: m = {len(H)}, n = {H.shape[1]}, protected {len(protected)}")
    print(
        "  index: meters  " + ", ".join(f"{k}: {c}" for k, c in enumerate(counts) if c)
    )
    low = np.flatnonzero(a3 == finite.min())
    print(f"  lowest ({finite.min()}): " + ", ".join(labels[k] for k in low))
    print(f"  median {np.median(finite):.0f}")
    exact = found | (np.isfinite(a3) & (a3 == BRUTE + 1))
    n = np.isfinite(a3).sum()
    print(
        f"  brute force to {BRUTE} meters confirms {exact.sum()} of {n}; "
        f"the other {n - exact.sum()} are MILP values, at least {BRUTE + 1}"
    )
    return finite


def main():
    net = pn.case14()
    pp.runpp(net, numba=False)
    results = {}

    H = dc_jacobian(net)
    results["DC 54"] = solve("DC 54", H, dc_labels(net))

    labels = dc_labels(net)
    n_br = len(net._ppc["branch"])
    ours = list(range(n_br)) + list(range(2 * n_br, len(H)))
    H34, lab34 = H[ours], [labels[i] for i in ours]
    results["DC 34"] = solve("DC 34", H34, lab34)
    zi = lab34.index(f"P inj {ZI_BUS + 1}")
    results["DC 34 + ZI"] = solve("DC 34 + ZI", H34, lab34, [zi])

    fig, ax = plt.subplots(figsize=(6, 4))
    top = max(r.max() for r in results.values())
    bins = np.arange(0.5, top + 1.5)
    width = 0.27
    for j, (name, alphas) in enumerate(results.items()):
        counts, _ = np.histogram(alphas, bins)
        ax.bar(bins[:-1] + 0.5 + (j - 1) * width, counts, width, label=name)
    ax.set_xlabel("security index (meters the stealthy attack must write)")
    ax.set_ylabel("meters")
    ax.set_xticks(range(1, int(top) + 1))
    ax.legend()
    ax.set_title("case14 security index per meter")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    print(f"\nwrote {FIG}")


if __name__ == "__main__":
    main()
