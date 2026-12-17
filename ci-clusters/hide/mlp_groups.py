"""Histograms of sample mean CI for the alive MLP components of F, split by
their co-CI cluster status (clusters from report.py, r > 0.9), one panel per
layer.  Groups (mutually exclusive, in this priority order):

  neuron-aligned pair : in a cluster together with the SAME-INDEX component of
                        the partner MLP matrix (c_fc:i with down_proj:i, same
                        layer) -- the two halves of one neuron
  other pair          : in a size-2 cluster that is not such a neuron pair
  larger cluster      : in a cluster with >= 3 members, not in a neuron pair
  no cluster          : in no cluster (no partner anywhere with r > 0.9)

Writes ci-clusters/mlp_groups_mean_ci.png.
Usage: python ci-clusters/hide/mlp_groups.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
OUT = HERE.parent / "mlp_groups_mean_ci.png"

GROUPS = ["neuron-aligned pair", "other pair", "larger cluster", "no cluster"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]   # Okabe-Ito


def main():
    z = np.load(CACHE / "cross_ci_F.npz")
    site, ids = z["site"].astype(int), z["ids"].astype(int)
    sites = [str(s) for s in z["sites"]]
    mean = z["mean"]
    clusters = np.load(CACHE / "clusters_F.npz", allow_pickle=True)["members"]
    layer = np.array([int(sites[s].split(".")[1]) for s in site])
    kind = np.array([sites[s].split(".", 2)[2] for s in site])

    group = np.full(len(ids), 3)                       # default: no cluster
    for c in clusters:
        have = {(layer[x], ids[x], kind[x]): x for x in c}
        in_pair = set()
        for (l, i, k), x in have.items():
            if k == "mlp.c_fc" and (l, i, "mlp.down_proj") in have:
                in_pair |= {x, have[(l, i, "mlp.down_proj")]}
        for x in c:
            group[x] = 0 if x in in_pair else (1 if len(c) == 2 else 2)

    is_mlp = np.array([k.startswith("mlp") for k in kind])
    bins = np.linspace(-6, 0, 49)
    # left column: counts; right column: per-group densities (each integrates to 1)
    fig, axes = plt.subplots(4, 2, figsize=(15, 14), sharex=True, sharey="col")
    for l, (ax_n, ax_d) in enumerate(axes):
        m_layer = is_mlp & (layer == l)
        for g, (name, col) in enumerate(zip(GROUPS, COLORS)):
            v = np.log10(mean[m_layer & (group == g)])
            for ax, dens in ((ax_n, False), (ax_d, True)):
                ax.hist(v, bins=bins, histtype="step", lw=1.8, color=col,
                        density=dens, label=f"{name} ({len(v):,})")
        title = f"layer {l} MLP: {m_layer.sum():,} alive components (c_fc + down_proj)"
        ax_n.set_title(title + " — counts", fontsize=10)
        ax_d.set_title(title + " — density per group", fontsize=10)
        for ax in (ax_n, ax_d):
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.25)
        ax_n.set_ylabel("components")
        ax_d.set_ylabel("density")
    for ax in axes[-1]:
        ax.set_xlabel("log10 sample mean CI")
    fig.suptitle("F: mean CI of MLP components by co-CI cluster status (r > 0.9)")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)
    for l in range(4):
        m_layer = is_mlp & (layer == l)
        print(f"layer {l}: " + ", ".join(
            f"{n} {int((m_layer & (group == g)).sum())} "
            f"(median CI {np.median(mean[m_layer & (group == g)]):.1e})"
            for g, n in enumerate(GROUPS)))


if __name__ == "__main__":
    main()
