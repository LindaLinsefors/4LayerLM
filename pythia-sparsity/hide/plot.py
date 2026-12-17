"""Figures from hide/cache/stats_<model>.npz (made by stats_modal.py).

  sign_freq.png         mean P(x > 0) per layer vs relative depth, all models; + model mean vs size
  sign_freq_dist.png    distribution over neurons of per-neuron P(x > 0), per model and layer
  neuron_hists/<m>.png  pre-activation histograms of a random SAMPLE of neurons
                        (4 layers evenly spaced incl. first/last x 6 neurons, seed 0)

Run: python plot.py   (local, seconds)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE.parent
MODELS = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m",
          "pythia-1b", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b", "pythia-12b"]
SIZE = {"14m": 14e6, "31m": 31e6, "70m": 70e6, "160m": 160e6, "410m": 410e6,
        "1b": 1.0e9, "1.4b": 1.4e9, "2.8b": 2.8e9, "6.9b": 6.9e9, "12b": 12e9}
X_SCALE = 0.02  # must match stats_modal.py (bins uniform in asinh(x / X_SCALE))

models = [m for m in MODELS if (HERE / "cache" / f"stats_{m}.npz").exists()]
data = {m: np.load(HERE / "cache" / f"stats_{m}.npz") for m in models}
colors = plt.cm.viridis(np.linspace(0, 0.9, len(MODELS)))
color = {m: colors[MODELS.index(m)] for m in models}
size = {m: SIZE[m.split("-")[1]] for m in models}

# --- sign frequency per layer -------------------------------------------------------------
pfreq = {m: data[m]["npos"] / int(data[m]["n_tokens"]) for m in models}  # (L, n)
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.6, 1]})
for m in models:
    L = len(pfreq[m])
    a.plot((np.arange(L) + 0.5) / L, pfreq[m].mean(1), "o-", ms=3, color=color[m], label=m)
a.set(xlabel="relative depth (layer + 0.5) / n_layers", ylabel="mean over neurons of P(x > 0)",
      title="MLP neuron sign-frequency per layer", xlim=(0, 1))
a.legend(fontsize=8)
b.plot([size[m] for m in models], [pfreq[m].mean() for m in models], "ko-")
b.set(xscale="log", xlabel="parameters", ylabel="mean P(x > 0), all layers", title="model average")
for m in models:
    b.annotate(m.split("-")[1], (size[m], pfreq[m].mean()), fontsize=8, xytext=(3, 3),
               textcoords="offset points")
fig.tight_layout()
fig.savefig(OUT / "sign_freq.png", dpi=130)
plt.close(fig)

# --- distribution over neurons ------------------------------------------------------------
nc = 5
nr = -(-len(models) // nc)
fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 3.2 * nr), squeeze=False, sharex=True)
bins = np.linspace(0, 1, 51)
for ax, m in zip(axs.flat, models):
    L = len(pfreq[m])
    for l, c in zip(range(L), plt.cm.plasma(np.linspace(0, 0.9, L))):
        ax.hist(pfreq[m][l], bins, histtype="step", density=True, color=c, lw=1)
    ax.set(title=f"{m} (dark = first layer)", xlabel="per-neuron P(x > 0)", yscale="log")
for ax in axs.flat[len(models):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "sign_freq_dist.png", dpi=110)
plt.close(fig)

# --- sampled neuron histograms ------------------------------------------------------------
# Two views of the same sampled neurons:
#   neuron_hists/         counts per bin, x axis asinh-scaled  (= density in asinh(x/0.02))
#   neuron_hists_linear/  density per unit x, linear x in [-X_LIN, X_LIN]
# The asinh bins near 0 are ~50x narrower than at |x| ~ 1, so a dip at x = 0 in the
# asinh view does NOT imply a dip in density per unit x.
TICKS = [-10, -1, -0.1, 0, 0.1, 1, 10]
X_LIN = 4.0
for view in ["neuron_hists", "neuron_hists_linear"]:
    (OUT / view).mkdir(exist_ok=True)
for m in models:
    d = data[m]
    counts, edges = d["counts"], d["edges"]
    L, n, _ = counts.shape
    T = int(d["n_tokens"])
    u = np.arcsinh(edges / X_SCALE)
    layers = np.unique(np.linspace(0, L - 1, 4).round().astype(int))
    rng = np.random.default_rng(0)
    sample = [(l, np.sort(rng.choice(n, 6, replace=False))) for l in layers]
    for view in ["neuron_hists", "neuron_hists_linear"]:
        lin = view.endswith("linear")
        fig, axs = plt.subplots(len(layers), 6, figsize=(20, 2.8 * len(layers)), squeeze=False,
                                sharex=True)
        for row, (l, idx) in zip(axs, sample):
            for ax, i in zip(row, idx):
                if lin:
                    keep = (edges[:-1] >= -X_LIN) & (edges[1:] <= X_LIN)
                    dens = counts[l, i] / np.diff(edges) / T
                    ax.stairs(dens[keep], edges[np.r_[keep, False] | np.r_[False, keep]],
                              fill=True, color="C1", alpha=0.7)
                else:
                    ax.stairs(counts[l, i], u, fill=True, color="C0", alpha=0.7)
                ax.axvline(0, color="k", lw=0.8)
                ax.set_yscale("log")
                ax.set_title(f"L{l} n{i}  P(x>0)={d['npos'][l, i] / T:.3f}", fontsize=9)
        for ax in axs[-1]:
            if lin:
                ax.set_xlabel("pre-activation x")
            else:
                ax.set_xticks(np.arcsinh(np.array(TICKS) / X_SCALE), [str(t) for t in TICKS])
                ax.set_xlabel("pre-activation x (asinh scale)")
        for row in axs:
            row[0].set_ylabel("density per unit x" if lin else "count per bin")
        how = (f"density per unit x, |x| < {X_LIN}" if lin
               else f"counts, bins uniform in asinh(x/{X_SCALE})")
        fig.suptitle(f"{m}: pre-GELU activation histograms, random neurons "
                     f"({T / 1e6:.1f}M training tokens; {how})")
        fig.tight_layout()
        fig.savefig(OUT / view / f"{m}.png", dpi=100)
        plt.close(fig)

for m in models:
    print(f"{m:12s} NLL {float(data[m]['nll']):.3f}  mean P(x>0) {pfreq[m].mean():.3f}  "
          f"per layer {np.round(pfreq[m].mean(1), 3)}")
