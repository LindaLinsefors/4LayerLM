"""size_vs_pfreq.png: model-average P(x > 0) (x axis) vs model parameters / MLP width (y axis).

Run: python size_plot.py   (local, seconds; uses whatever hide/cache/stats_*.npz exist)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
MODELS = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m",
          "pythia-1b", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b", "pythia-12b"]
SIZE = {"14m": 14e6, "31m": 31e6, "70m": 70e6, "160m": 160e6, "410m": 410e6,
        "1b": 1.0e9, "1.4b": 1.4e9, "2.8b": 2.8e9, "6.9b": 6.9e9, "12b": 12e9}

models = [m for m in MODELS if (HERE / "cache" / f"stats_{m}.npz").exists()]
p, params, width = [], [], []
for m in models:
    d = np.load(HERE / "cache" / f"stats_{m}.npz")
    npos = d["npos"]  # (layers, neurons)
    p.append(npos.mean() / int(d["n_tokens"]))
    width.append(npos.shape[1])
    params.append(SIZE[m.split("-")[1]])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, y, label in [(axs[0], params, "parameters"), (axs[1], width, "MLP width (neurons per layer)")]:
    ax.plot(p, y, "o-", color="C0")
    for k, (m, xi, yi) in enumerate(zip(models, p, y)):
        clash = k > 0 and y[k - 1] == yi  # same width (1b / 1.4b): put this label below
        ax.annotate(m.split("-")[1], (xi, yi), fontsize=8, xytext=(4, -10 if clash else 2),
                    textcoords="offset points")
    ax.set(yscale="log", xlabel="mean P(x > 0) over all neurons and layers", ylabel=label)
    ax.grid(alpha=0.3)
fig.suptitle("Pythia: MLP neuron sign-frequency vs model size")
fig.tight_layout()
fig.savefig(HERE.parent / "size_vs_pfreq.png", dpi=130)
