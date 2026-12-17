"""PCA of the freqtest47 input embeddings (wte) of the seven ␣<Weekday> tokens.

PCA is fitted on just these 7 vectors (centred on their own mean), so there are
6 non-trivial PCs. Plots every PC pair (PCi vs PCj, i < j <= 6) as a lower-
triangle grid, all axes on one common equal scale; points are direct-labelled and joined in week order
(Mon -> ... -> Sun -> Mon) by a thin grey line.

Writes ../weekday_pca.png. Seconds on CPU.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CKPT = ROOT / "sink-models/pretrain_cache/spd-t-freqtest47/model_step_100000.safetensors"

DAYS = [(7216, "Monday"), (7948, "Tuesday"), (8330, "Wednesday"), (8216, "Thursday"),
        (6794, "Friday"), (7814, "Saturday"), (6926, "Sunday")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
N_PC = 6

wte = load_file(CKPT)["wte.weight"]                      # (50277, 768); untied, so input embedding only
X = wte[[i for i, _ in DAYS]].astype(np.float64)
Xc = X - X.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
P = Xc @ Vt[:N_PC].T                                    # (7, 6) PC coordinates
var = S[:N_PC] ** 2 / (S ** 2).sum()
print("explained variance:", np.round(var, 3))
print("norms:", {d: round(float(np.linalg.norm(x)), 3) for (_, d), x in zip(DAYS, X)})

fig, axes = plt.subplots(N_PC - 1, N_PC - 1, figsize=(15, 15))
cyc = np.r_[np.arange(7), 0]
LIM = 1.2 * np.abs(P).max()                             # one common, equal scale for every axis
for r in range(N_PC - 1):                               # row r -> y = PC(r+2)
    for c in range(N_PC - 1):                           # col c -> x = PC(c+1)
        ax = axes[r, c]
        j, i = r + 1, c
        if i >= j:
            ax.axis("off")
            continue
        ax.plot(P[cyc, i], P[cyc, j], color="#c3c2b7", lw=1, zorder=1)
        for k, (_, name) in enumerate(DAYS):
            ax.scatter(P[k, i], P[k, j], s=60, color=COLORS[k], edgecolor="white", lw=1.5, zorder=2)
            ax.annotate(name[:3], (P[k, i], P[k, j]), xytext=(5, 4), textcoords="offset points",
                        fontsize=9, color="#333333")
        ax.axhline(0, color="#e5e5e0", lw=0.8, zorder=0)
        ax.axvline(0, color="#e5e5e0", lw=0.8, zorder=0)
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7, colors="#666666")
        for s in ax.spines.values():
            s.set_color("#cccccc")
        if r == N_PC - 2:
            ax.set_xlabel(f"PC{i + 1} ({var[i]:.0%})", fontsize=10)
        if c == 0:
            ax.set_ylabel(f"PC{j + 1} ({var[j]:.0%})", fontsize=10)

handles = [plt.Line2D([], [], marker="o", ls="", color=col, markersize=8, label=f"␣{d}")
           for col, (_, d) in zip(COLORS, DAYS)]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.95), fontsize=11, frameon=False,
           title="freqtest47 input embeddings\n(PCA over these 7 tokens;\ngrey line = week order)")
fig.suptitle("␣Monday … ␣Sunday embeddings: all PC pairs", fontsize=14, x=0.3, y=0.92)
fig.savefig(HERE.parent / "weekday_pca.png", dpi=110, bbox_inches="tight")
print("wrote weekday_pca.png")
