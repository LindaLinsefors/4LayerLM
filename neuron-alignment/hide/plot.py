"""alignment.png: median f_c per matrix and layer, every decomposition.
Dotted line = no-alignment null: median over random unit vectors of the squared-norm fraction on
their LARGEST coordinate, max_i x_i^2/|x|^2 (~ (2 ln d)/d) -- what f_c would be if true components
were random directions and each component converged to the one nearest its init.
Top row alive comps, bottom row dead comps (C-H only; A/B dumps are alive-only).
Sink-target decompositions C-G warm colors, pile_4l-target A/B/H cool colors."""
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent


def null_median(d, n=20000, chunk=2000, seed=0):
    """Median over n random unit vectors of max_i x_i^2 / |x|^2."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n // chunk):
        p = rng.standard_normal((chunk, d)) ** 2
        out.append(p.max(1) / p.sum(1))
    return np.median(np.concatenate(out))


NULL = {d: null_median(d) for d in (768, 3072)}  # 0.0143, 0.0044
print("null medians:", NULL)
rows = pickle.load(open(HERE / "cache" / "align.pkl", "rb"))
MATS = ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "mlp.c_fc", "mlp.down_proj"]
COLORS = {"A": "#1f4e9c", "B": "#4a90d9", "H": "#7fc8e8",
          "C": "#b2182b", "D": "#d6604d", "E": "#f4a582", "F": "#8c510a", "G": "#dfa33a",
          "I": "#2ca02c", "J": "#9467bd", "Jcont": "#4b1f6f",
          "Jf100": "#e377c2", "Jf10": "#ff7f0e"}  # recipe swaps: I = G's recipe on pile_4l, J = H's recipe on freqtest47; Jf100/Jf10 = J with faithfulness coeff 100/10
DASHED = ("I", "J", "Jcont", "Jf100", "Jf10")
LABEL = {"Jcont": "J-cont", "Jf100": "J-faith100", "Jf10": "J-faith10"}  # Jcont = J continued 100k more steps

fig, axes = plt.subplots(2, 6, figsize=(18, 10), sharey=True, sharex=True)
for row, sel in enumerate(["alive", "dead"]):
    for ax, m in zip(axes[row], MATS):
        for n, c in COLORS.items():
            med = []
            for l in range(4):
                r = rows[n][f"h.{l}.{m}"]
                mask = r["alive"] if sel == "alive" else ~r["alive"]
                med.append(np.median(r["diag"][mask]) if mask.any() else np.nan)
            ax.plot(range(4), med, "s--" if n in DASHED else "o-", color=c, label=LABEL.get(n, n),
                    lw=2.4 if n in DASHED else 2 if n in "AHCF" else 1.3)
        ax.set_title(f"{m} ({sel})", fontsize=10)
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 1)
        d = 3072 if "mlp" in m else 768  # unit-side dimension
        ax.axhline(NULL[d], color="k", lw=1, ls=":", label="no-alignment null" if m == MATS[-1] else None)
        ax.set_xticks(range(4), [f"L{l}" for l in range(4)])
        ax.grid(alpha=0.3, which="both")
    axes[row, 0].set_ylabel(f"median $f_c$ ({sel} comps)")
axes[0, -1].legend(fontsize=8, ncol=2)
fig.suptitle("Fraction of the unit-side factor's squared norm on the init coordinate\n"
             "(warm = sink targets C–G, cool = pile_4l target A/B/H; dashed = recipe swaps I = G-recipe on pile_4l, J = H-recipe on freqtest47, J-cont = J trained 100k more steps,\n"
             "J-faith100/10 = J with faithfulness coeff 100/10 instead of 1000)")
fig.tight_layout()
fig.savefig(HERE.parent / "alignment.png", dpi=110)
print("saved", HERE.parent / "alignment.png")
