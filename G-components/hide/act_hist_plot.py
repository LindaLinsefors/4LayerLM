"""Plot activation histograms for the top-2 mean-CI components per G matrix.

Reads hide/cache/act_hist_G.npz (from act_hist_modal.py) + the majority-
positive sign gauge (compare-decomps/hide/cache/act_signs_G.npz, comp_signs
rule from coci-heatmaps/hide/interactive_cross.py) and writes one figure per
matrix to G-components/act_hist/<matrix>.png: two panels (top-1 / top-2
component), log-y count histogram of a = x.V_c over 2.05M tokens, with the
CI>0.1 firing subset overlaid.
Run: python G-components/hide/act_hist_plot.py  (local, seconds)
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "coci-heatmaps" / "hide"))
from interactive_cross import comp_signs  # noqa: E402

MODS = [f"h.{l}.{m}" for l in range(4)
        for m in ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
                  "mlp.c_fc", "mlp.down_proj"]]
C_ALL, C_FIRE = "#0072B2", "#E69F00"  # Okabe-Ito blue / orange

hist = np.load(HERE / "cache" / "act_hist_G.npz")
coci = np.load(ROOT / "coci-heatmaps" / "hide" / "cache" / "coci_G.npz")
acts = np.load(ROOT / "compare-decomps" / "hide" / "cache" / "act_signs_G.npz")

out_dir = ROOT / "G-components" / "act_hist"
out_dir.mkdir(exist_ok=True)

for mod in MODS:
    mean = coci[f"{mod}|mean"].astype(np.float64)
    top2 = np.argsort(mean)[::-1][:2]
    signs = comp_signs(acts, mod)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, c in zip(axes, top2):
        c = int(c)
        edges = hist[f"{mod}|{c}|edges"].astype(np.float64)[::3]
        cnt = hist[f"{mod}|{c}|counts"].astype(np.float64).reshape(-1, 3).sum(1)
        cnt_f = (hist[f"{mod}|{c}|counts_fire"].astype(np.float64)
                 .reshape(-1, 3).sum(1))
        if signs[c] < 0:  # majority-positive gauge: flip the axis
            edges = -edges[::-1]
            cnt, cnt_f = cnt[::-1], cnt_f[::-1]
        ax.stairs(cnt, edges, fill=True, color=C_ALL, alpha=0.5,
                  label="all tokens")
        ax.stairs(cnt_f, edges, fill=True, color=C_FIRE, alpha=0.5,
                  label=f"firing (CI > 0.1), n={int(hist[f'{mod}|{c}|nfire'])}")
        ax.set_yscale("log")
        ax.set_xlabel("input activation  a = x·V_c")
        ax.set_title(f"{mod}:{c}   mean CI {mean[c]:.4g}"
                     + ("   (sign flipped)" if signs[c] < 0 else ""),
                     fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("token count")
    fig.tight_layout()
    fig.savefig(out_dir / f"{mod}.png", dpi=110)
    plt.close(fig)
    print(f"{mod}: comps {list(map(int, top2))}, "
          f"signs {[int(signs[int(c)]) for c in top2]}")
print("figures in", out_dir)
