"""Figure for lorem_components.md (local, seconds).

-> memorized-ngrams/lorem_components.png
  (A) p(correct token) per continuation token: clean model, CI-masked decomposition,
      and CI mask with component groups ablated (seq 0 of lorem_J_groups.npz)
  (B) mean change in log p per token from each group ablation: Lorem passage vs the
      8 Pile control windows (same 42-token length, each with its own CI mask)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from load import load_tokenizer  # noqa: E402

tok = load_tokenizer("pile_4l")
d = np.load(HERE / "cache/lorem_J.npz")
g = np.load(HERE / "cache/lorem_J_groups.npz")
seq, nc = d["seq"], int(d["n_cue"])
labels = [tok.decode([int(t)]) for t in seq[1 + nc:]]
x = np.arange(len(labels))

fig, (a, b) = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw=dict(height_ratios=[1.3, 1]))
curves = [("clean model", np.exp(d["lp_clean"][nc:]), "k", "-"),
          ("CI mask (decomposition)", np.exp(g["lp|none|0"][nc:]), "#2a78d6", "-"),
          ("− dense (31)", np.exp(g["lp|dense|0"][nc:]), "#7f7f7f", "--"),
          ("− selective L3 (506)", np.exp(g["lp|selective_L3|0"][nc:]), "#e8a33d", "-"),
          ("− all selective (1,514)", np.exp(g["lp|selective|0"][nc:]), "#d03b3b", "-"),
          ("− mid (1,215)", np.exp(g["lp|mid|0"][nc:]), "#8e5bd0", ":")]
for name, p, col, ls in curves:
    a.plot(x, p, ls, color=col, marker="o", ms=3, lw=1.4, label=name)
a.set_xticks(x, [repr(l)[1:-1] for l in labels], rotation=70, fontsize=8)
a.set_ylabel("p(correct next token)")
a.set_ylim(-0.02, 1.02)
a.set_title("(A) 'Lorem ipsum| dolor sit amet, …' — freqtest47 through decomposition J", loc="left", pad=22)
a.legend(fontsize=8, ncol=6, loc="lower left", bbox_to_anchor=(0, 0.995), frameon=False)
a.grid(alpha=0.3)

groups = ["dense", "mid", "selective", "selective_attn", "selective_mlp",
          "selective_L0", "selective_L1", "selective_L2", "selective_L3", "enriched20"]
lor = [(g[f"lp|{n}|0"][nc:] - g["lp|none|0"][nc:]).mean() for n in groups]
ctl = [np.mean([(g[f"lp|{n}|{k}"][4:] - g[f"lp|none|{k}"][4:]).mean() for k in range(1, 9)])
       for n in groups]
w = 0.38
xx = np.arange(len(groups))
b.bar(xx - w / 2, lor, w, color="#d03b3b", label="Lorem passage")
b.bar(xx + w / 2, ctl, w, color="#7f7f7f", label="8 Pile control windows")
b.set_xticks(xx, groups, rotation=20, fontsize=9)
b.set_ylabel("Δ log p per token (nats)")
b.set_title("(B) ablating component groups (starting from each text's own CI mask)", loc="left")
b.axhline(0, color="k", lw=0.8)
b.legend(fontsize=9)
b.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(HERE.parent / "lorem_components.png", dpi=130)
print("saved", HERE.parent / "lorem_components.png")
