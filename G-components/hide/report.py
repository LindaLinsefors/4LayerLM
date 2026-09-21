"""Render G-components/report.md: per matrix, the mean CI of the top-5
components (color-graded HTML table) + activation histograms of the top-2.

Data: coci-heatmaps/hide/cache/coci_G.npz (sample mean CI over the 4,000 cached
Pile rows = 2.05M tokens, decomposition G = p-47de0001, learned-spectrum forward).
Cell shading: linear in mean CI, white at 0 -> dark blue at 1, explicit
bg+ink so light/dark markdown themes both read.
Histogram figures come from act_hist_plot.py (run that first if they changed).
Run: python G-components/hide/report.py  (local, seconds)
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

MODS = [f"h.{l}.{m}" for l in range(4)
        for m in ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
                  "mlp.c_fc", "mlp.down_proj"]]

cache = np.load(ROOT / "coci-heatmaps" / "hide" / "cache" / "coci_G.npz")

DARK = np.array([8, 48, 107])  # matplotlib Blues top (#08306b)


def cell(ci: float, comp: int) -> str:
    t = float(np.clip(ci, 0.0, 1.0))  # linear: white at 0 -> dark blue at 1
    bg = (255 + t * (DARK - 255)).round().astype(int)
    ink = "#ffffff" if t > 0.55 else "#000000"
    return (f'<td style="padding:3px 8px;border:1px solid #999;'
            f'background:rgb({bg[0]},{bg[1]},{bg[2]});color:{ink};'
            f'text-align:right">{ci:.4g} ({comp})</td>')


head = "".join(
    f'<th style="padding:3px 8px;border:1px solid #999;background:#ddd;'
    f'color:#000">{h}</th>'
    for h in ["Matrix", "1st", "2nd", "3rd", "4th", "5th"])
rows_html = [f"<tr>{head}</tr>"]
top2 = {}
for mod in MODS:
    mean = cache[f"{mod}|mean"].astype(np.float64)
    top = np.argsort(mean)[::-1][:5]
    top2[mod] = [int(c) for c in top[:2]]
    tds = "".join(cell(mean[c], int(c)) for c in top)
    rows_html.append(
        f'<tr><td style="padding:3px 8px;border:1px solid #999;'
        f'background:#f5f5f5;color:#000;font-family:monospace">{mod}</td>'
        f"{tds}</tr>")
table = ('<table style="border-collapse:collapse;font-size:90%">'
         + "".join(rows_html) + "</table>")

lines = [
    "# Decomposition G: top-5 component mean CI per matrix",
    "",
    "Decomposition **G** = `p-47de0001` (C's recipe on Linda's own pretrain "
    "`t-freqtest47`). Mean CI = sample mean causal importance per component over the "
    "4,000 cached Pile rows (2.05M tokens), from `coci-heatmaps/hide/cache/coci_G.npz`; "
    "forward uses freqtest47's exact learned RoPE spectrum = G's training-time "
    "forward (no caveat).",
    "",
    "Each row lists the five largest per-component mean CIs of that matrix "
    "(component ids in parentheses). Cell shading is linear in mean CI, "
    "white at 0 → dark blue at 1.",
    "",
    table,
    "",
    "## Activation histograms of the top-2 components",
    "",
    "Per matrix, the input-activation distribution a = x·V_c of the top-2 "
    "mean-CI components over the same 2.05M tokens (majority-positive sign gauge; "
    "‖U_c‖ not folded in — same activation as the act-signs / "
    "activation-examples pipelines). Log-y counts; orange overlay = the tokens "
    "where the component fires (CI > 0.1). Computed by `hide/act_hist_modal.py` "
    "(Modal, fitted RoPE), plotted by `hide/act_hist_plot.py`.",
    "",
]
for mod in MODS:
    lines.append(f"### {mod}")
    lines.append("")
    lines.append(f"![{mod}](act_hist/{mod}.png)")
    lines.append("")

out = ROOT / "G-components" / "report.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {out}")
