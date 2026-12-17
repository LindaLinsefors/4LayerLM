"""Colour-coded HTML version of the report's §3 table (median f_c, alive comps, L0..L3).
Each per-layer value is highlighted on a log scale, white at 0.01 (~ the no-alignment null)
to dark blue at 0.7; explicit background AND text colour on every cell so it reads in light
and dark themes. Prints the HTML; paste it into report.md between the TABLE markers.

Local, seconds (reads hide/cache/align.pkl from align.py).
"""
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
rows = pickle.load(open(HERE / "cache" / "align.pkl", "rb"))
MATS = ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "mlp.c_fc", "mlp.down_proj"]
COLS = ["A", "B", "H", "C", "D", "E", "F", "G", "I", "J", "Jcont", "Jf100", "Jf10"]
LABEL = {"Jcont": "J-cont", "Jf100": "J-faith100", "Jf10": "J-faith10"}
LO, HI = 0.01, 0.7
WHITE, DARK = np.array([255, 255, 255]), np.array([8, 48, 107])


def color(v):
    t = np.clip(np.log(v / LO) / np.log(HI / LO), 0, 1)
    bg = (WHITE + t * (DARK - WHITE)).round().astype(int)
    ink = "#ffffff" if t > 0.55 else "#111111"
    return "#%02x%02x%02x" % tuple(bg), ink


TD = "padding:2px 6px;border:1px solid #999;white-space:nowrap"
out = ['<table style="border-collapse:collapse;font-size:0.85em;font-family:monospace">',
       f'<tr><th style="{TD}">matrix</th>'
       + "".join(f'<th style="{TD}">{LABEL.get(c, c)}</th>' for c in COLS) + "</tr>"]
for m in MATS:
    cells = [f'<td style="{TD}">{m.split(".")[1]}</td>']
    for c in COLS:
        spans = []
        for l in range(4):
            r = rows[c][f"h.{l}.{m}"]
            v = float(np.median(r["diag"][r["alive"]]))
            bg, ink = color(v)
            spans.append(f'<span style="background:{bg};color:{ink};padding:0 2px">'
                         f'{f"{v:.2f}".lstrip("0")}</span>')
        # thick rule between the pile_4l (A/B/H), sink (C-G) and recipe-swap (I/J/J-cont) groups
        sep = ";border-left:3px solid #555" if c in ("C", "I") else ""
        cells.append(f'<td style="{TD}{sep}">' + " ".join(spans) + "</td>")
    out.append("<tr>" + "".join(cells) + "</tr>")
out.append("</table>")
print("\n".join(out))
