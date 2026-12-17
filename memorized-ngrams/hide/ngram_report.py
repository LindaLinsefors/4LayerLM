"""Figure ../context_k.png + the Lorem-ipsum n-gram table (hide/cache/ngram_table.html)
from hide/cache/{ngram_stats,context_k}.json (local, seconds)."""
import html
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
sys.path.insert(0, str(HERE.parents[1]))
from load import load_tokenizer  # noqa: E402

tok = load_tokenizer("pile_4l")
NG = json.loads((HERE / "cache" / "ngram_stats.json").read_text())
CK = json.loads((HERE / "cache" / "context_k.json").read_text())
ng = {s["text"]: s for s in NG["snippets"]}
KS = ["1", "2", "3", "4", "6", "0"]
KLAB = ["1", "2", "3", "4", "6", "all"]
MODELS = {"pile_4l": "#E69F00", "freqtest47": "#0072B2"}
LOREM = next(s for s in CK if s["text"].startswith("Lorem"))


def data_probs(text):
    rows = [r for r in ng[text]["rows"] if r["cont"]]
    pbi = np.array([r["bi"] / r["uni_prev"] for r in rows])
    ptri = np.array([r["tri"] / max(r["bi_pp"], 1) for r in rows])
    return pbi, ptri


fig, ax = plt.subplots(1, 2, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
# --- panel 1: Lorem, per token ---
a = ax[0]
pbi, ptri = data_probs(LOREM["text"])
x = np.arange(len(pbi))
a.plot(x, pbi, "k:", marker="o", ms=3, label="data bigram  P(x_i | x_{i-1})")
a.plot(x, ptri, "k--", marker="s", ms=3, label="data trigram  P(x_i | x_{i-2} x_{i-1})")
for m, c in MODELS.items():
    for k, ls in [("3", ":"), ("6", "--"), ("0", "-")]:
        a.plot(x, LOREM["res"][m][k]["p"], color=c, ls=ls, lw=1.4,
               label=f"{m}, last {'all' if k == '0' else k} tokens")
a.set_xticks(x, [tok.decode([t]).replace(" ", "·") for t in LOREM["cont_ids"]], rotation=90, fontsize=8)
a.set_yscale("log")
a.set_ylim(1e-4, 1.5)
a.set(ylabel="probability of the true token", title="Lorem ipsum continuation: data n-gram vs model given only the last k tokens")
a.legend(fontsize=7.5, ncol=2, loc="lower left")
# --- panel 2: all boilerplate, acc vs k ---
a = ax[1]
for s in CK:
    lw, al = (2.4, 1) if s is LOREM else (0.8, 0.45)
    for m, c in MODELS.items():
        a.plot(range(len(KS)), [np.mean(s["res"][m][k]["top1"]) for k in KS], color=c, lw=lw, alpha=al)
for m, c in MODELS.items():
    a.plot([], [], color=c, label=m)
a.plot([], [], color="gray", lw=2.4, label="Lorem ipsum (bold)")
a.set_xticks(range(len(KS)), KLAB)
a.set(xlabel="tokens of snippet context k", ylabel="top-1 accuracy", ylim=(-0.03, 1.03),
      title="all 12 boilerplate snippets")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "context_k.png", dpi=120)

# --- Lorem table ---
TD = "border:1px solid #bbb;padding:2px 6px;background:#fff;color:#111;text-align:right"
TH = "border:1px solid #bbb;padding:2px 6px;background:#eee;color:#111"
hdr = ["prev → token", "count(prev)", "count(token)", "count(prev token)", "P_bigram", "P_trigram"]
rows = ["<tr>" + "".join(f'<th style="{TH}">{h}</th>' for h in hdr) + "</tr>"]
for r in ng[LOREM["text"]]["rows"]:
    if not r["cont"]:
        continue
    pair = html.escape(f"{tok.decode([r['prev']])!r} → {tok.decode([r['tok']])!r}")
    vals = [f"{r['uni_prev']:,}", f"{r['uni_tok']:,}", f"{r['bi']:,}",
            f"{r['bi'] / r['uni_prev']:.3f}", f"{r['tri'] / max(r['bi_pp'], 1):.3f}"]
    rows.append(f'<tr><td style="{TD};text-align:left;font-family:monospace">{pair}</td>'
                + "".join(f'<td style="{TD}">{v}</td>' for v in vals) + "</tr>")
(HERE / "cache" / "ngram_table.html").write_text(
    '<table style="border-collapse:collapse;font-size:12px">' + "".join(rows) + "</table>", encoding="utf-8")

for m in MODELS:
    print(m, "Lorem top1 by k:", [round(np.mean(LOREM["res"][m][k]["top1"]), 2) for k in KS],
          "| all boilerplate:", [round(np.mean([np.mean(s["res"][m][k]["top1"]) for s in CK]), 2) for k in KS])
print("Lorem data: median P_bi", round(np.median(pbi), 3), "frac P_bi>0.5", round((pbi > 0.5).mean(), 2),
      "| median P_tri", round(np.median(ptri), 3), "frac P_tri>0.5", round((ptri > 0.5).mean(), 2),
      "| tokens:", NG["n_tokens"])
print("Lorem openings ('L'->'orem'):", ng[LOREM["text"]]["rows"][0]["bi"])
