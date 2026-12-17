"""Render ../report.md + ../memorization.png from hide/cache/results.json (local, seconds)."""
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

MODELS = ["pile_4l", "freqtest47"]
CATS = ["idiom", "literature", "scripture/rhyme", "speech/civic", "pop culture", "boilerplate"]
COLORS = dict(zip(CATS, ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"]))
MEM, PART = 0.8, 0.5  # teacher-forced top-1 accuracy cuts for "memorized" / "partial"

R = json.loads((HERE / "cache" / "results.json").read_text())
tok = load_tokenizer("pile_4l")


def stats(r, m):
    d = r[m]
    rank = np.array(d["rank"])
    lp, ll = np.log(d["p_full"]), np.log(d["p_local"])
    return dict(acc=float(np.mean(rank == 0)), p=float(np.mean(d["p_full"])),
                gain=float(np.mean(lp - ll)), greedy=d["greedy_match"], n=len(rank))


S = {m: [stats(r, m) for r in R] for m in MODELS}


def verdict(acc):
    return "memorized" if acc >= MEM else "partial" if acc >= PART else "no"


# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
acc = {m: np.array([s["acc"] for s in S[m]]) for m in MODELS}
n = np.array([s["n"] for s in S[MODELS[0]]])
rng = np.random.default_rng(0)
jit = lambda k: rng.uniform(-0.012, 0.012, k)  # noqa: E731
for c in CATS:
    i = np.array([r["category"] == c for r in R])
    ax[0].scatter(acc["pile_4l"][i] + jit(i.sum()), acc["freqtest47"][i] + jit(i.sum()),
                  s=30, color=COLORS[c], label=c, alpha=0.8)
    for k, m in enumerate(MODELS):
        ax[k + 1].scatter(n[i] * np.exp(jit(i.sum()) * 4), acc[m][i] + jit(i.sum()),
                          s=30, color=COLORS[c], alpha=0.8)
ax[0].plot([0, 1], [0, 1], color="gray", lw=0.8, ls="--")
ax[0].set(xlabel="pile_4l top-1 accuracy", ylabel="freqtest47 top-1 accuracy",
          title="per-snippet continuation accuracy", aspect="equal")
ax[0].legend(fontsize=8, loc="upper left")
for k, m in enumerate(MODELS):
    a = ax[k + 1]
    a.set_xscale("log")
    a.axhline(MEM, color="gray", lw=0.8, ls=":")
    a.set(xlabel="continuation length (tokens)", ylabel="top-1 accuracy", title=m, ylim=(-0.05, 1.05))
fig.tight_layout()
fig.savefig(OUT / "memorization.png", dpi=120)


# ---------- tables ----------
def blue(p):
    """White -> blue background for probability p; dark/light ink for contrast."""
    lo, hi = np.array([255, 255, 255]), np.array([42, 120, 214])
    c = (lo + (hi - lo) * p).astype(int)
    ink = "#ffffff" if p > 0.55 else "#111111"
    return f"background:rgb({c[0]},{c[1]},{c[2]});color:{ink}"


def piece(i):
    return html.escape(tok.decode([i]).replace("\n", "↵"))


def strip(r, m):
    d = r[m]
    out = []
    for t, p, top in zip(r["cont_ids"], d["p_full"], d["top1"]):
        title = f"p={p:.3f}" + ("" if top == t else f"; top-1: {tok.decode([top])!r}")
        mark = "" if top == t else "text-decoration:underline wavy #c0392b;"
        out.append(f'<span title="{html.escape(title)}" style="{blue(p)};{mark}'
                   f'white-space:pre;padding:0 1px">{piece(t)}</span>')
    return "".join(out)


TD = "border:1px solid #bbb;padding:3px 6px;vertical-align:top;background:#fff;color:#111"
TH = "border:1px solid #bbb;padding:3px 6px;background:#eee;color:#111"


def cell(x, extra=""):
    return f'<td style="{TD};{extra}">{x}</td>'


def snippet_table(cat):
    idx = [i for i, r in enumerate(R) if r["category"] == cat]
    idx.sort(key=lambda i: -(S["pile_4l"][i]["acc"] + S["freqtest47"][i]["acc"]))
    rows = [f'<tr><th style="{TH}">cue</th>'
            + "".join(f'<th style="{TH}">{m} continuation</th><th style="{TH}">acc · greedy · gain</th>'
                      for m in MODELS) + "</tr>"]
    for i in idx:
        r = R[i]
        cue = html.escape(r["text"].split("|")[0])
        tds = [cell(f'<span style="color:#666">{cue}</span>')]
        for m in MODELS:
            s = S[m][i]
            tds.append(cell(strip(r, m), "font-family:monospace"))
            tds.append(cell(f'{s["acc"]:.2f} · {s["greedy"]}/{s["n"]} · {s["gain"]:+.1f}',
                            "white-space:nowrap;text-align:right"))
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return '<table style="border-collapse:collapse;font-size:13px">' + "".join(rows) + "</table>"


def summary_table():
    head = (f'<tr><th style="{TH}">category</th><th style="{TH}">n</th>'
            + "".join(f'<th style="{TH}">{m}: mean acc</th><th style="{TH}">{m}: memorized / partial</th>'
                      f'<th style="{TH}">{m}: full greedy</th>' for m in MODELS) + "</tr>")
    rows = [head]
    for c in CATS + ["all"]:
        idx = [i for i, r in enumerate(R) if c in ("all", r["category"])]
        tds = [cell(f"<b>{c}</b>" if c == "all" else c), cell(len(idx))]
        for m in MODELS:
            a = np.array([S[m][i]["acc"] for i in idx])
            full = sum(S[m][i]["greedy"] == S[m][i]["n"] for i in idx)
            tds += [cell(f"{a.mean():.2f}"), cell(f"{(a >= MEM).sum()} / {((a >= PART) & (a < MEM)).sum()}"),
                    cell(full)]
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return '<table style="border-collapse:collapse;font-size:13px">' + "".join(rows) + "</table>"


def overall(m):
    a = np.array([s["acc"] for s in S[m]])
    g = np.array([s["gain"] for s in S[m]])
    return a.mean(), g.mean()


INTRO = (HERE / "intro.md").read_text(encoding="utf-8")  # hand-written method + findings

parts = [INTRO, "## Summary by category\n", summary_table(), "\n",
         "![memorization](memorization.png)\n",
         "## Per-snippet results\n",
         "Gray = cue (given, not scored). Each continuation token is shaded by "
         "p(true token | full context), white 0 → blue 1; a red wavy underline marks "
         "tokens where the model's top-1 prediction is something else (hover a token for "
         "p and the model's top-1). Right-hand numbers: teacher-forced top-1 accuracy · "
         "greedy exact-match prefix / continuation length · gain = mean "
         "ln p(full) − ln p(prev-token-only) in nats/token. Rows sorted by the two models' "
         "summed accuracy.\n"]
for c in CATS:
    parts += [f"### {c}\n", snippet_table(c), "\n"]
parts += [(HERE / "followup_ngram.md").read_text(encoding="utf-8"),  # table from ngram_report.py
          (HERE / "cache" / "ngram_table.html").read_text(encoding="utf-8"), ""]
(OUT / "report.md").write_text("\n".join(parts), encoding="utf-8")

for m in MODELS:
    a, g = overall(m)
    print(m, f"mean acc {a:.3f}  mean gain {g:+.2f} nats/token")
d = np.array(acc["freqtest47"]) - np.array(acc["pile_4l"])
print("freqtest47 - pile_4l acc: mean", round(d.mean(), 3), "better/worse/tie", (d > 0).sum(), (d < 0).sum(), (d == 0).sum())
for c in CATS:
    idx = [i for i, r in enumerate(R) if r["category"] == c]
    print(c, [round(np.mean([S[m][i]["acc"] for i in idx]), 2) for m in MODELS],
          "mean len", round(np.mean([S["pile_4l"][i]["n"] for i in idx]), 1))
