"""Plots for qk-comp-threshold from hide/cache/{sweep*,strength}.npz:

  kl_vs_threshold.png  -- (top) mean KL(orig || thresholded) and NLL change vs
                          threshold, both strength definitions + controls;
                          (bottom) kept pair fraction vs threshold and the CCDF
                          of the two strength matrices.
  kl_vs_kept.png       -- KL as a function of the fraction of pairs kept.
  kl_vs_kept_linear.png -- same with linear axes (user request).
  kl_per_head.png      -- one head thresholded at a time, one line per head.
  `python plot.py alive` renders the alive-only reruns (cache/asweep*.npz)
  to the same figure names with an `_alive` suffix.

All cache/sweep*.npz files are merged (main grid, fine grid, control variants
'alive' and 'total_keepdead').  Also prints the summary table used in
report.md.  Local, seconds.  Run with PYTHONUTF8=1.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
# "python plot.py alive": the alive-only reruns (cache/asweep*.npz -> *_alive.png)
ALIVE = len(sys.argv) > 1 and sys.argv[1] == "alive"
GLOB, SUF = ("asweep*.npz", "_alive") if ALIVE else ("sweep*.npz", "")
POOL = "alive×alive pairs (386 q × 458 k)" if ALIVE else "768×768 pairs"

# merge every cache/sweep*.npz: keys "<strength>|<thr>|<field>"
data, n_pairs = {}, {}   # n_pairs per strength: 768*768 pairs, or 6x that
for f in sorted((HERE / "cache").glob(GLOB)):          # (pair, head)
    z = np.load(f)                                              # slots for perhead
    data.update({k: z[k] for k in z.files if "|" in k})
    for k in z.files:
        if "|" in k:
            n_pairs[k.split("|")[0]] = int(z["n_pairs"])
# a file's n_pairs is its first job's; perhead counts 6x (pair, head) slots
if "perhead" in n_pairs and n_pairs["perhead"] == n_pairs.get("total"):
    n_pairs["perhead"] *= 6
st = dict(np.load(HERE / "cache/strength.npz"))
if ALIVE:   # CCDF panel over alive x alive pairs only
    cc = np.load(HERE.parents[1] / "coci-heatmaps/hide/cache/coci_F.npz")
    ap = (cc["h.0.attn.q_proj|mean"] > 1e-6)[:, None] & \
         (cc["h.0.attn.k_proj|mean"] > 1e-6)[None, :]
    st = {k: (v[:, ap] if v.ndim == 3 else v[ap]) for k, v in st.items()}
COL = {"total": "#2a78d6", "head": "#d6552a", "perhead": "#111111",
       "total_keepdead": "#7b3fb8", "alive": "#1baf7a"}
LABEL = {"total": "strength = max_D |t t' Σ_h S_h|  (all-heads sum), one mask for all heads",
         "head": "strength = max_{D,h} |t t' S_h|, one mask for all heads",
         "perhead": "PER-HEAD masks: keep_h = [max_D |t t' S_h| ≥ θ]",
         "total_keepdead": "control: 'total' threshold on alive×alive pairs only, "
                           "all dead-component pairs kept",
         "alive": "control: alive×alive pairs only (no threshold)"}


# CI-masked reference (comp_attn_modal.py --mode ci-masked): a_c -> a_c * CI_c
# at the two L0 q/k sites, all pairs kept.  Drawn as a horizontal line in every
# KL panel (KL is always the y axis).
CI_KL = None
if (HERE / "cache/ci_masked.npz").exists():
    CI_KL = float(np.load(HERE / "cache/ci_masked.npz")["ci|kl"].mean())
CI_COL = "#c21fa0"
# per-head CI reference: head h CI-masked, other heads exact (ci-masked-heads)
CI_HEAD = {}
if (HERE / "cache/ci_masked_heads.npz").exists():
    zh = np.load(HERE / "cache/ci_masked_heads.npz")
    CI_HEAD = {h: float(zh[f"head{h}|kl"].mean()) for h in range(6)
               if f"head{h}|kl" in zh.files}


def ci_line(a, **kw):
    if CI_KL is not None:
        a.axhline(CI_KL, color=CI_COL, ls="-.", lw=1.3,
                  label=f"CI-masked L0 q/k (a_c · CI_c, all pairs): KL {CI_KL:.3f}",
                  **kw)


def thresholds_of(s):
    return np.array(sorted({float(k.split("|")[1]) for k in data
                            if k.split("|")[0] == s}))


stats, rows = {}, []
for s in ["perhead", "total", "head", "total_keepdead", "alive"]:
    thr = thresholds_of(s)
    if thr.size == 0:
        continue
    g = lambda t, key: data[f"{s}|{t:g}|{key}"]
    kl = np.array([g(t, "kl").mean() for t in thr])
    kl_med = np.array([np.median(g(t, "kl")) for t in thr])
    kl_p90 = np.array([np.quantile(g(t, "kl"), 0.9) for t in thr])
    dnll = np.array([(g(t, "nll_comp") - g(t, "nll_orig")).mean() for t in thr])
    agree = np.array([g(t, "agree").mean() for t in thr])
    kept = np.array([int(g(t, "n_kept")) for t in thr]) / n_pairs[s]
    stats[s] = dict(thr=thr, kl=kl, kl_med=kl_med, kl_p90=kl_p90, dnll=dnll,
                    agree=agree, kept=kept)
    for i, t in enumerate(thr):
        rows.append((s, t, kept[i], kl[i], kl_med[i], kl_p90[i], dnll[i], agree[i]))

n_tok = len(data["total|0|kl"])
print(f"{n_tok} tokens; {n_pairs} pairs/slots; NLL orig "
      f"{data['total|0|nll_orig'].mean():.4f}")
print(f"{'strength':15s} {'thr':>7s} {'kept':>8s} {'KL mean':>9s} {'KL med':>9s} "
      f"{'KL p90':>9s} {'dNLL':>8s} {'top1 agree':>10s}")
for r in rows:
    print(f"{r[0]:15s} {r[1]:7g} {r[2]:8.4f} {r[3]:9.5f} {r[4]:9.2e} {r[5]:9.2e} "
          f"{r[6]:+8.4f} {r[7]:10.4f}")

# ------------------------------------------------------------ figure 1 ----
X0 = 3e-5                            # thr = 0 plotted at the left edge
xs = lambda s: np.where(stats[s]["thr"] > 0, stats[s]["thr"], X0)
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
a = ax[0, 0]
for s in stats:
    if s == "alive":   # a single point, no threshold: horizontal reference
        a.axhline(stats[s]["kl"][0], color=COL[s], ls="--", lw=1.2, label=LABEL[s])
        continue
    a.plot(xs(s), stats[s]["kl"], "o-", color=COL[s], label=LABEL[s])
    if s in ("perhead", "total", "head"):
        a.plot(xs(s), stats[s]["kl_med"], "s--", color=COL[s], ms=4, alpha=0.6,
               label=f"{s}: median over tokens")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel("threshold on pair strength (logits at typical activation); "
             "leftmost point = 0 (nothing dropped)")
a.set_ylabel("KL(original || thresholded)  [nats / token]")
a.set_title("KL from the original model vs threshold (mean over tokens = solid)")
ci_line(a)
a.axhline(stats["total"]["kl"][0], color="gray", ls=":", lw=1)
a.text(X0, stats["total"]["kl"][0] * 1.3,
       "all alive pairs kept, dead dropped" if ALIVE else
       "faithfulness floor (all pairs kept)", fontsize=8, color="gray")
a.legend(fontsize=7, loc="upper left")
a.grid(alpha=0.3, which="both")

a = ax[0, 1]
for s in ["perhead", "total", "head", "total_keepdead"]:
    if s not in stats:
        continue
    a.plot(xs(s), stats[s]["dnll"], "o-", color=COL[s], label=f"{s}: ΔNLL")
    a.plot(xs(s), 1 - stats[s]["agree"], "^--", color=COL[s], ms=4, alpha=0.6,
           label=f"{s}: top-1 disagreement rate")
a.set_xscale("log"); a.set_yscale("symlog", linthresh=1e-3)
a.set_xlabel("threshold")
a.set_ylabel("ΔNLL (thresholded − original) [nats]  /  disagreement rate")
a.set_title("Loss cost and top-1 flips")
a.legend(fontsize=7); a.grid(alpha=0.3, which="both")

a = ax[1, 0]
for s in ["perhead", "total", "head", "total_keepdead"]:
    if s not in stats:
        continue
    a.plot(xs(s), stats[s]["kept"], "o-", color=COL[s], label=f"{s}: kept pairs")
if "alive" in stats:
    a.axhline(stats["alive"]["kept"][0], color=COL["alive"], ls="--", lw=1.2,
              label="alive×alive pairs")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel("threshold")
a.set_ylabel(f"fraction of the {POOL} kept\n"
             "(perhead: of the 6× (pair, head) slots)")
a.set_title("How many component pairs survive")
a.legend(fontsize=7); a.grid(alpha=0.3, which="both")

a = ax[1, 1]
for s in ["perhead", "total", "head"]:
    v = np.sort(st[s].ravel())[::-1]
    a.plot(v, np.arange(1, v.size + 1) / v.size, color=COL[s], label=f"{s}")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlim(1e-4, 30)
a.set_xlabel("pair strength m(c, c')  [logits]")
a.set_ylabel("fraction of pairs with strength ≥ m")
a.set_title("Strength distribution, all pairs (perhead: all (pair, head) slots) (CCDF)")
a.legend(fontsize=8); a.grid(alpha=0.3, which="both")

fig.suptitle("Decomposition F, h.0.attn: layer-0 attention scores from q/k component "
             "activations, pair interactions zeroed below a threshold\n"
             f"({n_tok:,} Pile tokens, sink seed 45, fitted RoPE"
             + ("; ALIVE components only" if ALIVE else "") + ")", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / f"kl_vs_threshold{SUF}.png", dpi=130)

# ------------------------------------------------- figure 2 (log + linear) ----
for scale, fname in [("log", f"kl_vs_kept{SUF}.png"),
                     ("linear", f"kl_vs_kept_linear{SUF}.png")]:
    fig, a = plt.subplots(figsize=(7, 5))
    for s in stats:
        kept, kl = stats[s]["kept"], stats[s]["kl"]
        if scale == "linear":           # the no-pairs point (6.9 nats) would
            m = kl < 2                  # squash everything else; drop it
            kept, kl, thr_s = kept[m], kl[m], stats[s]["thr"][m]
        else:
            thr_s = stats[s]["thr"]
        a.plot(kept, kl, "o-", color=COL[s], label=LABEL[s])
        for t, kx, ky in zip(thr_s, kept, kl):
            a.annotate(f"{t:g}", (kx, ky), fontsize=6, color=COL[s],
                       xytext=(3, 3), textcoords="offset points")
    ci_line(a)
    if scale == "log":
        a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(f"fraction of {POOL} kept (perhead: of (pair, head) slots)")
    a.set_ylabel("KL(original || thresholded)  [nats / token]")
    a.set_title(f"KL vs kept-pair fraction, {scale} axes (point labels = threshold)"
                + (" — ALIVE components only" if ALIVE else "")
                + ("\npoints with KL > 2 nats omitted" if scale == "linear" else ""),
                fontsize=10)
    a.legend(fontsize=7); a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=130)
# ------------------------------------------- figure 3: one head at a time ----
# strength "head<h>": only head h's pairs thresholded, the other five untouched
HEADS = [f"head{h}" for h in range(6) if f"head{h}|0.1|kl" in data]
if HEADS:
    hcol = plt.cm.viridis(np.linspace(0, 0.9, 6))
    # 2x2 grid: [KL vs theta log | KL vs theta linear] / [KL vs kept log | linear]
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    ax = [ax[0, 0], ax[1, 0], ax[1, 1], ax[0, 1]]   # keep the old 0/1/2 indices
    ylo, yhi, xlo = np.inf, 0.0, 1.0
    for s in HEADS:
        h = int(s[4:])
        thr = thresholds_of(s)
        kl = np.array([data[f"{s}|{t:g}|kl"].mean() for t in thr])
        kept = np.array([int(data[f"{s}|{t:g}|n_kept"]) for t in thr]) / n_pairs[s]
        lab = f"head {h}"
        ax[0].plot(thr, kl, "o-", color=hcol[h], label=lab)
        ok = kl < 0.3      # linear panels: drop the no-pairs endpoints (0.4-4 nats)
        ax[3].plot(thr[ok], kl[ok], "o-", color=hcol[h], label=lab)
        nz = kept > 0                   # log-x panel: the no-pairs point has no x
        ax[1].plot(kept[nz], kl[nz], "o-", color=hcol[h], label=lab)
        ylo, yhi = min(ylo, kl[nz].min()), max(yhi, kl[nz].max())
        xlo = min(xlo, kept[nz].min())
        ax[2].plot(kept[ok], kl[ok], "o-", color=hcol[h], label=lab)
        for t, kx, ky in zip(thr[ok], kept[ok], kl[ok]):
            ax[2].annotate(f"{t:g}", (kx, ky), fontsize=5, color=hcol[h],
                           xytext=(2, 2), textcoords="offset points")
    if "perhead" in stats:   # all six heads thresholded together, for reference
        ax[0].plot(xs("perhead"), stats["perhead"]["kl"], "k--", lw=1, alpha=0.5,
                   label="all six heads at once (perhead)")
        pk = stats["perhead"]["kl"] < 0.3
        ax[3].plot(stats["perhead"]["thr"][pk], stats["perhead"]["kl"][pk], "k--",
                   lw=1, alpha=0.5, label="all six heads at once (perhead)")
    ax[3].set_xlabel("threshold θ on this head's pair strength [logits]")
    ax[3].set_ylabel("KL  [nats / token]")
    ax[3].set_xlim(-0.02, 1.0)
    ax[3].set_title("KL vs threshold, linear axes, θ ≤ 1")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("threshold θ on this head's pair strength [logits]")
    ax[0].set_ylabel("KL(original || one head thresholded)  [nats / token]")
    ax[0].set_title("KL vs threshold, one head at a time (log axes)")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    if CI_KL is not None:
        yhi = max(yhi, CI_KL)           # keep the CI-masked reference in view
    ax[1].set_xlim(xlo / 2, 1.3); ax[1].set_ylim(ylo / 1.3, yhi * 1.3)
    ax[1].set_xlabel(f"fraction of this head's {POOL} kept")
    ax[1].set_ylabel("KL  [nats / token]")
    ax[1].set_title("KL vs kept fraction (log axes)")
    ax[2].set_xlabel(f"fraction of this head's {POOL} kept")
    ax[2].set_ylabel("KL  [nats / token]")
    ax[2].set_title("KL vs kept fraction (linear axes; KL > 0.3 omitted)")
    for a in ax:
        for h, v in CI_HEAD.items():   # one dash-dot line per head, head color
            a.axhline(v, color=hcol[h], ls="-.", lw=1.1, alpha=0.9,
                      label=f"head {h} CI-masked, others exact: KL {v:.3f}")
        a.grid(alpha=0.3, which="both"); a.legend(fontsize=7, ncol=2)
    fig.suptitle("Thresholding ONE layer-0 head's component-pair interactions, the other "
                 "five heads untouched (decomposition F, sink seed 45"
                 + ("; ALIVE components only" if ALIVE else "") + ")", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / f"kl_per_head{SUF}.png", dpi=130)
    print(f"{'head':6s} " + " ".join(f"{t:>7g}" for t in thresholds_of(HEADS[0])))
    for s in HEADS:
        thr = thresholds_of(s)
        print(f"{s:6s} " + " ".join(f"{data[f'{s}|{t:g}|kl'].mean():7.4f}" for t in thr))
    print("kept fraction:")
    for s in HEADS:
        thr = thresholds_of(s)
        print(f"{s:6s} " + " ".join(
            f"{int(data[f'{s}|{t:g}|n_kept']) / n_pairs[s]:7.4f}" for t in thr))

print("figures written to", OUT)
