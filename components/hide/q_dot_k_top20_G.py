"""RoPE-rotated q.k score heatmaps for G, h.<l>.attn layers 0-3 -- top-20 zoom.

RoPE: G was trained with freqtest47's EXACT learned spectrum (raw inv_freq, incl. 6 slightly-negative planes: own-pretrain/hide/cache/inv_freq_trajectory.npz, final step) — G's training-time forward, no caveat.

Same figures as q_dot_k_G.py (see its docstring for the score definition and
data sources) except: the y axis holds only the TOP-20 sample-mean-CI alive
components of the varying matrix (instead of all alive comps), and the x axis
only distances D = 0..99. Larger pixels per cell, every row labeled. Like
q_dot_k, a 3rd column shows the cosine similarity between the distance-rotated
q out-vector and the k out-vector (per head; full 768-d vectors in the
all-heads row; sign gauge = typical-activation sign).

Output: components/G/q_dot_k_top20/<fixed matrix short>/<fixed CI:.2f>-CI-<id>.png
(folder names the FIXED component's matrix, standard components/G convention).
Local, no GPU, ~1 min per layer (160 figures total).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

N_HEAD, HEAD_DIM = 6, 128
N_D = 100
N_TOP = 20
DPI = 100
SCALE = 10

uv = np.load(ROOT / "compare-decomps/hide/cache/uv_G.npz")
cc = np.load(ROOT / "coci-heatmaps/hide/cache/coci_G.npz")
typ = np.load(HERE / "cache/typical_act_G.npz")

# corrected RoPE spectrum (rotate-half: plane p pairs dims p and p+64)
inv_freq = np.load(ROOT / "own-pretrain/hide/cache/inv_freq_trajectory.npz")
inv_freq = inv_freq["inv_freq"][int(np.argmax(inv_freq["steps"]))].astype(np.float64)
ang = np.arange(N_D)[:, None] * inv_freq[None, :]          # (100, 64)
COS = np.concatenate([np.cos(ang), np.cos(ang)], axis=1)   # (100, 128)
SIN = np.concatenate([np.sin(ang), np.sin(ang)], axis=1)


def rot(t):
    n = t.shape[-1] // 2
    return np.concatenate([-t[..., n:], t[..., :n]], axis=-1)


def scores(fixed_mod, fixed_id, vary_mod, order):
    """(N, 6, N_D) per-head score maps, typical-activation weighted, plus the
    sign-gauged cosine maps: per head (N, 6, N_D) and all-heads (N, N_D)."""
    f = uv[f"{fixed_mod}|U"][fixed_id].astype(np.float64).reshape(N_HEAD, -1)
    V = uv[f"{vary_mod}|U"][order].astype(np.float64).reshape(-1, N_HEAD,
                                                              HEAD_DIM)
    # rotate the fixed vector: +D if it is the query, -D if it is the key
    # (score(D) = (R_D q).k = q.(R_-D k))
    sgn = 1.0 if "q_proj" in fixed_mod else -1.0
    frot = f[None] * COS[:, None, :] + rot(f)[None] * (sgn * SIN)[:, None, :]
    S = np.einsum("dhp,nhp->nhd", frot, V)               # raw per-head dots
    t_f = typ[f"{fixed_mod}|typical"][fixed_id]
    t_v = typ[f"{vary_mod}|typical"][order]
    # cosine between the rotated fixed out-vector and each varying comp's
    # out-vector, per head and for the full 768-d vectors (all heads); RoPE is
    # orthogonal so |R_D f| = |f|; sign gauge = typical-activation sign of
    # both components (the score product below is gauge-invariant on its own)
    g = np.where(t_f < 0, -1.0, 1.0) * np.where(t_v < 0, -1.0, 1.0)  # (N,)
    C_head = S / (np.linalg.norm(f, axis=-1)[None, :, None]
                  * np.linalg.norm(V, axis=-1)[:, :, None]) * g[:, None, None]
    C_tot = S.sum(axis=1) / (np.linalg.norm(f)
                             * np.linalg.norm(V.reshape(len(order), -1),
                                              axis=-1))[:, None] * g[:, None]
    return S / np.sqrt(HEAD_DIM) * t_f * t_v[:, None, None], C_head, C_tot


def make_figure(fixed_mod, fixed_id, vary_mod, order, out):
    S, C_head, C_tot = scores(fixed_mod, fixed_id, vary_mod, order)
    total = S.sum(axis=1)
    # (name, unit, all-heads range, per-head range) per column; the cosine
    # column's range follows the "full max" convention (total row | head rows)
    scales = [("full max", "logits", np.abs(total).max(), np.abs(S).max()),
              ("fixed", "logits", 4.0, 2.0),
              ("full max", "cosine", np.abs(C_tot).max(), np.abs(C_head).max())]

    N = len(order)
    PW, PH = N_D * SCALE, N * SCALE
    ML, MGAP, MR = 64, 136, 120
    MT, TT, MB = 56, 40, 36
    CBGAP, CBW = 8, 14
    FW = ML + 3 * PW + 2 * MGAP + MR
    ROW_H = TT + PH + MB
    FH = MT + 7 * ROW_H
    fig = plt.figure(figsize=(FW / DPI, FH / DPI), dpi=DPI)

    def rect(px, py, w, h):  # pixel rect (from top-left) -> figure fraction
        return [px / FW, 1 - (py + h) / FH, w / FW, h / FH]

    ytick = np.arange(N)
    maps = [total] + [S[:, h] for h in range(N_HEAD)]
    cmaps = [C_tot] + [C_head[:, h] for h in range(N_HEAD)]
    titles = ["all heads (sum)"] + [f"head {h}" for h in range(N_HEAD)]
    for r, (Ms, Mc, title) in enumerate(zip(maps, cmaps, titles)):
        for c, (sname, unit, vt, vh) in enumerate(scales):
            M = Mc if unit == "cosine" else Ms
            x0 = ML + c * (PW + MGAP)
            y0 = MT + r * ROW_H + TT
            ax = fig.add_axes(rect(x0, y0, PW, PH))
            vmax = vt if r == 0 else vh
            im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vmax,
                           vmax=vmax, interpolation="nearest")
            what = "cos(R_D U_q, U_k)" if unit == "cosine" else "score"
            ax.set_title(f"{title} {what}   (color range ±{vmax:.3g} {unit}, "
                         f"{sname}; this panel's |max| {np.abs(M).max():.3f})",
                         fontsize=9)
            ax.set_xlabel("distance D (key D tokens before query)", fontsize=8)
            ax.set_ylabel(f"top-{N_TOP} {vary_mod} comps, mean CI desc",
                          fontsize=8)
            ax.set_yticks(ytick)
            ax.set_yticklabels([str(order[i]) for i in ytick], fontsize=7)
            ax.tick_params(axis="x", labelsize=7)
            # spines sit centered on the axes edge and would cover the edge
            # data rows -- move them out far enough to leave a visible white
            # gap, so a dark edge row cannot merge with the black frame
            for sp in ax.spines.values():
                sp.set_position(("outward", 2.0))
            cax = fig.add_axes(rect(x0 + PW + CBGAP, y0, CBW, PH))
            fig.colorbar(im, cax=cax)
            cax.tick_params(labelsize=7)

    fig.suptitle(
        f"G  {fixed_mod}:{fixed_id} · RoPE(D) · {vary_mod} (top-{N_TOP} by "
        f"mean CI), D 0..{N_D - 1}, weighted by typical activations\n"
        f"score = t_q t_k (R_D U_q)·U_k/√128 per head (logits at typical "
        "activation; t = CI- and corpus-weighted mean of x·V); 3rd column = "
        "cos(R_D U_q, U_k) per head / of the full vectors (unweighted, sign "
        "gauge = typical-activation sign), corrected "
        "learned RoPE spectrum; y ticks = component ids",
        fontsize=11, y=1 - 6 / FH, va="top")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


for fixed_mod, vary_mod in [(f"h.{l}.attn.{a}_proj", f"h.{l}.attn.{b}_proj")
                            for l in range(4) for a, b in
                            [("q", "k"), ("k", "q")]]:
    mean_f = cc[f"{fixed_mod}|mean"]
    mean_v = cc[f"{vary_mod}|mean"]
    order = np.argsort(mean_v)[::-1][:N_TOP]  # top-20 by mean CI desc
    top = np.argsort(mean_f)[::-1][:N_TOP]
    outdir = ROOT / "components/G/q_dot_k_top20" / fixed_mod.replace("_proj", "")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"fixed {fixed_mod} top-{N_TOP} vs top-{N_TOP} {vary_mod}:")
    for fid in top:
        out = outdir / f"{mean_f[fid]:.2f}-CI-{fid}.png"
        make_figure(fixed_mod, int(fid), vary_mod, order, out)
        print(f"  {fixed_mod}:{fid} (mean CI {mean_f[fid]:.3g}) -> {out.name}")
