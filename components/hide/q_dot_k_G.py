"""RoPE-rotated q.k score heatmaps for decomposition G, h.<l>.attn, layers 0-3.

RoPE: G was trained with freqtest47's EXACT learned spectrum (raw inv_freq, incl. 6 slightly-negative planes: own-pretrain/hide/cache/inv_freq_trajectory.npz, final step) — G's training-time forward, no caveat.

For each FIXED component (the top-20 sample-mean-CI comps of each layer's
q_proj and k_proj), heatmaps of the attention-score contribution against
every alive component of the OPPOSITE matrix as a function of query-key
distance D, per head and summed over heads:

    score_h(c, D) = t_fix t_c (R_D U_q,h) . U_k,c,h / sqrt(128)

U = the components' write (output) factors reshaped to (6 heads, 128); R_D is
the RoPE rotation at relative position D applied to the query side
(relative-position identity (R_i q).(R_j k) = (R_{i-j} q).k; for a fixed k
component we equivalently rotate it by -D and dot with every alive q comp).
t = TYPICAL ACTIVATION: the CI- and token-frequency-weighted mean of the input
activation a = x @ V over the 4,000 cached Pile rows, t = sum CI*a / sum CI,
from cache/typical_act_G.npz (typical_act_modal_G.py, learned-RoPE forward).
The map is the attention-logit contribution of the pair when both components
sit at their typical activations; the product is gauge-invariant, so no
sign-gauge fixing is needed. RoPE uses the FITTED corrected frequencies
(own-pretrain/hide/cache/inv_freq_trajectory.npz (final step, raw), rotate-half convention, dims
(p, p+64) paired) -- for G this IS the training-time spectrum (G was trained
with it by sink-models/redo-decomps/), so unlike C there is no mis-load
caveat anywhere in this pipeline.

Per figure: 7 panel rows (all-heads sum + heads 0-5; head panels sum to the
total) x 3 columns (score, full-max color scale | score, fixed +-4 logits total
/ +-2 per head | COSINE SIMILARITY between the distance-rotated q out-vector
and the k out-vector, cos_h(c, D) = (R_D U_q,h) . U_k,c,h / (|U_q,h| |U_k,c,h|)
per head and, in the all-heads row, the cosine of the full 768-d vectors
sum_h (R_D U_q,h) . U_k,h / (|U_q| |U_k|); unweighted by activations, sign
gauge = typical-activation sign of both components, full-max color scale);
y = alive comps of the varying matrix by sample mean CI desc (ticks =
component ids), x = D 0..511. Exactly SCALE px per step/component (manual
pixel layout; spines offset outward so edge rows are not covered).

Output: components/G/q_dot_k/<fixed matrix short>/<fixed CI:.2f>-CI-<id>.png
(folder names the FIXED component's matrix, like the other components/G
figure types: h.<l>.attn.q holds that layer's top-20 q comps' figures, each vs
all alive k comps of the same layer, and vice versa). Local, no GPU, ~2 min
per layer (160 figures total).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

N_HEAD, HEAD_DIM = 6, 128
N_CTX = 512
N_TOP = 20
DPI = 100
SCALE = 2

uv = np.load(ROOT / "compare-decomps/hide/cache/uv_G.npz")
cc = np.load(ROOT / "coci-heatmaps/hide/cache/coci_G.npz")
typ = np.load(HERE / "cache/typical_act_G.npz")

# corrected RoPE spectrum (rotate-half: plane p pairs dims p and p+64)
inv_freq = np.load(ROOT / "own-pretrain/hide/cache/inv_freq_trajectory.npz")
inv_freq = inv_freq["inv_freq"][int(np.argmax(inv_freq["steps"]))].astype(np.float64)
ang = np.arange(N_CTX)[:, None] * inv_freq[None, :]        # (512, 64)
COS = np.concatenate([np.cos(ang), np.cos(ang)], axis=1)   # (512, 128)
SIN = np.concatenate([np.sin(ang), np.sin(ang)], axis=1)


def rot(t):
    n = t.shape[-1] // 2
    return np.concatenate([-t[..., n:], t[..., :n]], axis=-1)


def scores(fixed_mod, fixed_id, vary_mod, order):
    """(N, 6, 512) per-head score maps, typical-activation weighted, plus the
    sign-gauged cosine maps: per head (N, 6, 512) and all-heads (N, 512)."""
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
    PW, PH = N_CTX * SCALE, N * SCALE
    ML, MGAP, MR = 64, 136, 120
    MT, TT, MB = 56, 40, 36
    CBGAP, CBW = 8, 14
    FW = ML + 3 * PW + 2 * MGAP + MR
    ROW_H = TT + PH + MB
    FH = MT + 7 * ROW_H
    fig = plt.figure(figsize=(FW / DPI, FH / DPI), dpi=DPI)

    def rect(px, py, w, h):  # pixel rect (from top-left) -> figure fraction
        return [px / FW, 1 - (py + h) / FH, w / FW, h / FH]

    ytick = np.arange(0, N, 20)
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
            ax.set_ylabel(f"alive {vary_mod} comps, mean CI desc", fontsize=8)
            ax.set_yticks(ytick)
            ax.set_yticklabels([str(order[i]) for i in ytick], fontsize=4.5)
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
        f"G  {fixed_mod}:{fixed_id} · RoPE(D) · {vary_mod} (alive, {N} "
        f"comps), weighted by typical activations\n"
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
    alive = np.flatnonzero(mean_v > 1e-6)
    order = alive[np.lexsort((alive, -mean_v[alive]))]  # CI desc, ties by id
    top = np.argsort(mean_f)[::-1][:N_TOP]
    outdir = ROOT / "components/G/q_dot_k" / fixed_mod.replace("_proj", "")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"fixed {fixed_mod} top-{N_TOP} vs {len(order)} alive {vary_mod}:")
    for fid in top:
        out = outdir / f"{mean_f[fid]:.2f}-CI-{fid}.png"
        make_figure(fixed_mod, int(fid), vary_mod, order, out)
        print(f"  {fixed_mod}:{fid} (mean CI {mean_f[fid]:.3g}) -> {out.name}")
