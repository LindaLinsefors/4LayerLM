"""v-component -> o-component interaction heatmaps, per layer and per head,
all decompositions.

For layer l, every alive h.l.attn.v_proj component c (y axis) against every
alive h.l.attn.o_proj component c' (x axis), per head h and summed over heads:

    M_h[c, c'] = t_v(c) * (U_v,c,h . V_o,c',h) * ||U_o,c'||
    M[c, c']   = sum_h M_h[c, c']  =  t_v(c) * (U_v,c . V_o,c') * ||U_o,c'||

U_v,c = the v component's write (output) vector in the 768-d head-concatenated
value space and U_v,c,h its 128-d slice for head h; V_o,c' = the o component's
read-in vector in the same space (V_o,c',h = head-h slice); t_v(c) = the v
component's TYPICAL input activation = CI-weighted mean of a = x . V_v,c over
the 4,000 cached Pile rows (cache/typical_act_all_<dec>.npz,
typical_act_all_modal.py); ||U_o,c'|| = the norm of the o component's write
into the residual stream (full vector, the same for every head row). So M_h is
the norm of what o-component c' writes into the residual stream when head h
delivers v-component c at its typical activation with attention weight 1 --
NO attention weighting (user spec); the all-heads row is the case where every
head delivers it. Units: residual-stream norm. Gauge: t_v U_v is invariant
under the v component's sign flip; the o side is fixed to the majority-
positive-activation convention (comp_signs, as in all signed cos reports), so
a positive cell means "this v component drives the o component in its usual
direction".

Third column: signed cosine similarity cos(U_v,c,h, V_o,c',h) between the
head-h slices (all-heads row: the full 768-d vectors), BOTH sides in the
majority-positive gauge, color range fixed to [-1, 1].

Alive = sample mean CI > 1e-6 (old: harvest mean CI > 1e-6 via cross_alive);
dead components are filtered out (standing rule). Axes sorted by mean CI desc
(ties by id). Layout: 7 panel rows [all heads, head 0, ..., head 5] x 3
columns [M full-max symmetric scale | M fixed scale (+-FIXED all-heads,
+-FIXED/2 per head) | cosine, +-1]. h.<l>_top20.png = the same for only the
20 highest-mean-CI components of each matrix, every id labeled (mean CI).

Output: components/<dec>/v_dot_o/h.<l>.png and h.<l>_top20.png
Usage: python v_dot_o.py [F G Old A B C D E]   (local CPU, ~1 min per dec)
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "coci-heatmaps" / "hide"))
from interactive_cross import comp_signs  # noqa: E402

CH, CD = "coci-heatmaps/hide/cache", "compare-decomps/hide/cache"
DECS = {  # uv/signs/coci caches; alive_key -> cross_alive.npz (alive-only uv rows)
    "F": dict(uv=f"{CD}/uv_F.npz", signs=f"{CD}/act_signs_F.npz", coci=f"{CH}/coci_F.npz",
              alive_key=None, note="fitted RoPE = F's training forward"),
    "G": dict(uv=f"{CD}/uv_G.npz", signs=f"{CD}/act_signs_G.npz", coci=f"{CH}/coci_G.npz",
              alive_key=None, note="freqtest47's learned RoPE = G's training forward"),
    "Old": dict(uv=f"{CH}/uv_old.npz", signs=f"{CH}/act_signs_old.npz",
                coci=f"{CH}/coci_pile_4l.npz", alive_key="old", note="s-55ea3f9b"),
    "A": dict(uv=f"{CH}/uv_newA.npz", signs=f"{CH}/act_signs_newA.npz",
              coci=f"{CH}/coci_newA.npz", alive_key="newA", note="p-8383f5e5"),
    "B": dict(uv=f"{CH}/uv_newB.npz", signs=f"{CH}/act_signs_newB.npz",
              coci=f"{CH}/coci_newB.npz", alive_key="newB", note="p-4d9a6a12"),
    "C": dict(uv=f"{CD}/uv_C.npz", signs=f"{CD}/act_signs_C.npz", coci=f"{CD}/coci_C.npz",
              alive_key=None, note="broken-RoPE loader = C's training forward"),
    "D": dict(uv=f"{CD}/uv_D.npz", signs=f"{CD}/act_signs_D.npz", coci=f"{CD}/coci_D.npz",
              alive_key=None, note="broken-RoPE loader = D's training forward"),
    "E": dict(uv=f"{CD}/uv_E.npz", signs=f"{CD}/act_signs_E.npz", coci=f"{CD}/coci_E.npz",
              alive_key=None, note="broken-RoPE loader = E's training forward"),
}
TYP_NAME = {"Old": "old"}  # typical_act_all_<name>.npz naming
N_HEAD, HEAD_DIM = 6, 128
N_TOP = 20
FIXED = 0.5      # fixed color scale, all-heads M (residual-stream norm units); heads: FIXED/2
DPI = 100
SCALE, SCALE_TOP = 2, 24      # px per cell


def load_dec(dec):
    d = DECS[dec]
    uv = np.load(ROOT / d["uv"])
    signs = np.load(ROOT / d["signs"])
    coci = np.load(ROOT / d["coci"])
    typ = np.load(HERE / "cache" / f"typical_act_all_{TYP_NAME.get(dec, dec)}.npz")
    xa = np.load(ROOT / CH / "cross_alive.npz") if d["alive_key"] else None

    def alive_and_rows(mod):
        """(alive ids sorted by mean CI desc, uv row index of each, mean CI)."""
        mean = coci[f"{mod}|mean"]
        if xa is None:
            alive = np.flatnonzero(mean > 1e-6)
            rows = alive
        else:
            alive = np.asarray(xa[f"{d['alive_key']}|{mod}"])   # cache row order
            rows = np.arange(len(alive))
        o = np.lexsort((alive, -mean[alive]))
        return alive[o], rows[o], mean[alive[o]]

    return uv, signs, typ, alive_and_rows


def matrix(dec, layer, top=None):
    """Returns (M, Cs, (v_ids, v_ci), (o_ids, o_ci)) with M, Cs of shape
    (7, nv, no): index 0 = all heads (full vectors), 1..6 = heads 0..5."""
    uv, signs, typ, alive_and_rows = load_dec(dec)
    vm, om = f"h.{layer}.attn.v_proj", f"h.{layer}.attn.o_proj"
    v_ids, v_rows, v_ci = alive_and_rows(vm)
    o_ids, o_rows, o_ci = alive_and_rows(om)
    if top:
        v_ids, v_rows, v_ci = v_ids[:top], v_rows[:top], v_ci[:top]
        o_ids, o_rows, o_ci = o_ids[:top], o_rows[:top], o_ci[:top]
    s_v = comp_signs(signs, vm)[v_ids]
    s_o = comp_signs(signs, om)[o_ids]
    Uv = uv[f"{vm}|U"][v_rows].astype(np.float64)                  # (nv, 768)
    Vo = s_o[:, None] * uv[f"{om}|V"][o_rows].astype(np.float64)   # (no, 768), gauged
    Uo_norm = np.linalg.norm(uv[f"{om}|U"][o_rows].astype(np.float64), axis=1)
    t_v = typ[f"{vm}|typical"][v_ids]
    w = t_v[:, None] * Uo_norm[None, :]                            # (nv, no)

    def per_head(X):  # (n, 768) -> (7, n, 768): full vector, then head slices
        out = np.zeros((N_HEAD + 1, *X.shape))
        out[0] = X
        for h in range(N_HEAD):
            sl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
            out[h + 1, :, sl] = X[:, sl]
        return out

    Uv_h, Vo_h = per_head(Uv), per_head(Vo)
    dots = np.einsum("hvd,hod->hvo", Uv_h, Vo_h)
    M = w[None] * dots
    nu = np.linalg.norm(Uv_h, axis=2)                              # (7, nv)
    no_ = np.linalg.norm(Vo_h, axis=2)                             # (7, no)
    Cs = s_v[None, :, None] * dots / (nu[:, :, None] * no_[:, None, :])
    return M, Cs, (v_ids, v_ci), (o_ids, o_ci)


def make_figure(dec, layer, out, top=None):
    M, Cs, (v_ids, v_ci), (o_ids, o_ci) = matrix(dec, layer, top)
    nv, no = M.shape[1:]
    sc = SCALE_TOP if top else SCALE
    PW, PH = no * sc, nv * sc
    ML, MGAP, MR = (170 if top else 70), (150 if top else 90), 60
    MT, TT, MB = 90, 36, (150 if top else 76)
    CBGAP, CBW = 8, 14
    COL_W = PW + CBGAP + CBW + MGAP
    FW = ML + 3 * COL_W - MGAP + MR
    ROW_H = TT + PH + MB
    FH = MT + (N_HEAD + 1) * ROW_H
    fig = plt.figure(figsize=(FW / DPI, FH / DPI), dpi=DPI)

    def rect(px, py, w, h):
        return [px / FW, 1 - (py + h) / FH, w / FW, h / FH]

    row_names = ["all heads (sum)"] + [f"head {h}" for h in range(N_HEAD)]
    for r, rname in enumerate(row_names):
        vmax_full = max(np.abs(M[r]).max(), 1e-12)
        fixed = FIXED if r == 0 else FIXED / 2
        panels = [(f"M, {rname}", M[r], vmax_full, "full max"),
                  (f"M, {rname}", M[r], fixed, "fixed"),
                  (f"cos(U_v, V_o), {rname}", Cs[r], 1.0, "fixed")]
        for c, (pname, Z, vmax, sname) in enumerate(panels):
            x0 = ML + c * COL_W
            y0 = MT + r * ROW_H + TT
            ax = fig.add_axes(rect(x0, y0, PW, PH))
            im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           interpolation="nearest")
            ax.set_title(f"{pname}\ncolor range ±{vmax:.3g} ({sname}); "
                         f"|max| {np.abs(Z).max():.3f}", fontsize=9)
            ax.set_xlabel(f"h.{layer}.attn.o_proj comps ({no}), mean CI desc",
                          fontsize=8)
            ax.set_ylabel(f"h.{layer}.attn.v_proj comps ({nv}), mean CI desc",
                          fontsize=8)
            if top:
                ax.set_yticks(np.arange(nv))
                ax.set_yticklabels([f"{i}  ({ci:.2g})" for i, ci in zip(v_ids, v_ci)],
                                   fontsize=7)
                ax.set_xticks(np.arange(no))
                ax.set_xticklabels([f"{i}  ({ci:.2g})" for i, ci in zip(o_ids, o_ci)],
                                   fontsize=7)
            else:
                yt, xt = np.arange(0, nv, 25), np.arange(0, no, 25)
                ax.set_yticks(yt)
                ax.set_yticklabels([str(v_ids[i]) for i in yt], fontsize=5)
                ax.set_xticks(xt)
                ax.set_xticklabels([str(o_ids[i]) for i in xt], fontsize=5)
            ax.tick_params(axis="x", labelrotation=90)
            for sp in ax.spines.values():
                sp.set_position(("outward", 2.0))
            cax = fig.add_axes(rect(x0 + PW + CBGAP, y0, CBW, PH))
            fig.colorbar(im, cax=cax)
            cax.tick_params(labelsize=7)
    what = f"top-{top} mean-CI comps of each matrix" if top else "all alive comps"
    sub = textwrap.fill(
        f"Columns 1-2: M = t_v · (U_v,h·V_o,h) · ‖U_o‖ — residual-stream write norm "
        f"of the o comp when head h delivers the v comp at its typical (CI-weighted "
        f"mean) activation with attention weight 1, no attention weighting (all-heads "
        f"row = sum over heads = full 768-d dot); o gauge = majority-positive "
        f"activation. Column 3: cosine similarity between the head-h slices of the v "
        f"comp's output vector U_v and the o comp's input vector V_o (all-heads row: "
        f"full vectors; both sign-gauged majority-positive), range ±1. "
        f"Tick labels = component ids{' (mean CI)' if top else ''}; "
        f"{DECS[dec]['note']}", width=int(FW / 8.5))
    fig.suptitle(
        f"{dec}  h.{layer}.attn: v_proj components → o_proj components ({what})\n"
        + sub, fontsize=10, y=1 - 8 / FH, va="top")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    for dec in (sys.argv[1:] or list(DECS)):
        outdir = ROOT / "components" / dec / "v_dot_o"
        outdir.mkdir(parents=True, exist_ok=True)
        for layer in range(4):
            make_figure(dec, layer, outdir / f"h.{layer}.png")
            make_figure(dec, layer, outdir / f"h.{layer}_top20.png", top=N_TOP)
            M, Cs, (v_ids, _), (o_ids, _) = matrix(dec, layer)
            hmax = np.abs(M[1:]).reshape(N_HEAD, -1).max(1)
            print(f"{dec} h.{layer}: {len(v_ids)} v × {len(o_ids)} o alive, "
                  f"|M| max {np.abs(M[0]).max():.3f}, p99 {np.percentile(np.abs(M[0]), 99):.3f}; "
                  f"per-head |M| max {np.array2string(hmax, precision=2)}; "
                  f"|cos| max all {np.abs(Cs[0]).max():.3f}, heads "
                  f"{np.array2string(np.abs(Cs[1:]).reshape(N_HEAD, -1).max(1), precision=2)}")
