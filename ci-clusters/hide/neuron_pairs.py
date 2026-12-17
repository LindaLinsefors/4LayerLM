"""Neuron-aligned MLP component pairs of decomposition F: is the pair
(h.<l>.mlp.c_fc:i, h.<l>.mlp.down_proj:i) still geometrically one neuron, and
do its two halves share a CI pattern (co-CI r)?

Definitions (all from the weights, none from CI):
  U_fc[i]  in R^3072 : hidden-space write vector of component c_fc:i
                       (W_fc^T ~ V_fc^T U_fc, verified to 0.3 % rel. error)
  V_dn[i]  in R^3072 : hidden-space read vector of component down_proj:i
  diag frac    f_fc(i) = U_fc[i,i]^2 / |U_fc[i]|^2 ,  f_dn(i) = V_dn[i,i]^2 / |V_dn[i]|^2
               (1 at the neuron-aligned init, 1/3072 for an isotropic vector)
  hidden cos   c(i) = cos(U_fc[i], V_dn[i])   -- "generalized neuron": the c_fc
               half writes where the down half reads, even if that is not a
               single hidden unit (1 at init)
  same-index partner: argmax_j |cos(U_fc[i], V_dn[j])| == i

co-CI r between the two halves comes from cache/cross_ci_F.npz (alive
components only, sample mean CI > 1e-6).  The earlier scripts in this folder
(mlp_groups.py, neuron_interp_modal.py) called a pair "neuron-aligned" when
the two halves landed in one r > 0.9 cluster -- a behavioural definition; its
overlap with the geometric ones is reported too.

Writes ci-clusters/neuron_pairs_coci.png, neuron_pairs_geometry.png and
cache/neuron_pairs_F.npz (per-unit table).  Usage: python ci-clusters/hide/neuron_pairs.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
OUT = HERE.parent
D = 3072
COL = {"pair": "#0072B2", "null": "#999999", "dead": "#E69F00", "alive": "#0072B2"}


def load_tables():
    uv = np.load(ROOT / "compare-decomps" / "hide" / "cache" / "uv_F.npz")
    coci = np.load(ROOT / "coci-heatmaps" / "hide" / "cache" / "coci_F.npz")
    z = np.load(CACHE / "cross_ci_F.npz")
    site, ids, R = z["site"].astype(int), z["ids"].astype(int), z["r"]
    sites = [str(s) for s in z["sites"]]
    clusters = np.load(CACHE / "clusters_F.npz", allow_pickle=True)["members"]
    in_cluster_pair = set()
    for c in clusters:
        have = {(sites[site[x]], ids[x]) for x in c}
        in_cluster_pair |= {(int(s.split(".")[1]), i) for s, i in have
                            if s.endswith("c_fc") and (s.replace("c_fc", "down_proj"), i) in have}
    rng = np.random.default_rng(0)
    T = {}
    for l in range(4):
        fc, dn = f"h.{l}.mlp.c_fc", f"h.{l}.mlp.down_proj"
        U = uv[f"{fc}|U"].astype(np.float32)          # (C, 3072) write vectors
        V = uv[f"{dn}|V"].astype(np.float32)          # (C, 3072) read vectors
        Un = U / np.linalg.norm(U, axis=1, keepdims=True)
        Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
        M = Un @ Vn.T                                 # cos(U_fc[i], V_dn[j])
        t = dict(
            mean_fc=coci[f"{fc}|mean"], mean_dn=coci[f"{dn}|mean"],
            f_fc=np.diag(U) ** 2 / (U ** 2).sum(1), f_dn=np.diag(V) ** 2 / (V ** 2).sum(1),
            cos=np.diag(M), best_j=np.abs(M).argmax(1),
            offdiag_max=np.where(np.eye(D, dtype=bool), 0, np.abs(M)).max(1),
            r=np.full(D, np.nan), r_null=np.full(D, np.nan),
            in_cluster_pair=np.array([(l, i) in in_cluster_pair for i in range(D)]),
        )
        t["alive_fc"], t["alive_dn"] = t["mean_fc"] > 1e-6, t["mean_dn"] > 1e-6
        kf = {i: k for k, (s, i) in enumerate(zip(site, ids)) if sites[s] == fc}
        kd = {i: k for k, (s, i) in enumerate(zip(site, ids)) if sites[s] == dn}
        both = [i for i in range(D) if i in kf and i in kd]
        t["r"][both] = [float(R[kf[i], kd[i]]) for i in both]
        # null: same c_fc component vs a random OTHER alive down component of the layer
        dn_alive = np.array(list(kd))
        for i in both:
            j = rng.choice(dn_alive[dn_alive != i])
            t["r_null"][i] = float(R[kf[i], kd[j]])
        T[l] = t
    return T


def table(T):
    rows = []
    for l, t in T.items():
        both = t["alive_fc"] & t["alive_dn"]
        r, c, ff, fd = t["r"][both], np.abs(t["cos"][both]), t["f_fc"][both], t["f_dn"][both]
        dead = ~t["alive_fc"] & ~t["alive_dn"]
        same = (t["best_j"] == np.arange(D))
        rows.append(dict(
            layer=l, n_both=int(both.sum()), n_fc=int(t["alive_fc"].sum()), n_dn=int(t["alive_dn"].sum()),
            r_median=float(np.nanmedian(r)), r_gt09=float(np.nanmean(r > 0.9)), r_gt05=float(np.nanmean(r > 0.5)),
            r_null_median=float(np.nanmedian(t["r_null"][both])), r_null_gt05=float(np.nanmean(t["r_null"][both] > 0.5)),
            cos_median=float(np.median(c)), cos_gt05=float(np.mean(c > 0.5)), cos_gt09=float(np.mean(c > 0.9)),
            cos_dead_median=float(np.median(np.abs(t["cos"][dead]))) if dead.any() else np.nan,
            f_fc_median=float(np.median(ff)), f_dn_median=float(np.median(fd)),
            f_fc_gt05=float(np.mean(ff > 0.5)), f_dn_gt05=float(np.mean(fd > 0.5)),
            same_best=float(same[both].mean()), same_best_dead=float(same[dead].mean()) if dead.any() else np.nan,
            rho_cos_r=float(spearmanr(c, r, nan_policy="omit")[0]),
            rho_ffc_r=float(spearmanr(ff, r, nan_policy="omit")[0]),
            rho_fdn_r=float(spearmanr(fd, r, nan_policy="omit")[0]),
            n_cluster_pair=int(t["in_cluster_pair"].sum()),
            cluster_pair_cos_gt05=float(np.mean(np.abs(t["cos"])[t["in_cluster_pair"]] > 0.5)),
            cos_gt05_in_cluster=float(np.mean(t["in_cluster_pair"][both & (np.abs(t["cos"]) > 0.5)])),
            r_gt09_cos_lt02=float(np.nanmean(r[c < 0.2] > 0.9)),
            r_gt09_cos_gt05=float(np.nanmean(r[c > 0.5] > 0.9)),
        ))
    return rows


def fig_coci(T):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    bins = np.linspace(-0.2, 1, 49)
    for l, t in T.items():
        both = t["alive_fc"] & t["alive_dn"]
        r, rn = t["r"][both], t["r_null"][both]
        ax = axes[0, l]
        ax.hist(r, bins=bins, histtype="step", lw=2, color=COL["pair"],
                label=f"c_fc:i vs down:i (n={both.sum()})")
        ax.hist(rn, bins=bins, histtype="step", lw=1.5, color=COL["null"],
                label="c_fc:i vs random alive down:j")
        ax.axvline(0.9, color="k", ls=":", lw=1)
        ax.set_title(f"layer {l}: co-CI r of same-index pairs\nmedian {np.nanmedian(r):.2f}, "
                     f"r > 0.9: {np.nanmean(r > 0.9):.0%}", fontsize=10)
        ax.set_xlabel("co-CI r"); ax.set_ylabel("pairs"); ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
        ax = axes[1, l]
        c = np.abs(t["cos"][both])
        sc = ax.scatter(c, r, s=6, c=np.log10(t["mean_fc"][both]), cmap="viridis", alpha=0.7, lw=0)
        ax.set_xlabel("|cos(U_fc[i], V_down[i])| in hidden space"); ax.set_ylabel("co-CI r")
        ax.set_title(f"Spearman(|cos|, r) = {spearmanr(c, r, nan_policy='omit')[0]:.2f}", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(-0.2, 1.02); ax.grid(alpha=0.25)
        if l == 3:
            fig.colorbar(sc, ax=ax, label="log10 mean CI (c_fc)")
    fig.suptitle("F: do the two halves of an MLP neuron pair share their CI pattern?  (alive components only)")
    fig.tight_layout()
    fig.savefig(OUT / "neuron_pairs_coci.png", dpi=150)


def fig_geometry(T):
    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for l, t in T.items():
        both = t["alive_fc"] & t["alive_dn"]
        dead = ~t["alive_fc"] & ~t["alive_dn"]
        for row, (key, lab) in enumerate([("cos", "|cos(U_fc[i], V_down[i])|  (hidden space)"),
                                          ("f_fc", "diag fraction of c_fc:i write  U[i,i]^2/|U[i]|^2"),
                                          ("f_dn", "diag fraction of down:i read  V[i,i]^2/|V[i]|^2")]):
            ax = axes[row, l]
            v = np.abs(t[key])
            bins = np.linspace(0, 1, 41)
            ax.hist(v[both], bins=bins, histtype="step", lw=2, color=COL["alive"],
                    label=f"both alive ({both.sum()})", density=True)
            ax.hist(v[dead], bins=bins, histtype="step", lw=1.5, color=COL["dead"],
                    label=f"both dead ({dead.sum()})", density=True)
            ax.set_yscale("log")
            ax.set_xlabel(lab, fontsize=9); ax.set_ylabel("density")
            ax.set_title(f"layer {l}: alive median {np.median(v[both]):.2f}, dead {np.median(v[dead]):.2f}",
                         fontsize=10)
            ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)
    fig.suptitle("F: how neuron-aligned are the MLP components still?  (1 = init value; 1/3072 = isotropic)")
    fig.tight_layout()
    fig.savefig(OUT / "neuron_pairs_geometry.png", dpi=150)


def main():
    T = load_tables()
    rows = table(T)
    np.savez(CACHE / "neuron_pairs_F.npz",
             **{f"L{l}|{k}": v for l, t in T.items() for k, v in t.items()})
    (CACHE / "neuron_pairs_table.json").write_text(json.dumps(rows, indent=1))
    fig_coci(T)
    fig_geometry(T)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
