"""Plots for pair_ci_act_modal.py's caches (cache/pair_ci_act_F_L<l>.npz):
is the CI of an MLP component correlated with the activation of the neuron
it was initialized on?

Per unit i (alive components only): Pearson r between the post-GELU neuron
activation a_i and CI of c_fc:i / down_proj:i, Pearson between the c_fc
component's own input activation s_i = x.V and its CI, and conditional
mean-CI curves E[CI | a_i / max a_i] from the 2-D histograms.

Writes ci-clusters/pair_ci_vs_act.png, pair_ci_vs_act_examples.png and
cache/pair_ci_act_table.json.   Usage: python ci-clusters/hide/pair_ci_act_plot.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
OUT = HERE.parent
C_FC, C_DN, C_S = "#0072B2", "#D55E00", "#009E73"


def pearson(S, n, x, x2, y, y2, xy):
    """Pearson r from sums; S rows indexed by stat name."""
    mx, my = S[x] / n, S[y] / n
    cov = S[xy] / n - mx * my
    vx, vy = S[x2] / n - mx ** 2, S[y2] / n - my ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.sqrt(vx * vy)


def load():
    P = np.load(CACHE / "neuron_pairs_F.npz")
    L = {}
    for l in range(4):
        z = np.load(CACHE / f"pair_ci_act_F_L{l}.npz")
        names = [str(s) for s in z["stat_names"]]
        S = {k: z["S"][i] for i, k in enumerate(names)}
        n = int(z["T"])
        d = dict(
            r_a_fc=pearson(S, n, "a", "a2", "cf", "cf2", "a_cf"),
            r_a_dn=pearson(S, n, "a", "a2", "cd", "cd2", "a_cd"),
            r_s_fc=pearson(S, n, "s", "s2", "cf", "cf2", "s_cf"),
            r_fc_dn=pearson(S, n, "cf", "cf2", "cd", "cd2", "cf_cd"),
            H_fc=z["H_fc"], H_dn=z["H_dn"], H_s=z["H_s"],
            a_edges=z["a_edges"], s_edges=z["s_edges"], amax=z["amax"], smax=z["smax"], T=n,
            alive_fc=P[f"L{l}|alive_fc"], alive_dn=P[f"L{l}|alive_dn"],
            mean_fc=P[f"L{l}|mean_fc"], mean_dn=P[f"L{l}|mean_dn"],
            cos=P[f"L{l}|cos"], r_pair=P[f"L{l}|r"],
        )
        L[l] = d
    return L


def cond_mean(H, edges_ci=np.linspace(0, 1, 21)):
    """E[CI | activation bin] per unit from a (D, NA, NC) histogram; nan where the bin is empty."""
    mid = 0.5 * (edges_ci[:-1] + edges_ci[1:])
    cnt = H.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (H * mid).sum(-1) / cnt, cnt


def fig_main(L):
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    bins = np.linspace(-0.4, 1, 57)
    for l, d in L.items():
        af, ad = d["alive_fc"], d["alive_dn"]
        ax = axes[0, l]
        ax.hist(d["r_a_fc"][af], bins=bins, histtype="step", lw=2, color=C_FC,
                label=f"CI(c_fc:i) vs a_i  (n={af.sum()}, median {np.nanmedian(d['r_a_fc'][af]):.2f})")
        ax.hist(d["r_a_dn"][ad], bins=bins, histtype="step", lw=2, color=C_DN,
                label=f"CI(down:i) vs a_i  (n={ad.sum()}, median {np.nanmedian(d['r_a_dn'][ad]):.2f})")
        ax.hist(d["r_s_fc"][af], bins=bins, histtype="step", lw=1.5, color=C_S, ls="--",
                label=f"CI(c_fc:i) vs own input act s_i  (median {np.nanmedian(d['r_s_fc'][af]):.2f})")
        ax.set_title(f"layer {l}: Pearson r(CI, neuron activation), alive components", fontsize=10)
        ax.set_xlabel("Pearson r"); ax.set_ylabel("components"); ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=0.25)

        ax = axes[1, l]
        am = 0.5 * (d["a_edges"][:-1] + d["a_edges"][1:])
        both = af & ad
        c = np.abs(d["cos"])
        for H, col, lab in ((d["H_fc"], C_FC, "c_fc:i"), (d["H_dn"], C_DN, "down:i")):
            m, cnt = cond_mean(H)
            for sel, ls, gl in ((both & (c > 0.5), "-", "|cos| > 0.5"), (both & (c < 0.2), "--", "|cos| < 0.2")):
                q = np.nanpercentile(m[sel], [25, 50, 75], axis=0)
                ok = np.isfinite(q[1])
                ax.plot(am[ok], q[1][ok], color=col, lw=2, ls=ls, label=f"{lab}, pair {gl} (n={sel.sum()})")
                if ls == "-":
                    ax.fill_between(am[ok], q[0][ok], q[2][ok], color=col, alpha=0.15, lw=0)
        ax.set_xlabel("neuron activation a_i / max a_i"); ax.set_ylabel("E[CI | a_i]  (median over units)")
        ax.set_title("E[CI | a_i] by pair alignment |cos(U_fc[i], V_down[i])|", fontsize=10)
        ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)

        ax = axes[2, l]
        sm = 0.5 * (d["s_edges"][:-1] + d["s_edges"][1:])
        m, cnt = cond_mean(d["H_s"])
        m = m[af]
        q = np.nanpercentile(m, [25, 50, 75], axis=0)
        ok = np.isfinite(q[1])
        ax.plot(sm[ok], q[1][ok], color=C_FC, lw=2, label="median over alive c_fc units")
        ax.fill_between(sm[ok], q[0][ok], q[2][ok], color=C_FC, alpha=0.2, lw=0)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("c_fc:i input activation s_i = x.V / max |s_i|   (pre-activation-like)")
        ax.set_ylabel("E[CI(c_fc:i) | s_i]")
        ax.set_title("CI of c_fc:i vs its own signed input activation", fontsize=10)
        ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)
    fig.suptitle("F: causal importance of MLP components vs activation of the neuron they were initialized on"
                 "  (2.05M Pile tokens)")
    fig.tight_layout()
    fig.savefig(OUT / "pair_ci_vs_act.png", dpi=150)


def fig_examples(L, n_ex=5):
    fig, axes = plt.subplots(4 * 2, n_ex, figsize=(3.2 * n_ex, 4 * 5.6))
    for l, d in L.items():
        both = d["alive_fc"] & d["alive_dn"]
        # spread: top by mean CI, plus a few random alive units
        top = np.argsort(-np.where(both, d["mean_fc"], -1))[:n_ex - 2]
        rng = np.random.default_rng(l)
        rest = rng.choice(np.setdiff1d(np.nonzero(both)[0], top), 2, replace=False)
        units = np.concatenate([top, rest])
        for k, u in enumerate(units):
            for row, (H, lab) in enumerate(((d["H_fc"], "c_fc"), (d["H_dn"], "down"))):
                ax = axes[2 * l + row, k]
                h = H[u].T.astype(float)  # (NC, NA)
                ax.imshow(h, origin="lower", aspect="auto", norm=LogNorm(vmin=1, vmax=max(h.max(), 2)),
                          extent=[d["a_edges"][0], d["a_edges"][-1], 0, 1], cmap="Blues")
                r = d["r_a_fc"][u] if row == 0 else d["r_a_dn"][u]
                mci = d["mean_fc"][u] if row == 0 else d["mean_dn"][u]
                ax.set_title(f"L{l} {lab}:{u}  mean CI {mci:.2g}\n"
                             f"r(CI, a) = {r:.2f}, |cos| pair {abs(d['cos'][u]):.2f}, co-CI {d['r_pair'][u]:.2f}",
                             fontsize=8)
                ax.set_xlabel("a_i / max a_i", fontsize=8); ax.set_ylabel(f"CI({lab}:{u})", fontsize=8)
                ax.tick_params(labelsize=7)
    fig.suptitle("F: joint distribution of neuron activation and component CI, example units\n"
                 "(per layer: 3 highest-mean-CI both-alive units + 2 random; log colour = token count)")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT / "pair_ci_vs_act_examples.png", dpi=130)


def main():
    L = load()
    rows = []
    for l, d in L.items():
        af, ad, both = d["alive_fc"], d["alive_dn"], d["alive_fc"] & d["alive_dn"]
        # cross-check of the pair co-CI against cross_ci_F.npz
        chk = np.nanmax(np.abs(d["r_fc_dn"][both] - d["r_pair"][both]))
        m_fc, _ = cond_mean(d["H_fc"]); m_dn, _ = cond_mean(d["H_dn"])
        # CI at low vs high activation (bottom 3 bins above 0 vs top 3 bins)
        lo = np.nanmean(m_fc[:, 5:8], 1); hi = np.nanmean(m_fc[:, -3:], 1)
        lo_d = np.nanmean(m_dn[:, 5:8], 1); hi_d = np.nanmean(m_dn[:, -3:], 1)
        rows.append(dict(
            layer=l, n_fc=int(af.sum()), n_dn=int(ad.sum()), coci_crosscheck_maxdiff=float(chk),
            r_a_fc_median=float(np.nanmedian(d["r_a_fc"][af])), r_a_fc_gt05=float(np.nanmean(d["r_a_fc"][af] > 0.5)),
            r_a_fc_lt0=float(np.nanmean(d["r_a_fc"][af] < 0)),
            r_a_dn_median=float(np.nanmedian(d["r_a_dn"][ad])), r_a_dn_gt05=float(np.nanmean(d["r_a_dn"][ad] > 0.5)),
            r_a_dn_lt0=float(np.nanmean(d["r_a_dn"][ad] < 0)),
            r_s_fc_median=float(np.nanmedian(d["r_s_fc"][af])),
            ci_fc_low_act_median=float(np.nanmedian(lo[af])), ci_fc_high_act_median=float(np.nanmedian(hi[af])),
            ci_dn_low_act_median=float(np.nanmedian(lo_d[ad])), ci_dn_high_act_median=float(np.nanmedian(hi_d[ad])),
            frac_fc_high_gt_low=float(np.nanmean(hi[af] > lo[af])), frac_dn_high_gt_low=float(np.nanmean(hi_d[ad] > lo_d[ad])),
            rho_cos_vs_r_a_fc=float(spearmanr(np.abs(d["cos"][both]), d["r_a_fc"][both], nan_policy="omit")[0]),
            rho_cos_vs_r_a_dn=float(spearmanr(np.abs(d["cos"][both]), d["r_a_dn"][both], nan_policy="omit")[0]),
            rho_meanci_vs_r_a_fc=float(spearmanr(np.log10(d["mean_fc"][af]), d["r_a_fc"][af], nan_policy="omit")[0]),
            r_a_fc_median_aligned=float(np.nanmedian(d["r_a_fc"][both & (np.abs(d["cos"]) > 0.5)])),
            r_a_fc_median_unaligned=float(np.nanmedian(d["r_a_fc"][both & (np.abs(d["cos"]) < 0.2)])),
            ci_fc_high_act_aligned=float(np.nanmedian(hi[both & (np.abs(d["cos"]) > 0.5)])),
            ci_fc_high_act_unaligned=float(np.nanmedian(hi[both & (np.abs(d["cos"]) < 0.2)])),
            r_s_fc_gt05=float(np.nanmean(d["r_s_fc"][af] > 0.5)),
        ))
        print(json.dumps(rows[-1]))
    (CACHE / "pair_ci_act_table.json").write_text(json.dumps(rows, indent=1))
    fig_main(L)
    fig_examples(L)


if __name__ == "__main__":
    main()
