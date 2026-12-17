"""Cross-matrix CI clusters for decomposition F: render ci-clusters/F_report.md
(+ figures in hide/figures/F/) from cache/cross_ci_F.npz (cross_site_ci_modal.py).

Clustering = the project's established co-CI threshold rule
(coci-heatmaps/hide/report_clustered09.py), applied to ALL alive components
of ALL 24 matrices at once instead of per matrix:
  1. two components with co-CI r > R_EDGE (0.9) are in the same cluster
     (pairs processed in descending r, chains allowed);
  2. a component does not join a cluster if it has r <= 0 (or undefined r)
     with any existing member; two clusters merge only if every cross pair
     is > 0 (skipped joins counted).
The same rule is also run at 0.8 and 0.7 for the summary table only.

Per multi-member cluster: members (matrix, id, sample mean CI, CI>0.1 fire
count, pos-0 fire share, top activating tokens) and, for clusters with >= 3
members, a member x member co-CI heatmap in table order.  Clusters are
ordered by number of distinct matrices (desc), then size (desc).

Usage: PYTHONUTF8=1 python ci-clusters/hide/report.py   (~3 min)
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from load import load_tokenizer  # noqa: E402

NAME = "F"
RUN = "p-c45e0001"
CACHE = HERE / "cache"
FIG = HERE / "figures" / NAME
CFIG = FIG / "clusters"
OUT = HERE.parent / f"{NAME}_report.md"
RELFIG = f"hide/figures/{NAME}"
R_EDGE, R_BLOCK = 0.9, 0.0
HEAT_MIN, HEAT_MAX = 5, 100        # heatmap only for clusters in this size range
FULL_SIZE, FULL_MATS = 5, 3        # full member table if size >= FULL_SIZE or matrices >= FULL_MATS
SHORT = {"attn.q_proj": "q", "attn.k_proj": "k", "attn.v_proj": "v",
         "attn.o_proj": "o", "mlp.c_fc": "c_fc", "mlp.down_proj": "down"}

# hand-written after reading the rendered tables (numbers from the 2026-09-24 run)
HEADLINES = """
- **Similar CI patterns cross matrix boundaries far more often than they stay
  inside one.** Of the 2,020 clusters at r > 0.9, **1,925 (95%) span ≥ 2
  matrices**; there are 9,751 cross-matrix pairs with r > 0.9 against 1,352
  same-matrix pairs. Per-matrix clustering (the coci-heatmaps reports) sees
  only the small minority of the structure.
- **The dominant unit is the MLP "neuron pair": `h.<l>.mlp.c_fc:i` together
  with `h.<l>.mlp.down_proj:i`, same index, same layer.** F was initialized
  neuron-aligned, and the two halves of a neuron kept their identical CI
  pattern through training: 80% of the 2,192 c_fc↔down_proj pairs with r > 0.9
  have the same index, **1,519 of the 2,020 clusters are exactly one such
  pair**, and 1,675 clusters contain one. The attention partners (q↔k, v↔o)
  show no such effect (7–9% same-index) — attention components were re-mixed
  by training, MLP components largely were not. Pair counts fall with depth
  (L0 1,187 → L1 522 → L2 375 → L3 108 c_fc↔down pairs at r > 0.9).
- **The big clusters are whole-stack detectors of one rare trigger.** The
  largest span 13–18 of the 24 matrices and are, in order: pos-0 '\\n' (60
  comps, 18 matrices, each firing on the ~146 rows whose first token is a
  newline), pos-0 '.' (49 / 15), pos-0 '-' (20 / 15), **`<|endoftext|>` (83
  comps / 14 matrices — every layer's k/v, L0 q, L0–L1 MLPs; F does have a
  full-stack EOS component set even though the read-in cosine analysis found no
  shared EOS *read direction*)**, markdown rules '------'/'~~~'/'======' (42 /
  13), ':' (36 / 13), '######' (18 / 10), then ' there', '\\\\', '<', ' an',
  '://', ' Copyright', ' !', ' take', ' replacement', 'Table', 'Q', 'ubotu' —
  the same recurring token identities the L0-attention cluster report found in
  old/newA/newB/C.
- **Rarity makes the tallest clusters.** Two nearly binary CI series reach
  r > 0.9 only with near-identical support, which is easy when the trigger is
  rare (the pos-0 and rule clusters fire on 106–150 of 2.05M tokens) and hard
  for dense components. Clustered fraction by mean CI: ~45% below 1e-4, 26–29%
  from 1e-4 to 1e-1, and **5% of the 91 components above 0.1** — the dense
  always-on leaders (h.0 q:282, k:346, …) have no partner anywhere.
- **Where cross-matrix sharing lives:** k/v/c_fc/down_proj of all four layers
  plus L0–L1 q; the o_proj matrices of L2/L3 and L3 q_proj barely take part
  (site-pair figure) — current-token identity is what gets duplicated, and
  those matrices act on context rather than on the current token.
- **Threshold stability:** 0.8 → 0.9 changes little (2,641 → 2,020 clusters,
  no blocked joins at either); 0.7 starts chaining unrelated groups (259
  blocked joins, a 146-member cluster), so 0.9 is the right operating point
  for the chaining rule.
"""


def rule_clusters(R, edge, block=R_BLOCK):
    """Greedy threshold clustering over the full (K, K) float32 matrix R.
    Returns (list of sorted member-index arrays, blocked-join count)."""
    ii, jj = np.nonzero(np.triu(R > edge, 1))
    order = np.argsort(-R[ii, jj], kind="stable")
    of, members, nxt, blocked = {}, {}, 0, 0
    for i, j in zip(ii[order].tolist(), jj[order].tolist()):
        a, b = of.get(i), of.get(j)
        if a is None and b is None:
            members[nxt] = [i, j]
            of[i] = of[j] = nxt
            nxt += 1
        elif a == b:
            continue
        elif a is None or b is None:
            k, new = (b, i) if a is None else (a, j)
            if np.nanmin(R[new, members[k]]) > block:
                members[k].append(new)
                of[new] = k
            else:
                blocked += 1
        else:
            if np.nanmin(R[np.ix_(members[a], members[b])]) > block:
                for q in members[b]:
                    of[q] = a
                members[a] += members.pop(b)
            else:
                blocked += 1
    return [np.array(sorted(m)) for m in members.values()], blocked


def esc(t):
    return (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("|", "&#124;"))


def main():
    z = np.load(CACHE / f"cross_ci_{NAME}.npz")
    site, ids = z["site"].astype(int), z["ids"].astype(int)
    sites = [str(s) for s in z["sites"]]
    mean, fires, T = z["mean"], z["F"], int(z["T"])
    R = z["r"].astype(np.float32)
    R[~np.isfinite(R)] = np.nan
    K = len(ids)
    print(f"{NAME}: {K} alive components, {len(sites)} sites, T = {T}")
    FIG.mkdir(parents=True, exist_ok=True)
    CFIG.mkdir(parents=True, exist_ok=True)

    # ---- sanity: within-site blocks vs the per-matrix coci cache ----------
    cc = np.load(ROOT / "coci-heatmaps" / "hide" / "cache" / f"coci_{NAME}.npz")
    worst = 0.0
    for s, sname in enumerate(sites):
        m = np.nonzero(site == s)[0]
        ref = cc[f"{sname}|r"].astype(np.float32)[np.ix_(ids[m], ids[m])]
        worst = max(worst, float(np.nanmax(np.abs(R[np.ix_(m, m)] - ref))))
    print(f"max |r_cross - r_coci| over within-matrix blocks: {worst:.4f}")

    # ---- per-component annotations ----------------------------------------
    tok = load_tokenizer("pile_4l")
    tt = np.load(ROOT / "mean-ci-widget" / "hide" / "cache" / f"top_tokens_{NAME}.npz")
    pf = np.load(ROOT / "compare-decomps" / "hide" / "cache" / f"pos_fires_sink_{NAME}.npz")
    p0 = np.zeros(K)
    for s, sname in enumerate(sites):
        m = site == s
        Fp = pf[f"{sname}|Fp"][ids[m]]
        p0[m] = Fp[:, 0] / np.maximum(Fp.sum(1), 1)

    def top_tokens(x, n=6):
        s = sites[site[x]]
        tids, tci = tt[f"{s}|top_ids"][ids[x]], tt[f"{s}|top_ci"][ids[x]]
        tot = tt[f"{s}|total"][ids[x]]
        if tot <= 0:
            return "(no CI in sample)"
        out = []
        for t, c in zip(tids, tci):
            if len(out) >= n or (len(out) >= 3 and c / tot < 0.005):
                break
            out.append(f"<b>{esc(repr(tok.decode([int(t)])))}</b>"
                       f"<span style='color:#888'> {100 * c / tot:.0f}%</span>")
        return " ".join(out)

    def top1(x):
        s = sites[site[x]]
        if tt[f"{s}|total"][ids[x]] <= 0:
            return None
        return int(tt[f"{s}|top_ids"][ids[x]][0])

    def short(s):
        _, l, mod = sites[s].split(".", 2)
        return f"L{l}{SHORT[mod]}"

    def name_of(x):
        return f"{short(site[x])}:{ids[x]}"

    # ---- pair statistics: within- vs cross-matrix r distributions ---------
    same = site[:, None] == site[None, :]
    bins = np.linspace(-1, 1, 201)
    h_same, h_cross = np.zeros(200), np.zeros(200)
    for a in range(0, K, 2000):
        b = min(a + 2000, K)
        rows = R[a:b]
        upper = np.arange(K)[None, :] > np.arange(a, b)[:, None]
        v, sm = rows[upper], same[a:b][upper]
        ok = np.isfinite(v)
        h_same += np.histogram(v[ok & sm], bins)[0]
        h_cross += np.histogram(v[ok & ~sm], bins)[0]
    thr_rows = []
    for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        b = np.searchsorted(bins, t)
        thr_rows.append((t, int(h_same[b:].sum()), int(h_cross[b:].sum())))
    fig, ax = plt.subplots(figsize=(8, 4))
    c = 0.5 * (bins[1:] + bins[:-1])
    ax.step(c, h_same, where="mid", color="#2a78d6",
            label=f"same matrix ({int(h_same.sum()):,} pairs)")
    ax.step(c, h_cross, where="mid", color="#d6572a",
            label=f"different matrices ({int(h_cross.sum()):,} pairs)")
    ax.set_yscale("log")
    ax.set_xlabel("co-CI r")
    ax.set_ylabel("pair count")
    ax.axvline(R_EDGE, color="k", ls="--", lw=0.8)
    ax.set_title(f"{NAME}: co-CI r over all pairs of alive components")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "r_hist.png", dpi=150)
    plt.close(fig)

    # ---- site x site counts of pairs > R_EDGE ------------------------------
    ii, jj = np.nonzero(np.triu(R > R_EDGE, 1))
    cnt = np.zeros((24, 24), int)
    np.add.at(cnt, (site[ii], site[jj]), 1)
    cnt = cnt + np.triu(cnt, 1).T
    labels = [short(s) for s in range(24)]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(np.log10(cnt + 1), cmap="Blues")
    ax.set_xticks(range(24), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(24), labels, fontsize=8)
    for a in range(24):
        for b in range(24):
            if cnt[a, b]:
                dark = cnt[a, b] > cnt.max() ** 0.6
                ax.text(b, a, str(cnt[a, b]), ha="center", va="center",
                        fontsize=6, color="white" if dark else "black")
    for k in (6, 12, 18):
        ax.axhline(k - 0.5, color="k", lw=0.6)
        ax.axvline(k - 0.5, color="k", lw=0.6)
    ax.set_title(f"{NAME}: component pairs with co-CI r > {R_EDGE}, "
                 "by matrix pair (log color)")
    fig.colorbar(im, ax=ax, label="log10(count + 1)")
    fig.tight_layout()
    fig.savefig(FIG / "site_pairs.png", dpi=150)
    plt.close(fig)

    # ---- clusters at three thresholds --------------------------------------
    summary = []
    for edge in (0.7, 0.8, 0.9):
        cl, bl = rule_clusters(R, edge)
        nmat = [len(set(site[c])) for c in cl]
        summary.append((edge, len(cl), sum(len(c) for c in cl),
                        sum(n > 1 for n in nmat),
                        sum(len(c) for c, n in zip(cl, nmat) if n > 1),
                        max(len(c) for c in cl), max(nmat), bl))
        if edge == R_EDGE:
            clusters, blocked = cl, bl
    print("summary (edge, clusters, comps, cross-matrix clusters, their comps, "
          "largest, max matrices, blocked):")
    for s in summary:
        print("  ", s)

    clusters.sort(key=lambda c: (-len(set(site[c])), -len(c), -mean[c].mean()))
    n_multi = [len(set(site[c])) for c in clusters]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    mx = max(len(c) for c in clusters)
    axes[0].hist([len(c) for c in clusters], bins=np.arange(1.5, mx + 1.5), color="#2a78d6")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("cluster size")
    axes[0].set_ylabel("clusters")
    axes[1].hist(n_multi, bins=np.arange(0.5, max(n_multi) + 1.5), color="#d6572a")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("distinct matrices in cluster")
    fig.suptitle(f"{NAME}: co-CI > {R_EDGE} clusters ({len(clusters)} with >= 2 members)")
    fig.tight_layout()
    fig.savefig(FIG / "cluster_sizes.png", dpi=150)
    plt.close(fig)

    # ---- per-cluster tables + heatmaps -------------------------------------
    def cluster_fig(no, order):
        n = len(order)
        M = R[np.ix_(order, order)]
        cell = 0.3
        fig, ax = plt.subplots(figsize=(n * cell + 2.4, n * cell + 1.6))
        cm = plt.get_cmap("RdBu_r").copy()
        cm.set_bad("#dddddd")
        im = ax.imshow(M, cmap=cm, vmin=-1, vmax=1)
        lab = [name_of(x) for x in order]
        ax.set_xticks(range(n), lab, rotation=90, fontsize=7)
        ax.set_yticks(range(n), lab, fontsize=7)
        b = 0
        for s in dict.fromkeys(site[order]):
            if b:
                ax.axhline(b - 0.5, color="k", lw=0.5)
                ax.axvline(b - 0.5, color="k", lw=0.5)
            b += sum(1 for x in order if site[x] == s)
        ax.set_title(f"cluster {no}: co-CI r", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        fig.tight_layout()
        fig.savefig(CFIG / f"cluster_{no}.png", dpi=150)
        plt.close(fig)
        return f"{RELFIG}/clusters/cluster_{no}.png"

    TD = "padding:2px 8px;border-bottom:1px solid #ddd;"
    HEADS = ("matrix", "comp", "mean CI", "fires", "pos-0 share",
             "top activating tokens (share of CI)")

    def table(order):
        rows = ["<table style='border-collapse:collapse;font-size:90%'>",
                "<tr>" + "".join(f"<th style='{TD}text-align:left'>{h}</th>"
                                 for h in HEADS) + "</tr>"]
        last = None
        for x in order:
            s = site[x]
            mat = sites[s] if s != last else ""
            last = s
            rows.append("<tr>"
                        f"<td style='{TD}'><b>{mat}</b></td>"
                        f"<td style='{TD}'>{ids[x]}</td>"
                        f"<td style='{TD}'>{mean[x]:.2e}</td>"
                        f"<td style='{TD}'>{int(fires[x]):,}</td>"
                        f"<td style='{TD}'>{100 * p0[x]:.0f}%</td>"
                        f"<td style='{TD}'>{top_tokens(x)}</td></tr>")
        rows.append("</table>")
        return "\n".join(rows)

    def cluster_order(c):
        # members by site order, then descending mean CI within a site
        return sorted(c, key=lambda x: (site[x], -mean[x]))

    def cluster_class(c):
        if np.mean(p0[c] > 0.5) > 0.5:
            return "pos-0"
        t = Counter(t for t in (top1(x) for x in c) if t is not None)
        if t and t.most_common(1)[0][1] >= 0.5 * len(c):
            return "token " + esc(repr(tok.decode([t.most_common(1)[0][0]])))
        return "mixed"

    # ---- report -------------------------------------------------------------
    n_cross = sum(n > 1 for n in n_multi)
    cls_of = [cluster_class(c) for c in clusters]
    label_cnt = Counter(cl for cl, nm in zip(cls_of, n_multi) if nm > 1)
    in_cl = np.zeros(K, bool)
    for c in clusters:
        in_cl[c] = True
    edges = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.01]
    same_idx = []
    for ma, mb in (("mlp.c_fc", "mlp.down_proj"), ("attn.v_proj", "attn.o_proj"),
                   ("attn.q_proj", "attn.k_proj")):
        n_pairs = n_same = 0
        for l in range(4):
            sa, sb = sites.index(f"h.{l}.{ma}"), sites.index(f"h.{l}.{mb}")
            m = ((site[ii] == sa) & (site[jj] == sb)) | ((site[ii] == sb) & (site[jj] == sa))
            n_pairs += int(m.sum())
            n_same += int((ids[ii[m]] == ids[jj[m]]).sum())
        same_idx.append((ma, mb, n_pairs, n_same))

    def neuron_pairs(c):
        """Set of (layer, id) with BOTH c_fc:id and down_proj:id in cluster c."""
        have = {(sites[site[x]].split(".")[1], ids[x], sites[site[x]].split(".", 2)[2])
                for x in c}
        return {(l, i) for l, i, k in have
                if k == "mlp.c_fc" and (l, i, "mlp.down_proj") in have}

    n_pair_only = sum(1 for c in clusters if len(c) == 2 and neuron_pairs(c))
    n_with_pair = sum(1 for c in clusters if neuron_pairs(c))
    ci_rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mean >= lo) & (mean < hi)
        ci_rows.append((lo, hi, int(m.sum()), int(in_cl[m].sum())))
    k_cross = sum(len(c) for c, n in zip(clusters, n_multi) if n > 1)
    L = [
        f"# Decomposition {NAME} ({RUN}): clusters of components with similar "
        "causal-importance patterns, across all 24 matrices\n",
        "**Data.** Per-token causal importance (CI = clip(preactivation, 0, 1), "
        "continuous) of every alive component of every decomposed matrix of F "
        f"(alive = sample mean CI > 1e-6: **{K:,}** components), over the same "
        f"{T:,} tokens (4,000 cached Pile rows) used by every other F analysis; "
        "forward = F's training-time fitted RoPE. Similarity of two components = "
        "Pearson r between their per-token CI series (co-CI r), computed for "
        "**every** pair, same or different matrix (`hide/cross_site_ci_modal.py` "
        "→ `hide/cache/cross_ci_F.npz`; the within-matrix blocks reproduce "
        f"`coci_F.npz` to {worst:.3f}).\n",
        "**Clustering** = the project's threshold rule, run once over all "
        f"{K:,} components instead of per matrix: (1) two components with "
        f"r > {R_EDGE} are in the same cluster (pairs in descending r, chains "
        "allowed); (2) a component does not join a cluster if it has r ≤ 0 (or "
        "undefined r) with any member, and two clusters merge only if every "
        f"cross pair is > 0 ({blocked} joins blocked at {R_EDGE}). Dead "
        "components excluded (standing rule). Clusters are ordered by the number "
        "of distinct matrices they span, then by size.\n",
        "## Headlines\n",
        HEADLINES,
        "## Pair statistics\n",
        f"![r histogram]({RELFIG}/r_hist.png)\n",
        "Pairs above threshold, same-matrix vs cross-matrix (of "
        f"{int(h_same.sum()):,} same-matrix and {int(h_cross.sum()):,} "
        "cross-matrix pairs):\n",
        "| r > | same matrix | different matrices |", "|---|---|---|",
    ]
    L += [f"| {t} | {a:,} | {b:,} |" for t, a, b in thr_rows]
    L += ["", f"Component pairs with r > {R_EDGE} by matrix pair (diagonal = "
          "within-matrix):\n",
          f"![site pairs]({RELFIG}/site_pairs.png)\n",
          "**Same-index pairs.** F was initialized neuron-aligned, so component i of "
          "`mlp.c_fc` and component i of `mlp.down_proj` (and of `attn.v_proj`/`attn.o_proj`, "
          "`attn.q_proj`/`attn.k_proj`) started as the two halves of one neuron/head "
          "dimension. Share of the r > "
          f"{R_EDGE} cross-matrix pairs between such partner matrices (same layer) whose "
          "two components carry the **same index**:\n",
          "| partner matrices | pairs r > 0.9 | same index | fraction |", "|---|---|---|---|"]
    L += [f"| {a} ↔ {b} | {n:,} | {k:,} | {k / max(n, 1):.0%} |" for a, b, n, k in same_idx]
    L += ["", f"Of the {len(clusters)} clusters at r > {R_EDGE}, **{n_pair_only} are exactly one "
          "such same-index c_fc/down_proj neuron pair** (size 2, same layer) and "
          f"{n_with_pair} contain at least one.\n",
          "Which components end up in a cluster, by sample mean CI:\n",
          "| mean CI in | components | in a cluster (≥ 2) | fraction |", "|---|---|---|---|"]
    L += [f"| [{lo:.0e}, {hi:.0e}) | {n:,} | {k:,} | {k / max(n, 1):.0%} |"
          for lo, hi, n, k in ci_rows]
    L += ["", "## Cluster labels\n",
          "Most common classes among the cross-matrix clusters (class = pos-0 / shared "
          "top token / mixed, as defined in the cross-matrix section):\n",
          "| class | clusters |", "|---|---|"]
    L += [f"| {lab} | {n} |" for lab, n in label_cnt.most_common(40)]
    L += ["",
          "## Clusters at three thresholds\n",
          "| r edge | clusters (≥ 2) | components | cross-matrix clusters | "
          "their components | largest cluster | most matrices in one cluster | "
          "blocked joins |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {e} | {n} | {k} | {nx} | {kx} | {lg} | {mm} | {bl} |"
          for e, n, k, nx, kx, lg, mm, bl in summary]
    L += ["", f"![cluster sizes]({RELFIG}/cluster_sizes.png)\n",
          f"## Cross-matrix clusters (r > {R_EDGE})\n",
          f"{n_cross} clusters span ≥ 2 matrices ({k_cross} components). "
          "Columns: sample mean CI; CI>0.1 fire count over the 2.05M tokens; "
          "share of those fires at position 0; top input tokens by share of the "
          "component's summed CI. Class (heading) = pos-0 if most members fire "
          "mostly at position 0, else the shared top token if ≥ half the members "
          "agree, else mixed.\n"]
    compact = []
    for no, (c, nm, cls) in enumerate(zip(clusters, n_multi, cls_of), 1):
        if nm < 2:
            break
        if len(c) < FULL_SIZE and nm < FULL_MATS:
            compact.append((no, c, nm, cls))
            continue
        order = cluster_order(c)
        L.append(f"### Cluster {no}: {len(c)} components, {nm} matrices — {cls}\n")
        L.append(table(order) + "\n")
        if HEAT_MIN <= len(c) <= HEAT_MAX:
            L.append(f"![cluster {no}]({cluster_fig(no, order)})\n")
        elif len(c) > HEAT_MAX:
            L.append(f"(heatmap skipped: {len(c)} > {HEAT_MAX} members)\n")
        L.append("<hr>\n")
    L += [f"### Smaller cross-matrix clusters (< {FULL_SIZE} members and < {FULL_MATS} matrices)\n",
          f"{len(compact)} clusters, one row each (members as L<layer><matrix>:id, by descending mean CI):\n",
          "| # | size | matrices | members | class | mean CI (avg) |", "|---|---|---|---|---|---|"]
    for no, c, nm, cls in compact:
        mem = " ".join(name_of(x) for x in sorted(c, key=lambda x: -mean[x]))
        L.append(f"| {no} | {len(c)} | {nm} | {mem} | {cls} | {mean[c].mean():.1e} |")
    L += ["", f"## Single-matrix clusters (r > {R_EDGE})\n",
          f"{sum(n == 1 for n in n_multi)} clusters stay inside one matrix. "
          "Compact list (members by descending mean CI):\n",
          "| matrix | size | members | class | mean CI (cluster avg) |",
          "|---|---|---|---|---|"]
    for c, nm, cls in zip(clusters, n_multi, cls_of):
        if nm > 1:
            continue
        mem = " ".join(str(ids[x]) for x in sorted(c, key=lambda x: -mean[x]))
        L.append(f"| {sites[site[c[0]]]} | {len(c)} | {mem} | {cls} "
                 f"| {mean[c].mean():.1e} |")
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT}; cross-matrix cluster labels: {label_cnt.most_common(12)}")
    np.savez_compressed(CACHE / f"clusters_{NAME}.npz",
                        members=np.array([np.array(c) for c in clusters], dtype=object),
                        n_matrices=np.array(n_multi))


if __name__ == "__main__":
    main()
