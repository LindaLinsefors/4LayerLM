"""Render the all-layer per-query sink-mass histogram reports.

For each model (sink45, sink46, freqtest47; or a subset via argv), reads
hide/cache/sink_hist_layers_<name>.npz (built by sink_hist_layers.py) and
writes, one level up:
  <figdir>/sink_mass_query_hist_L<l>.png   (l = 0..3; the all-layer equivalent
                                            of l0_sink_mass_query_hist.png)
  <name>_report_sink_hist.md
Subplots within each figure are ordered by ASCENDING mean sink mass (most
content-attending head first); panel titles keep the true head index.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE.parent

PILE_DATA = "the first 1,000 cached Pile rows, 512-token context"
SIMPLE_DATA = ("1,000 rows of 512 tokens packed training-style from the 6,000 cached "
               "SimpleStories (story + `[EOS]` concatenated, chunked to 512 — document "
               "boundaries mid-row exactly as in training)")
MODELS = {
    "sink45": ("sink seed 45", "t-87f91319", "sink-seed-45-figs", PILE_DATA),
    "sink46": ("sink seed 46", "t-75f6c439", "sink-seed-46-figs", PILE_DATA),
    "freqtest47": ("freqtest47", "t-freqtest47", "freqtest47-figs", PILE_DATA),
    "simplesink48": ("simplesink48 (2-layer SimpleStories sink model)",
                     "t-simplesink48", "simplesink48-figs", SIMPLE_DATA),
}
# fixed head <-> color mapping (Okabe-Ito, CVD-safe), same as the other figures
COLORS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]

names = sys.argv[1:] or list(MODELS)

for name in names:
    title, run, figdir, data_desc = MODELS[name]
    FIGS = OUT / figdir
    FIGS.mkdir(exist_ok=True)
    D = np.load(HERE / "cache" / f"sink_hist_layers_{name}.npz")
    sink_hist = D["sink_hist"]          # (n_layer, 6, 100)
    sink_mean = D["sink_mean"]          # (n_layer, 6)
    sink_logits = D["sink_logits"]      # (n_layer, 6)
    n_rows = int(D["n_rows"])
    nl, nh, n_bins = sink_hist.shape
    edges = np.linspace(0, 1, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    for l in range(nl):
        frac = sink_hist[l] / sink_hist[l].sum(1, keepdims=True)
        order = np.argsort(sink_mean[l])          # least -> highest sink mass
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True, sharey=True)
        for ax, h in zip(axes.flat, order):
            ax.bar(centers, frac[h], width=1 / n_bins, color=COLORS[h])
            ax.axvline(sink_mean[l, h], color="k", lw=1, ls="--")
            ax.set_yscale("log")
            ax.set_title(f"head {h}  (mean {sink_mean[l, h]:.2f})", color=COLORS[h])
        for ax in axes[1]:
            ax.set_xlabel("sink mass $A_{i,\\mathrm{sink}}$ of the query")
        axes[0, 0].set_ylabel("fraction of queries")
        axes[1, 0].set_ylabel("fraction of queries")
        rows_word = "Pile rows" if name != "simplesink48" else "packed story rows"
        fig.suptitle(f"{title}, layer {l}: per-query sink mass distribution, "
                     f"queries at positions $\\geq$ 64 ({n_rows} {rows_word}, log y; "
                     "dashed: mean; heads ordered by ascending sink mass)")
        fig.tight_layout()
        fig.savefig(FIGS / f"sink_mass_query_hist_L{l}.png", bbox_inches="tight")
        plt.close(fig)

    mean_rows = "\n".join(
        f"| {l} | " + " | ".join(f"{sink_mean[l, h]:.3f}" for h in range(nh))
        + f" | {sink_mean[l].mean():.3f} |" for l in range(nl))
    logit_rows = "\n".join(
        f"| {l} | " + " | ".join(f"{sink_logits[l, h]:.2f}" for h in range(nh))
        + f" | {sink_logits[l].mean():.2f} |" for l in range(nl))
    fig_md = "\n\n".join(
        f"## Layer {l}\n\n![layer {l} sink mass histograms]({figdir}/sink_mass_query_hist_L{l}.png)"
        for l in range(nl))

    report = f"""# Per-query sink mass, all layers — {title}

**Model:** {title} = `{run}`, loaded with `load.load_sink({name[-2:]})` (corrected/learned
RoPE — see `sink-models/rope_report.md` resp. `own-pretrain/README.md`).

**Data / method:** {data_desc}. The full forward
is run and each block's attention input $\\mathrm{{rms}}_1(x)$ is captured with a pre-hook;
per-head attention incl. the GPT-OSS sink slot is then recomputed per layer exactly as in
`sink45_report_h0.md` (per-head logits $\\ell_{{ij}} = q_i\\cdot k_j/\\sqrt{{128}}$ competing
with the learned scalar $s_h$):

$$A_{{i,\\mathrm{{sink}}}} = \\frac{{e^{{s_h}}}}{{e^{{s_h}} + \\sum_{{j'\\le i}} e^{{\\ell_{{ij'}}}}}} .$$

Each figure is the layer's equivalent of `l0_sink_mass_query_hist.png` from the layer-0
reports: the distribution of $A_{{i,\\mathrm{{sink}}}}$ over all individual queries at
positions ≥ 64 (bin width 0.01, log y, shared y scale; dashed line = mean). Subplots are
ordered by **ascending mean sink mass** (most content-attending head first); titles keep
the true head index.
Compute: `hide/sink_hist_layers.py {name[-2:]}` → `hide/cache/sink_hist_layers_{name}.npz`;
figures/report: `hide/report_sink_hist.py {name}`.

**Mean sink mass** (queries at positions ≥ 64):

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
{mean_rows}

**Learned sink logits $s_h$:**

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
{logit_rows}

{fig_md}
"""
    (OUT / f"{name}_report_sink_hist.md").write_text(report, encoding="utf-8")
    print(f"wrote {name}_report_sink_hist.md + {nl} figures in {figdir}/")
