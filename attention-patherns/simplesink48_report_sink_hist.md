# Per-query sink mass, all layers — simplesink48 (2-layer SimpleStories sink model)

**Model:** simplesink48 (2-layer SimpleStories sink model) = `t-simplesink48`, loaded with `load.load_sink(48)` (corrected/learned
RoPE — see `sink-models/rope_report.md` resp. `own-pretrain/README.md`).

**Data / method:** 1,000 rows of 512 tokens packed training-style from the 6,000 cached SimpleStories (story + `[EOS]` concatenated, chunked to 512 — document boundaries mid-row exactly as in training). The full forward
is run and each block's attention input $\mathrm{rms}_1(x)$ is captured with a pre-hook;
per-head attention incl. the GPT-OSS sink slot is then recomputed per layer exactly as in
`sink45_report_h0.md` (per-head logits $\ell_{ij} = q_i\cdot k_j/\sqrt{128}$ competing
with the learned scalar $s_h$):

$$A_{i,\mathrm{sink}} = \frac{e^{s_h}}{e^{s_h} + \sum_{j'\le i} e^{\ell_{ij'}}} .$$

Each figure is the layer's equivalent of `l0_sink_mass_query_hist.png` from the layer-0
reports: the distribution of $A_{i,\mathrm{sink}}$ over all individual queries at
positions ≥ 64 (bin width 0.01, log y, shared y scale; dashed line = mean). Subplots are
ordered by **ascending mean sink mass** (most content-attending head first); titles keep
the true head index.
Compute: `hide/sink_hist_layers.py 48` → `hide/cache/sink_hist_layers_simplesink48.npz`;
figures/report: `hide/report_sink_hist.py simplesink48`.

**Mean sink mass** (queries at positions ≥ 64):

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.294 | 0.206 | 0.282 | 0.331 | 0.496 | 0.450 | 0.343 |
| 1 | 0.301 | 0.249 | 0.196 | 0.211 | 0.405 | 0.431 | 0.299 |

**Learned sink logits $s_h$:**

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.09 | 1.48 | 1.43 | 1.51 | 1.53 | 1.42 | 1.58 |
| 1 | 1.26 | 1.26 | 1.16 | 2.16 | 0.83 | 0.71 | 1.23 |

## Layer 0

![layer 0 sink mass histograms](simplesink48-figs/sink_mass_query_hist_L0.png)

## Layer 1

![layer 1 sink mass histograms](simplesink48-figs/sink_mass_query_hist_L1.png)
