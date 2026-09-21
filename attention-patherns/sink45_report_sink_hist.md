# Per-query sink mass, all layers — sink seed 45

**Model:** sink seed 45 = `t-87f91319`, loaded with `load.load_sink(45)` (corrected/learned
RoPE — see `sink-models/rope_report.md` resp. `own-pretrain/README.md`).

**Data / method:** the first 1000 cached Pile rows, 512-token context. The full forward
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
Compute: `hide/sink_hist_layers.py 45` → `hide/cache/sink_hist_layers_sink45.npz`;
figures/report: `hide/report_sink_hist.py sink45`.

**Mean sink mass** (queries at positions ≥ 64):

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.907 | 0.089 | 0.885 | 0.558 | 0.752 | 0.878 | 0.678 |
| 1 | 0.520 | 0.219 | 0.598 | 0.350 | 0.334 | 0.215 | 0.373 |
| 2 | 0.259 | 0.303 | 0.452 | 0.368 | 0.626 | 0.354 | 0.394 |
| 3 | 0.472 | 0.314 | 0.401 | 0.475 | 0.266 | 0.511 | 0.407 |

**Learned sink logits $s_h$:**

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.82 | 2.13 | 2.63 | 1.91 | 3.26 | 2.64 | 2.57 |
| 1 | 0.21 | 0.92 | 0.62 | 0.93 | 0.62 | 0.82 | 0.69 |
| 2 | 1.00 | 1.69 | 1.03 | 0.75 | 1.58 | 0.94 | 1.16 |
| 3 | 0.76 | 1.54 | 1.36 | 2.16 | 1.49 | 0.76 | 1.34 |

## Layer 0

![layer 0 sink mass histograms](sink-seed-45-figs/sink_mass_query_hist_L0.png)

## Layer 1

![layer 1 sink mass histograms](sink-seed-45-figs/sink_mass_query_hist_L1.png)

## Layer 2

![layer 2 sink mass histograms](sink-seed-45-figs/sink_mass_query_hist_L2.png)

## Layer 3

![layer 3 sink mass histograms](sink-seed-45-figs/sink_mass_query_hist_L3.png)
