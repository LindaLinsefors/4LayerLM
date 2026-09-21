# Per-query sink mass, all layers — sink seed 46

**Model:** sink seed 46 = `t-75f6c439`, loaded with `load.load_sink(46)` (corrected/learned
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
Compute: `hide/sink_hist_layers.py 46` → `hide/cache/sink_hist_layers_sink46.npz`;
figures/report: `hide/report_sink_hist.py sink46`.

**Mean sink mass** (queries at positions ≥ 64):

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.664 | 0.893 | 0.871 | 0.857 | 0.876 | 0.074 | 0.706 |
| 1 | 0.420 | 0.249 | 0.602 | 0.675 | 0.173 | 0.336 | 0.409 |
| 2 | 0.389 | 0.417 | 0.341 | 0.585 | 0.397 | 0.222 | 0.392 |
| 3 | 0.485 | 0.298 | 0.232 | 0.496 | 0.398 | 0.397 | 0.384 |

**Learned sink logits $s_h$:**

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.19 | 2.32 | 2.23 | 2.66 | 3.00 | 2.07 | 2.58 |
| 1 | 0.83 | 0.62 | 0.20 | 0.54 | 0.73 | 0.59 | 0.59 |
| 2 | 0.62 | 1.76 | 1.26 | 2.95 | 0.79 | 1.00 | 1.40 |
| 3 | 0.82 | 1.23 | 1.29 | 0.57 | 2.38 | 1.64 | 1.32 |

## Layer 0

![layer 0 sink mass histograms](sink-seed-46-figs/sink_mass_query_hist_L0.png)

## Layer 1

![layer 1 sink mass histograms](sink-seed-46-figs/sink_mass_query_hist_L1.png)

## Layer 2

![layer 2 sink mass histograms](sink-seed-46-figs/sink_mass_query_hist_L2.png)

## Layer 3

![layer 3 sink mass histograms](sink-seed-46-figs/sink_mass_query_hist_L3.png)
