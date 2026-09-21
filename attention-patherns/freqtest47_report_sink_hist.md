# Per-query sink mass, all layers — freqtest47

**Model:** freqtest47 = `t-freqtest47`, loaded with `load.load_sink(47)` (corrected/learned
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
Compute: `hide/sink_hist_layers.py 47` → `hide/cache/sink_hist_layers_freqtest47.npz`;
figures/report: `hide/report_sink_hist.py freqtest47`.

**Mean sink mass** (queries at positions ≥ 64):

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.878 | 0.845 | 0.870 | 0.095 | 0.891 | 0.716 | 0.716 |
| 1 | 0.375 | 0.623 | 0.173 | 0.264 | 0.454 | 0.240 | 0.355 |
| 2 | 0.611 | 0.284 | 0.370 | 0.453 | 0.368 | 0.370 | 0.409 |
| 3 | 0.469 | 0.311 | 0.430 | 0.398 | 0.464 | 0.403 | 0.413 |

**Learned sink logits $s_h$:**

| layer | h0 | h1 | h2 | h3 | h4 | h5 | layer mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.49 | 3.28 | 3.12 | 2.59 | 2.44 | 2.47 | 2.73 |
| 1 | 0.41 | 0.29 | 0.76 | 0.78 | 0.94 | 0.66 | 0.64 |
| 2 | 2.51 | 1.25 | 1.90 | 1.93 | 0.79 | 1.00 | 1.56 |
| 3 | 0.98 | 1.14 | 1.12 | 0.91 | 0.53 | 1.37 | 1.01 |

## Layer 0

![layer 0 sink mass histograms](freqtest47-figs/sink_mass_query_hist_L0.png)

## Layer 1

![layer 1 sink mass histograms](freqtest47-figs/sink_mass_query_hist_L1.png)

## Layer 2

![layer 2 sink mass histograms](freqtest47-figs/sink_mass_query_hist_L2.png)

## Layer 3

![layer 3 sink mass histograms](freqtest47-figs/sink_mass_query_hist_L3.png)
