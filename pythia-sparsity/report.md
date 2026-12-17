# MLP neuron activation frequency vs model size — Pythia

Side project, unrelated to the rest of the repo.

## Setup

- **Models:** the 10 standard (non-deduped) Pythia models, 14M → 12B, final checkpoint (step 143k). All use the same data, data order, and recipe, so model size is the only variable that changes.
- **Data:** 1,024 of Pythia's own training sequences (`EleutherAI/pile-standard-pythia-preshuffled`). They are spread evenly over the run, one about every 143 training steps, and each contributes 2,048 tokens: 2.1M tokens per model, identical for every model.
- **Quantity:** each MLP neuron's pre-activation $x$, the input to GELU. The forward pass runs in full fp32 (no TF32), so signs near 0 are exact.
- **Stored per neuron** (`hide/cache/stats_<model>.npz`):
  - a 256-bin histogram of $x$, with bins uniform in $\operatorname{asinh}(x/0.02)$;
  - the exact count $\#(x>0)$;
  - $\sum x$, $\sum x^2$, $\sum \mathrm{GELU}(x)$, $\sum \mathrm{GELU}(x)^2$, and min/max.

  Any cutoff can be applied afterwards.
- **Sanity check:** the NLL on the sample falls monotonically, from 3.44 (14M) to 1.74 (12B).

## Main number: sign frequency $P(x>0)$

| model | 14M | 31M | 70M | 160M | 410M | 1B | 1.4B | 2.8B | 6.9B | 12B |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP width | 512 | 1024 | 2048 | 3072 | 4096 | 8192 | 8192 | 10240 | 16384 | 20480 |
| layers | 6 | 6 | 6 | 12 | 24 | 16 | 24 | 32 | 32 | 36 |
| mean $P(x>0)$ | 0.268 | 0.243 | 0.216 | 0.188 | 0.161 | 0.135 | 0.134 | 0.119 | 0.104 | 0.092 |

![size](size_vs_pfreq.png)

![per layer](sign_freq.png)

- **Size:** $P(x>0)$ falls by about 2.9× over three decades of parameters. It is close to linear in $\log N$, at about −0.06 per decade.
- **Width:** at equal width, 1B and 1.4B have the same sparsity (0.135 vs 0.134), so depth adds nothing at fixed width here.
- **Depth profile:** in the large models, the first few layers are by far the sparsest. In 12B, layers 0–4 sit at 0.01–0.04. The middle layers sit around 0.10–0.12, and the last layer rises to 0.14–0.18. Small models have no clear profile.
- **Distribution over neurons:** `sign_freq_dist.png` shows, for each layer, how the per-neuron $P(x>0)$ is distributed across neurons.

## Choosing a cutoff: sampled-neuron histograms

There are two views of the same randomly sampled neurons (4 layers × 6 neurons per model):

- `neuron_hists/<model>.png`: counts in asinh bins (log-|x| view);
- `neuron_hists_linear/<model>.png`: density per unit $x$.

The asinh view seems to show two modes with a dip at 0, but this is a bin-width effect. The bins near 0 are ~50× narrower than at $|x|\approx 1$. **Per unit $x$, each neuron has a single skewed mode slightly below 0, with no gap at 0.** So the data offers no natural on/off boundary. $x>0$ is a convention, the exact analogue of ReLU firing. Layer 0 is spiky because its input is essentially the token embedding, so there is one spike per frequent token.

## Pipeline

1. `hide/fetch_tokens.py`: range-requests the sample from HF into `hide/cache/tokens.npy` (local, about 1 min).
2. `hide/stats_modal.py`: one Modal container per model (H100; 12B needs an H200, since the fp32 run OOMs at 80 GB). Results are written to volume `pythia-sparsity` under `/results/`. Run it as a deployed app with `.spawn()` so it survives the local client.
3. `hide/plot.py` and `hide/size_plot.py`: render the figures (local, seconds).
