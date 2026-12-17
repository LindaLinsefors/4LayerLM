# Parameter decomposition of a 4-layer Pile language model (run p-2e0f7537)

This bundle has four parts:

- a parameter decomposition of every weight matrix inside the transformer blocks of a small language model
- the target model it decomposes
- a sample of the text windows on which each subcomponent is active
- the decomposition as a run that the public [`param-decomp`](https://github.com/goodfire-ai/param-decomp) library can open, so you can compute causal importance on your own text

There are no automated (LLM-written) labels for this decomposition.

## Quick start

1. Open `viewer.html` in a browser (Chrome, Edge, Firefox or Safari). It runs offline and uploads nothing.
2. Click the file picker and choose one or more files from `examples/`, for example `examples/h.2.mlp.down_proj.jsonl.gz`.
3. Pick a subcomponent on the left. Each row is one text window, with the window's centre token boxed. Tokens are shaded by causal importance; switch the colouring to activation if you prefer. Hover a token to see its exact values.

The MLP files are large (100–300 MB uncompressed), so they take a few seconds to load.

## The target model

`param-decomp-run/pretrain_cache/spd-t-9d2b8f02/` holds the model being decomposed. It is a 4-layer Llama-style decoder trained on the uncopyrighted Pile:

- d_model 768, 6 heads of dimension 128, and an MLP of width 3072 (`c_fc` → GELU(tanh) → `down_proj`)
- pre-RMSNorm, rotary position embeddings, tied input/output embeddings, no biases
- context 512
- tokenizer `EleutherAI/gpt-neox-20b`, also included as `tokenizer.json`

The weights are `model_step_99999.safetensors` (float32, PyTorch `[out, in]` layout), and `model_config.yaml` has the hyperparameters.

## The decomposition: `decomposition.safetensors`

The 24 decomposed matrices are `h.{layer}.attn.{q,k,v,o}_proj` and `h.{layer}.mlp.{c_fc,down_proj}` for layers 0–3. Each matrix `W` (PyTorch layout `[d_out, d_in]`) is written as a sum of C rank-one subcomponents:

```
W ≈ (V @ U).T            V: [d_in, C]   U: [C, d_out]
y = x @ W.T ≈ x @ V @ U  # subcomponent c contributes (x @ V[:, c]) * U[c, :]
```

The safetensors file stores two tensors per matrix, under the keys `"{site}.V"` and `"{site}.U"`. C is 768 for the attention matrices and 3072 for the MLP matrices, which gives 36,864 subcomponents in total. The sum reproduces each target matrix to a relative Frobenius error of about 0.2–0.3% (see `reconstruction_check.csv`).

Most subcomponents are not needed on most tokens, and the decomposition is trained to make that so. A learned *causal importance* (CI) function scores, for every token, how much each subcomponent is needed there, on a scale from 0 to 1. Training pushes the CI to be sparse, while ensuring that ablating low-CI subcomponents leaves the model's output unchanged. On a typical token, a few hundred of the 36,864 subcomponents have non-zero CI.

The trained CI function is included in `param-decomp-run/` (see "Computing CI on your own text" below). The examples and statistics below were precomputed over a fixed text corpus.

```python
from safetensors.numpy import load_file
import numpy as np
dec = load_file("decomposition.safetensors")
tgt = load_file("param-decomp-run/pretrain_cache/spd-t-9d2b8f02/model_step_99999.safetensors")
V, U = dec["h.2.mlp.down_proj.V"], dec["h.2.mlp.down_proj.U"]
W = tgt["h.2.mlp.down_proj.weight"]
print(np.linalg.norm(W - (V @ U).T) / np.linalg.norm(W))   # ~0.0024
```

The input `x` to each matrix is as follows:

| Matrix | Input `x` |
| --- | --- |
| q/k/v | the RMS-normalised residual stream |
| o_proj | the concatenated attention-head outputs |
| c_fc | the RMS-normalised residual stream |
| down_proj | the post-GELU MLP hidden state |

## Activating examples: `examples/{site}.jsonl.gz`

These come from 10,027,008 tokens of Pile text: 19,584 sequences of 512 tokens. A subcomponent *fires* at a token when its CI there is greater than 0.

For each subcomponent that fired at least once, we kept **up to 100 windows of 33 tokens**, centred on a firing token. The windows are a deterministic pseudo-random sample of non-overlapping firing regions. They are **not the top-activating examples**: they show the typical firing context, not the most extreme cases.

Each file has one JSON line per subcomponent:

```json
{"site": "h.2.mlp.down_proj", "component": 806, "firing_count": 12345,
 "mean_causal_importance": 0.0012,
 "examples": [{"center": 16, "center_position_in_sequence": 168,
               "tokens": [" the", " cat", ...], "ci": [0.0, 0.93, ...], "act": [0.01, 1.25, ...]}]}
```

- `tokens`: decoded tokens. A newline is shown as `↵`.
- `center`: the index of the firing token within the window. Windows near the start of a sequence are cut off on the left.
- `ci`: this subcomponent's causal importance at each token, rounded to 4 decimal places.
- `act`: this subcomponent's activation at each token, equal to `(x @ V[:, c]) * ‖U[c, :]‖`. It is the signed size of the subcomponent's contribution to the matrix output. The activation can be large where CI is 0. CI, not activation, says whether the subcomponent matters on that token.

## Per-subcomponent statistics: `components.csv`

There is one row per subcomponent, 36,864 rows in all. The columns are:

| Column | Meaning |
| --- | --- |
| `site`, `layer`, `matrix`, `component` | the subcomponent's identity |
| `state` | `observed` if it fired at least once; `eligible_not_observed` if it never fired on this corpus |
| `firing_count`, `firing_rate` | the number and fraction of the 10,027,008 tokens with CI > 0 |
| `mean_causal_importance` | the mean CI over all tokens |
| `mean_activation`, `mean_absolute_activation`, `max_absolute_activation` | activation statistics over all tokens |
| `n_examples` | the number of windows saved in `examples/` |

Many subcomponents fire very rarely, with mean CI below about 1e-6. They are effectively unused, so sorting by `mean_causal_importance` is a good place to start.

## Computing CI on your own text: `param-decomp-run/` and `compute_ci.py`

`param-decomp-run/` is a data root for the public library at commit [`7b1197d`](https://github.com/goodfire-ai/param-decomp/tree/7b1197d):

- `runs/p-2e0f7537/` holds the run, as `deliverable.yaml` and an orbax checkpoint at step 100000 with the components and the trained CI function.
- `pretrain_cache/spd-t-9d2b8f02/` holds the target model, its config and its tokenizer.

To set up and run:

```bash
git clone https://github.com/goodfire-ai/param-decomp && cd param-decomp
git checkout 7b1197d
uv sync                      # or: uv sync --extra cuda   (NVIDIA GPU)
uv run python /path/to/this/bundle/compute_ci.py "Your text here" --out ci.npz
```

The script prints the highest-CI subcomponents at each token. With `--out`, it saves `ci/{site}` (CI, `[1, T, C]`) and `act/{site}` (raw `x @ V`, before the `‖U[c]‖` scaling used in `examples/`) to an `.npz`. Its `load()` and `measure()` functions can be imported to work with batches of token ids directly. It runs on CPU in a few seconds per sentence. Text is tokenised without a BOS token, as in training, and truncated to 512 tokens.

### How this run relates to the original

This decomposition was trained with an earlier, internal version of the code. `runs/p-2e0f7537` is a conversion of that checkpoint, with every trained parameter carried over unchanged:

- The original CI function is one transformer over the residual streams entering all four blocks. In the public library, that is the `global_transformer` CI with `input_tap: all_block_resids`.
- The original adds a per-component clamped readout of `x @ V`. In the public library, that is `affine_clipped_component_activation` conditioning, with the readout as its positive arm and with the negative arm and extra bias set to zero.

We checked the conversion by comparing CI from the public library against CI from the original code, on 2,048 tokens of held-out Pile text. Counting a subcomponent as active when CI > 0.01, the original gives 319.3 active subcomponents per token and the public library 319.4. The two agree on 99.98% of (token, subcomponent) pairs. That is as close as the original code agrees with a bfloat16 reimplementation of itself on different hardware. Mean absolute CI difference is 1.4e-4.

**CI > 0 is sensitive to numerical precision.** Many CI pre-activations sit within about 1e-3 of zero, so whether they come out exactly 0 depends on rounding. For example, our float32 reimplementation counts about 900 subcomponents with CI > 0 per token, against about 320 in bfloat16. The training code and `examples/` use bfloat16 and CI > 0. If you count "active" subcomponents, a small threshold such as CI > 0.01 gives counts that do not depend on precision.

## Integrity

`SHA256SUMS` lists checksums for every file.
