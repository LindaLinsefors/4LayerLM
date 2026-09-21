# The RoPE bug: full report

**Status 2026-09-20.** Consolidated account of the RoPE mismatch affecting the attention-sink base models and their VPD decompositions, written to be self-contained for sharing. Detailed originals: [rope_report.md](rope_report.md) (base-model discovery, 2026-09-15), [rope_decomposition_check.md](rope_decomposition_check.md) (decomposition-side investigation, 2026-09-18), [../own-pretrain/README.md](../own-pretrain/README.md) (the confirming replication pretrain, 2026-09-18/19).

## Summary

1. The two attention-sink 4-layer Pile base models from the co-authors' task-1423 bundle — `t-87f91319` ("sink seed 45") and `t-75f6c439` ("sink seed 46") — were trained with a RoPE frequency spectrum that does **not** match the `rotary_base: 10000` recorded in their `model_config.yaml`. Loaded as configured (which is what the public loader, PR #1002 commit `82a67f71c`, does), they produce mean NLL ≈ 8.1 on Pile — confident-but-wrong at long range — while their WandB training logs show val_loss ≈ 2.65.
2. The true per-plane frequencies were recovered numerically from the weights. With the recovered spectrum installed, the models reach NLL 2.79–2.80 on held-out data, *better* than the original `t-9d2b8f02` (2.84 on the same rows), matching the logged val margin. The recovered spectrum cross-validates between the two seeds (transfer cost ≤ 0.018 nats).
3. **Root cause (confirmed 2026-09-19 by replication):** `inv_freq` is a *trainable parameter* in the pretrain code — the recorded `rotary_base: 10000` is only the initialization, and the model learns a non-standard spectrum ($\omega_0$ rises from 1 to ≈1.5, mid planes slow ~3×). The safetensors export then **silently drops the learned `inv_freq`** (the hand-written `state_dict()` enumerates only the standard 39 tensors), so every downstream loader rebuilds textbook base-10000 RoPE from the config and gets a broken model.
4. **The decompositions of these models (C = `p-d60af588`, D = `p-fecd6a6b`, E = `p-bd411e35`) were themselves trained, evaluated, and harvested with the textbook base-10000 forward** — i.e. the internal decomposition stack hit the same export/loader gap as the public loader. So C/D/E are valid, internally-consistent decompositions — but of the mis-loaded ~8-NLL model, not of the real sink LMs.
5. Fixes on our side: `load.load_sink(seed)` installs the fitted spectrum for base-LM work; decomposition **F** (`p-c45e0001`, complete 2026-09-19) re-ran C's exact recipe on seed 45 with the corrected RoPE; pretrain `t-freqtest47` + decomposition **G** (`p-47de0001`, complete 2026-09-20) give a fully-known sink LM and its decomposition.

## 1. Timeline of discovery

- **2026-09-08:** task-1423 bundles downloaded (2 sink base models + 3 decompositions). Analyses of C/D/E begin via the public PR #1002 loader.
- **2026-09-15:** while building a residual-stream visualization for sink seed 45, the Torch port of the sink architecture gives NLL 8.105 on cached Pile rows — vs 2.945 for the old pile_4l model. Investigation → the RoPE mismatch is found and the true spectrum fitted ([rope_report.md](rope_report.md)). Interim standard: use the fitted spectrum for *all* sink-model forwards; pre-existing C/D/E CI caches flagged as "contaminated".
- **2026-09-18:** follow-up asks "what RoPE were the *decompositions* trained with?" ([rope_decomposition_check.md](rope_decomposition_check.md)). Answer: textbook base-10000 — which **flips the contamination story** (the public-loader caches are the consistent ones) and establishes that C/D/E decompose the mis-loaded model.
- **2026-09-18:** reading the public pretrainer reveals `inv_freq` is trainable out of the box, and that the safetensors export drops it — the concrete loss mechanism. Replication pretrain `t-freqtest47` (seed 47, trajectory recorded) launched.
- **2026-09-19:** `t-freqtest47` completes — the learned spectrum lands on the recovered seed-45/46 spectra. **Hypothesis confirmed.** Corrected-RoPE decomposition F completes the same day; G (on freqtest47) completes 2026-09-20.

## 2. The symptom and the verification chain

1. Local Torch port of the sink architecture (untied `lm_head`; per-head learned sink logit $s_h$, GPT-OSS-style: softmax over $[\,qk\text{-logits},\,s_h\,]$ with the sink column dropped): mean NLL **8.105** on the first 8 cached Pile rows.
2. The official JAX loader (`open_jax_run` at PR #1002) gives **8.108** on the same rows — port and official loader agree to 3 decimals; both faithfully implement the *recorded* config. The checkpoint is not corrupted and the loaders are not buggy relative to the config; the config is wrong relative to training.
3. The failure signature is positional: per-position NLL 3.8/3.7/3.4 for positions < 64 rising to **9.3** at positions 256–511, with entropy rising only mildly (3.9 → 4.9). Confident-but-wrong at long range — a positional-encoding mismatch, not a broken checkpoint. Short prompts generate coherently.
4. WandB ground truth (`goodfire/spd/t-87f91319`, `t-75f6c439`): both runs finished at val_loss ≈ 2.65, and their configs record `rotary_base: 10000`. So the training *code* must have done something the config doesn't capture.

Re-verified 2026-09-18 on fresh rows (cached Pile rows 64:128, untouched by the spectrum fit):

| forward | sink45 | sink46 | pile_4l (ref) |
|---|---|---|---|
| as configured (rotate-half, base $10^4$) | 7.806 | 7.620 | — |
| fitted spectrum (seed-averaged) | 2.504 | 2.499 | — |
| pile_4l, same rows | — | — | 2.553 |

## 3. Ruling out the standard families

Swept over convention families (`hide/rope_sweep.py`, `hide/gptoss_rope_test.py`): adjacent-pair vs rotate-half pairing, no RoPE, partial rotary (rotary_dim 32/64/96), larger bases up to $1.5\times10^6$, sliding windows, YaRN/NTK configurations, QK-norm, logit softcap. None reproduces the checkpoints:

- best hand fit (YaRN θ=150k, factor 4, orig-ctx 4096) still costs +0.18 nats vs the numeric fit;
- the per-band optimal geometric base *grows with distance* — the true spectrum is not geometric in any base;
- decisively (shown later): all θ-based/YaRN/NTK schemes pin $\omega_0 = 1$ exactly, while the fitted $\omega_0 \approx 1.48$ in both seeds independently — the whole family is structurally excluded, not just untested corners of it.

## 4. Recovering the true spectrum

Treat the 64 per-plane frequencies $\omega_p$ (rotate-half pairing, shared across heads and layers, angle $= \mathrm{pos}\cdot\omega_p$) as free parameters; minimize next-token NLL by Adam over 48 train / 16 held-out cached rows (`hide/fit_rope_freqs.py`):

- seed 45: val NLL **2.788**; seed 46: **2.798**; old pile_4l on the same rows: 2.839.
- **Pure rotate-half RoPE with the right spectrum fully explains the checkpoints** — no other architectural difference needed, and the corrected models beat pile_4l by about the logged margin (2.65 vs 2.71).
- **Cross-seed validation:** each seed's fitted spectrum transferred to the other seed costs ≤ 0.018 nats vs its own fit — the spectrum is the shared training-time convention, not per-model noise. The seed-averaged spectrum lives in `hide/cache/fitted_freqs_avg.npz` and is what `load.load_sink()` installs.

Fingerprints of the recovered spectrum (full per-plane table in the appendix of [rope_decomposition_check.md](rope_decomposition_check.md)):

- $\omega_0 \approx 1.48 \ne 1$ (both seeds move it up from the 1.0 init);
- overall slope like geometric base ~$1.6\times10^6$, but a pure geometric fit costs +0.3 nats;
- an abrupt ≈3× frequency drop between planes 21 and 22, where $\lambda = 2\pi/\omega$ crosses ≈ 500 tokens ≈ n_ctx;
- planes ≳ 27 rotate less than ~a radian within the 512-token context and are unconstrained by the fit.

## 5. Root cause: trainable `inv_freq` + a lossy export

**The hypothesis** (formed 2026-09-18): the internal pretrain code made `inv_freq` a trainable parameter. This would explain a smooth non-geometric spectrum, $\omega_0 > 1$, near-identical spectra across two seeds (same data → similar optimum), and the config schema observation (the Sep-2026 pretrain configs dropped the `rotary_dim`/`rotary_adjacent_pairs` fields the Feb-2026 config still had).

**Code evidence** (public pretrainer at PR #1002 commit `82a67f71c` — the internal code's public sibling): `inv_freq` is a plain non-static array leaf of `LlamaSimpleMLP` (`pretrain/models.py`); `pretrain/train.py` differentiates and updates *every* array leaf via `eqx.filter_value_and_grad` / `eqx.filter(..., eqx.is_array)`; the AdamW weight-decay mask is `ndim >= 2`, so the 1-D `inv_freq` rides undecayed; there is no `stop_gradient` anywhere. **The public trainer trains `inv_freq` out of the box.**

**The loss mechanism** (verified): `LlamaSimpleMLP.state_dict()` (`pretrain/models.py` ~line 437) enumerates its export keys by hand — wte / ln_f / lm_head / rms / proj / sinks only — so `write_pretrain_cache` writes a safetensors file with **no `inv_freq` tensor**. Checked directly: the shipped `pretrain_cache/spd-t-{87f91319,75f6c439}` caches contain only the 39 standard tensors. Every downstream loader then silently rebuilds textbook $10000^{-p/64}$ from the recorded `rotary_base`. The learned spectrum is simply lost at export.

**Experimental confirmation** (`own-pretrain/`, run `t-freqtest47`): an exact replication of the seed-45 recipe (public config `pile_llama_simple_mlp-4L-768-untied-sinks.yaml`, which matches the t-87f91319 WandB config dump field-for-field) at seed 47, with the `inv_freq` trajectory snapshotted every 100 steps. Results:

- `inv_freq` moves from the very start (drift $L_2$ 0.048 within the first 500 steps; $\omega_0$ 1.0 → 1.02);
- at 21.5k/100k steps, $\omega_0 = 1.436$ — already nearly at the fitted ≈1.48;
- final (100k steps): $\omega_0 = 1.575$; RMS log-ratio over the constrained planes 0–26 is **0.168 vs fitted-45 and 0.145 vs fitted-46 — vs 0.093 between the two co-author seeds themselves and 1.023 vs the textbook init**. The plane-21→22 cliff reproduces. Overlay figure: [../own-pretrain/inv_freq_trajectory.png](../own-pretrain/inv_freq_trajectory.png).

So: **the sink models' RoPE is a learned spectrum from a textbook init; `rotary_base` records only the init.** Bonus finding only a trajectory can show: 6 of the unconstrained slow planes learned slightly *negative* frequencies ($|\omega| \le 2.5\times10^{-4}$) — a log-parameterized fit could never have recovered those for seeds 45/46.

## 6. The decompositions C/D/E ran the broken forward

The second question: when the co-authors trained VPD decompositions C/D/E *of* these sink models (task-1423, runs `p-d60af588`/`p-fecd6a6b`/`p-bd411e35`), which forward did the decomposition stack use? Three independent lines of evidence, all pointing to textbook base-10000 ([rope_decomposition_check.md](rope_decomposition_check.md) §2):

**(a) Code/config circumstantials.** The decomposition launch configs record no RoPE fields; the target is resolved by the decomposition stack's own adapter (public mirror: `targets/llama_simple_mlp.py`, textbook `plain_rope_inv_freq`), and the loaded safetensors cache has no `inv_freq` to override it (§5). The CI function's own rotary buffer `ci_fn.inv_freq` is stored in the checkpoints: extracted from all five JAX decompositions (C/D/E/newA/newB), it is **byte-identical across all five and equal to bf16-quantized textbook $10000^{-p/64}$**. Pretrain and decomposition runs shared one environment (identical requirements: jax 0.11.1, `param-decomp==0.0.1` + internal `param-decomp-goodfire==0.0.1`) — same code generation, two different attention implementations.

**(b) The shipped 10M-token harvests match the configured forward.** Per-component sample mean CI recomputed under both spectra with identical code, compared per site against `harvest.sqlite`'s mean CI (Spearman ρ over components):

| run | mean ρ configured | mean ρ fitted | min ρ configured | min ρ fitted |
|---|---|---|---|---|
| C | **0.962** | 0.801 | 0.820 | 0.240 |
| D | **0.967** | 0.810 | 0.847 | 0.275 |
| E | **0.975** | 0.862 | 0.868 | 0.506 |

Configured wins on all 72 sites (3 runs × 24 matrices).

**(c) The decomposition runs' own logged eval metrics reproduce only under the configured forward.** Run C's logged `CEandKLLosses` at step 100k vs our reproduction:

| metric | logged (C) | reproduced, configured | reproduced, fitted |
|---|---|---|---|
| KL(target ‖ CI-masked) | 0.618 | **0.615** | 1.484 |
| KL(target ‖ rounded-masked) | 0.592 | **0.589** | 1.336 |
| KL(target ‖ unmasked) | 0.0061 | **0.0062** | 0.0014 |
| KL(target ‖ zero-masked) | 10.09 | **10.18** | 11.70 |
| CE(CI-masked) − CE(target) | −0.314 | **−0.342** | +1.407 |

Two details are independently diagnostic. First, CE(target) on their own eval set is ≈ 7.85 (C) / 7.66 (E) under the configured forward — the trainer's target *was* the ~8-NLL broken LM, and the logged CE differences are **negative**: CI-masking *improves* the target, essentially impossible for a healthy 2.65-CE model but natural for a confidently-wrong one (ablation reduces miscalibrated confidence). Second, under the fitted forward the decomposition stops being sparse or behaviorally faithful: KL(CI-masked) triples, the CE difference flips to +1.4, per-site L0 roughly doubles, and sample-alive components jump 19,409 → 29,211 (C) — minimality and mechanistic faithfulness were optimized against the configured forward.

## 7. Consequences and the two-regime standard

**Two-regime loading standard** (2026-09-18, supersedes the interim always-fitted rule):

- **(a) Forwards of the base sink LMs** (residual streams, attention patterns, probes, behavioral experiments): fitted spectrum, via `load.load_sink(seed)`.
- **(b) Forwards through the C/D/E decompositions** (CI, co-CI, top tokens, masked forwards, harvest matching): **public JAX loader as-is** (configured base-1e4) — that is what the components and CI function were trained against.

Correspondingly, the pre-2026-09-15 C/D/E CI caches (coci, top-tokens, pos-fires, C-pos-0, compare-decomps, coci-heatmaps/C, cos-sim C co-CI, activation examples, harvest widget) are *consistent with the decompositions' training semantics* — their old "contaminated" flags should be read as "consistent, but describing the mis-loaded model". The one artifact caught on the wrong side was `typical_act_C.npz` (fitted-RoPE CI weighting), flagged for recompute if load-bearing.

**The scientific caveat that no loader choice fixes:** C/D/E decompose an LM that was never trained as such. Findings like "C has no EOS/boundary read-in cluster" or "the token-independent pos-0 sink machinery is essentially gone in C/D/E" are statements about the broken forward's mechanisms, and are confounded as evidence about the built-in-sink *architecture*. All sink-vs-old decomposition comparisons carry this confound.

**For the co-authors:** if the intent of task-1423 was to decompose the trained sink LMs, runs `p-d60af588`/`p-fecd6a6b`/`p-bd411e35` and their harvests decomposed/analyzed a mis-loaded model (textbook RoPE over weights trained with a learned spectrum). The fix upstream would be (i) export `inv_freq` in the safetensors cache (or record the learned spectrum in the config), and (ii) re-train the decompositions under the true forward.

## 8. Fixes on our side (F and G)

- **Decomposition F (`p-c45e0001`, complete 2026-09-19):** C's exact recipe re-run on sink seed 45 with the fitted spectrum monkeypatched into the target forward — a controlled broken-vs-real-RoPE comparison (same weights, same seed, same recipe; only the forward fixed). Final evals confirm it decomposed a healthy target: CE(CI-masked) − CE(target) = **+0.226** (vs C's impossible −0.314), KL(CI-masked) 0.369 (C 0.618), KL(unmasked) 0.0010 (C 0.006), L0 209 (C 182). F is somewhat sparser overall: 17,722 sample-alive components vs C's 19,403. First comparisons: F's L0 structure mirrors C component-for-component in places (same dense always-on leaders, some identical detector indices from the shared seed + neuron-aligned init), but C×F co-CI matching is much weaker than same-forward seed pairs (L0q: 76/386 F comps matched at r ≥ 0.3, vs C×D matching ~42% of rows at r > 0.9).
- **Pretrain `t-freqtest47` + decomposition G (`p-47de0001`, complete 2026-09-20):** Linda's own sink LM with the full learned `inv_freq` trajectory recorded (the §5 confirmation), and C's recipe decomposing it under its exact learned spectrum (including the 6 negative planes). Final evals ≈ F's healthy profile (KL(CI-masked) 0.407, CE diff +0.250, L0 213).

## 9. Open questions

- The exact internal pretrain code (internal commit `37519f99`) has still not been seen; the trainable-inv_freq mechanism is confirmed by replication, but confirming word from the co-authors ("what RoPE did the task-1423 pretrain use?") would close it formally.
- Whether the co-authors re-train the task-1423 decompositions under the true forward — until then, F and G are the only decompositions of *real* sink LMs, and all C/D/E-based architecture comparisons keep the §7 confound.

## File index

Base-model side (`sink-models/hide/`): `verify_torch_port_modal.py` (Torch port ≡ official JAX loader), `rope_sweep.py` + `gptoss_rope_test.py` (family sweeps), `fit_rope_freqs.py` (the per-plane fit → `cache/fitted_freqs_{45,46}.npz`), `cross_seed_check.py` (→ `cache/fitted_freqs_avg.npz`), `verify_rope_fresh.py` (fresh-data re-verification). Loader: `load.load_sink(seed, corrected_rope=True)`.

Decomposition side (`sink-models/hide/`): `rope_decomp_check_modal.py` (ci_fn inv_freq + mean CI under both spectra), `rope_harvest_compare.py` (§6b), `rope_ce_kl_modal.py` (§6c).

Replication & fixes: `own-pretrain/hide/pretrain_modal.py` + `own-pretrain/inv_freq_trajectory.png` (t-freqtest47), `sink-models/redo-decomps/hide/{config_ropefix_C.yaml,train_modal.py}` (F), `config_G_freqtest47.yaml` (G).
