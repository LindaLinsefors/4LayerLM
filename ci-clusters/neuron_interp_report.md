# Are the MLP neurons that F kept as neuron-aligned pairs more interpretable?

**Question (Linda, 2026-09-24).** In decomposition F (p-c45e0001, sink seed 45), 1,749 MLP neurons survived training as a *neuron-aligned pair* — `h.<l>.mlp.c_fc:i` and `h.<l>.mlp.down_proj:i` still fire together with co-CI r > 0.9 (see [F_report.md](F_report.md)). Are those neurons more interpretable than neurons whose two components did not stay paired?

**Answer: no.** With the paper's interpretability measure (intruder detection, LLM judge), paired and unpaired neurons score the same on the target neuron itself, and the *components* of unpaired neurons score slightly **higher** than those of paired neurons (c_fc: 0.85 vs 0.78, permutation p = 0.065; largest gap in layer 0, 0.98 vs 0.83, p = 0.002). Nothing points the other way in any layer or measure.

![scores](neuron_interp_scores.png)

## Method

Interpretability measure = the previous paper's **intruder detection** (appendix "Autointerp"; code `param_decomp/harvest/intruder.py` at the vpd-paper tag): the judge sees 5 text windows, 4 from contexts where one unit fires and 1 "intruder" from a different unit of similar firing density, and must name the intruder; score = fraction of trials correct, chance 0.2. Protocol here follows the paper's defaults (n_real = 4, 41-token windows = 20 tokens each side, firing tokens marked `[[[…]]]`, random activating examples, density-matched intruders), with 5 trials per unit instead of 10 and an intruder pool restricted to the units of this experiment.

**Neurons.** Per layer, 20 random paired neurons (seed 0) and 20 unpaired neurons whose c_fc and down_proj components are both alive, matched one-to-one on log₁₀ sample mean CI of the c_fc component (greedy nearest without replacement; matched medians are identical). Population sizes (both components alive): paired / unpaired = 921 / 773 (L0), 401 / 459 (L1), 342 / 721 (L2), 88 / 1361 (L3). Selection in `hide/cache/neuron_interp_selection.json`.

**Three units per neuron**, each scored separately (240 neurons × 3 = 480 units, 2,400 trials):

| unit | activation series | "firing" |
|---|---|---|
| neuron | post-GELU activation $a_i$ of hidden unit $i$ in the target model (sink seed 45, corrected RoPE) | $a_i > 0.3 \max_t a_i$ over the 2.05M-token sample |
| c_fc | CI of F component `h.<l>.mlp.c_fc:i` (fitted RoPE = F's training forward) | CI > 0.1 (the paper's $\tau_{ci}$) |
| down | CI of F component `h.<l>.mlp.down_proj:i` | CI > 0.1 |

Data: `hide/neuron_interp_modal.py` (Modal A10G, ~1.5 min: bit-packed CI>0.1 masks for the 480 components and sparse neuron activations over the 4,000 cached Pile rows) → `hide/build_trials.py` (windows, density matching, 80 batch files of 30 trials) → judge → `hide/score_trials.py` (per-unit scores, bootstrap 95% CIs over units, permutation test of the group difference).

**Judge.** No OpenRouter/Anthropic API key is available on this machine, so the judge was Claude Sonnet run as 80 Claude Code subagents (one per batch file, prompt = the paper's intruder prompt, answers as JSON). Predicted positions are unbiased (1–5 chosen 447–500 times each vs 457–515 true).

## Results

| measure | layer | paired: mean score (n) | unpaired: mean score (n) | diff | perm p |
|---|---|---|---|---|---|
| neuron | all | 0.505 [0.44, 0.57] (80) | 0.518 [0.46, 0.58] (80) | -0.012 | 0.796 |
| neuron | 0 | 0.430 [0.32, 0.55] (20) | 0.550 [0.44, 0.66] (20) | -0.120 | 0.191 |
| neuron | 1 | 0.580 [0.44, 0.72] (20) | 0.550 [0.43, 0.67] (20) | +0.030 | 0.827 |
| neuron | 2 | 0.560 [0.44, 0.68] (20) | 0.510 [0.40, 0.63] (20) | +0.050 | 0.642 |
| neuron | 3 | 0.450 [0.36, 0.55] (20) | 0.460 [0.34, 0.58] (20) | -0.010 | 0.990 |
| c_fc | all | 0.775 [0.72, 0.82] (80) | 0.847 [0.80, 0.89] (80) | -0.072 | 0.065 |
| c_fc | 0 | 0.830 [0.75, 0.91] (20) | 0.980 [0.95, 1.00] (20) | -0.150 | 0.002 |
| c_fc | 1 | 0.880 [0.81, 0.94] (20) | 0.830 [0.69, 0.95] (20) | +0.050 | 0.603 |
| c_fc | 2 | 0.750 [0.64, 0.85] (20) | 0.900 [0.82, 0.96] (20) | -0.150 | 0.028 |
| c_fc | 3 | 0.640 [0.52, 0.76] (20) | 0.680 [0.57, 0.78] (20) | -0.040 | 0.654 |
| down | all | 0.783 [0.72, 0.84] (80) | 0.835 [0.78, 0.88] (80) | -0.053 | 0.176 |
| down | 0 | 0.830 [0.70, 0.93] (20) | 0.930 [0.88, 0.98] (20) | -0.100 | 0.179 |
| down | 1 | 0.920 [0.86, 0.97] (20) | 0.900 [0.79, 0.98] (20) | +0.020 | 0.884 |
| down | 2 | 0.730 [0.63, 0.84] (20) | 0.850 [0.80, 0.90] (20) | -0.120 | 0.071 |
| down | 3 | 0.650 [0.50, 0.80] (20) | 0.660 [0.54, 0.78] (20) | -0.010 | 0.982 |

Brackets = bootstrap 95% CI over units; chance = 0.2. Raw numbers in `hide/cache/neuron_interp_scores.json`.

## Reading

- **Paired ≠ more interpretable.** The target neurons of the two groups are indistinguishable (0.51 vs 0.52 overall, and within every layer). The F components of *unpaired* neurons are, if anything, more coherent (c_fc 0.85 vs 0.78, down 0.84 vs 0.78; significant only in layers 0 and 2 for c_fc). So VPD keeping a neuron intact is not a marker of that neuron being a clean, monosemantic unit; the neurons VPD *rewired* end up with components that are at least as coherent.
- **Components beat raw neurons everywhere** (0.78–0.85 vs 0.51). Part of this is the firing definition (CI > 0.1 marks fewer, crisper tokens than activation > 30% of max), but it holds for the paired neurons too, whose c_fc component is essentially the neuron's own input weights: the CI function's gating makes even an intact neuron look more coherent than its activation does. Consistent with the paper's finding that thresholding CI at 0.1 raises intruder scores drastically.
- **Interpretability falls with depth** for all three measures (c_fc 0.83–0.98 in L0 → 0.64–0.68 in L3), matching the usual picture of later MLPs being more contextual.
- **Density confound is real but not the driver.** Score correlates with sparsity (Spearman(score, log density) = −0.45 c_fc, −0.42 down, −0.07 neuron); the groups were matched on mean CI, and their firing-density medians are within 10% of each other (c_fc 8.1e-3 vs 8.6e-3), so density cannot explain a 0.07 gap in the unpaired direction.
- **Cross-measure consistency.** Within a neuron the c_fc and down_proj scores correlate at r ≈ 0.45 (both groups), but the neuron-activation score is nearly independent of the component scores (r ≈ 0.15 / −0.10) — the judge is rating different firing patterns, not the same one twice.

## Caveats

- 20 + 20 neurons per layer and 5 trials per unit: per-layer CIs are wide (±0.1); only the pooled numbers and the L0 c_fc gap are reasonably firm.
- The judge is Claude Sonnet, not the paper's Gemini; absolute scores are not comparable to the paper's (paper VPD@0.1: ~0.5–0.6 on the old decomposition's harvest examples), only the paired-vs-unpaired contrast within this run is meaningful.
- The neuron firing threshold (30% of the sample max) is a choice; the neuron-level numbers would shift with it, the group contrast is unlikely to.
- Intruders were drawn from this experiment's 480 units only (density within a factor 2), not from the full component population.
