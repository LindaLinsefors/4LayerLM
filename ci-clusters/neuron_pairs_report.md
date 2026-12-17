# Neuron-aligned MLP component pairs in F: co-CI within a pair, and CI vs neuron activation

**Questions (Linda, 2026-09-25).** For the MLP component pairs of decomposition F (p-c45e0001, sink seed 45) that are neuron-aligned, (1) do the two members of a pair have high co-CI? (2) Is their CI correlated with the neuron's activation value? Also: is the definition of "neuron-aligned" used by the earlier scripts in this folder a good one?

**Short answers.**

1. **Yes, if "neuron-aligned" is defined from the weights.** Pairs whose two halves are still geometrically aligned in hidden space (|cos| > 0.5, see below) have co-CI r > 0.9 in 96 / 81 / 78 / 31 % of cases (layers 0–3) and r > 0.5 essentially always, against a random-partner null of r ≈ 0.00. Over *all* same-index pairs with both halves alive, the co-CI median is 0.92 / 0.89 / 0.81 / 0.52; only 6 % of layer-3 pairs still reach r > 0.9.
2. **The CI tracks the *component's own* input activation very cleanly, and tracks the *neuron's* activation only to the extent that the component is still the neuron.** For c_fc:i, E[CI | s_i] is a ramp from the ≈0.03 floor at s_i ≲ 0.2·max to ≈0.95 at the maximum, where s_i = x·V_{c_fc:i} is the component's own pre-activation-like input. Against the post-GELU neuron activation a_i the per-unit Pearson r is only ≈0.2 median, but the conditional mean E[CI | a_i] splits sharply by geometry: for aligned pairs it climbs to 0.7–0.95 at the neuron's maximum activation, for unaligned pairs it stays at 0.03–0.08. Same for down_proj:i. CI is ≈0 for negative pre-activations (the GELU-off regime).
3. **The earlier definition is behavioural, not structural, and is circular for question 1.** `mlp_groups.py` and `neuron_interp_modal.py` call a neuron "paired" when `c_fc:i` and `down_proj:i` land in one co-CI r > 0.9 cluster. That is fine for what they did (grouping by CI behaviour), but it cannot be used to ask whether pairs co-fire, and it is *not* the same set as the geometrically aligned pairs: only 25–57 % of the r > 0.9 pairs have |cos| > 0.5 (table below). This report therefore defines alignment from the weights. `neuron_interp_report.md`'s conclusion ("paired ≠ more interpretable") is about CI-behaviourally paired neurons; it is not re-run here.

Figures: [neuron_pairs_coci.png](neuron_pairs_coci.png), [neuron_pairs_geometry.png](neuron_pairs_geometry.png), [pair_ci_vs_act.png](pair_ci_vs_act.png), [pair_ci_vs_act_examples.png](pair_ci_vs_act_examples.png). Scripts: `hide/neuron_pairs.py` (geometry + co-CI, local), `hide/pair_ci_act_modal.py` (Modal, one A10G per layer, ~1 min each) → `hide/pair_ci_act_plot.py`. All F forwards use the fitted RoPE (F's training-time spectrum, in-job NLL 2.903). Alive = sample mean CI > 1e-6.

## Definitions

F was initialized `neuron_aligned` with C = 3072 = the MLP width, so at init component $i$ of `c_fc` *is* hidden unit $i$ and component $i$ of `down_proj` reads exactly hidden unit $i$ (verified in `_neuron_aligned_site_factors`: `units = arange(3072)`, one-hot factors). Writing the factors as the project's caches store them (verified: $W_{fc}^\top \approx V_{fc}^\top U_{fc}$ to 0.3 % relative error, same for down),

$$W_{fc}^\top = \sum_c V_{fc}[c]\,U_{fc}[c]^\top,\quad V_{fc}[c]\in\mathbb R^{768},\ U_{fc}[c]\in\mathbb R^{3072};\qquad W_{dn}^\top=\sum_c V_{dn}[c]\,U_{dn}[c]^\top,\quad V_{dn}[c]\in\mathbb R^{3072},\ U_{dn}[c]\in\mathbb R^{768}.$$

$U_{fc}[i]$ is the hidden-space **write** vector of `c_fc:i`, $V_{dn}[i]$ the hidden-space **read** vector of `down_proj:i`. Three weight-only alignment measures, all equal to 1 at init and $\approx 1/3072$ for isotropic vectors:

- diagonal fraction $f_{fc}(i)=U_{fc}[i,i]^2/\|U_{fc}[i]\|^2$, $f_{dn}(i)=V_{dn}[i,i]^2/\|V_{dn}[i]\|^2$ — "is the component still one hidden unit";
- hidden-space cosine $c(i)=\cos\big(U_{fc}[i],V_{dn}[i]\big)$ — "does the c_fc half write where the down half reads" (a *generalized* neuron, allowing a rotated hidden direction);
- best-partner test: $\arg\max_j |\cos(U_{fc}[i],V_{dn}[j])| = i$.

Per token: $a_i$ = post-GELU hidden activation of neuron $i$ (capture tap `mlp_hidden.l`), $s_i = x\cdot V_{fc}[i]$ = the c_fc component's input activation (equals the neuron's pre-activation for a perfectly aligned component), $\mathrm{CI}$ = clip(CI preactivation, 0, 1). Co-CI $r$ = Pearson correlation of the two per-token CI series over the 2,048,000 tokens of the 4,000 cached Pile rows (from `cache/cross_ci_F.npz`; the pair values recomputed in the Modal job agree to 1e-3).

## 1. Geometry: how neuron-aligned are the components still?

| layer | both alive | median \|c\| alive | \|c\| > 0.5 | median \|c\| both dead | median $f_{fc}$ / $f_{dn}$ (alive) | best partner = same index (alive / dead) |
|---|---|---|---|---|---|---|
| 0 | 1694 | 0.31 | 27 % | 0.14 | 0.07 / 0.08 | 85 % / 88 % |
| 1 | 860 | 0.35 | 15 % | 0.24 | 0.08 / 0.13 | 90 % / 96 % |
| 2 | 1063 | 0.34 | 17 % | 0.20 | 0.07 / 0.10 | 84 % / 85 % |
| 3 | 1449 | 0.22 | 11 % | 0.17 | 0.05 / 0.08 | 67 % / 90 % |

- **No component is still a single neuron.** Median diagonal fractions are 5–13 %; only 3–17 % of alive components keep more than half their squared norm on their own hidden unit. The write/read vectors have spread over many hidden units.
- **But the pair is still mutually best-matched.** For 67–90 % of alive c_fc components the down component with the most aligned read vector is the same-index one; the pair cosine (median 0.22–0.35) is ~3× the largest off-diagonal cosine (median 0.11–0.13). The neuron index survives as a *preferred* direction, not as a one-hot one.
- Dead pairs drifted too (median |c| 0.14–0.24), since faithfulness only constrains the sum $\sum_c V_c U_c^\top$; dead c_fc components in L1/L2 keep higher diagonal fractions (0.4–0.5) than alive ones — alive components were remixed, dead ones less so.
- Layer 0 is bimodal in |c| (second mode at 0.6–0.8), the other layers unimodal with a tail.

## 2. Co-CI within a pair

| layer | median r (same-index pairs) | r > 0.9 | r > 0.5 | null: c_fc:i vs random alive down:j, median r / r > 0.5 | Spearman(\|c\|, r) | r > 0.9 given \|c\| > 0.5 | r > 0.9 given \|c\| < 0.2 |
|---|---|---|---|---|---|---|---|
| 0 | 0.92 | 54 % | 85 % | −0.001 / 0.2 % | 0.78 | 96 % | 9 % |
| 1 | 0.89 | 47 % | 87 % | −0.002 / 0.1 % | 0.61 | 81 % | 6 % |
| 2 | 0.81 | 32 % | 80 % | −0.003 / 0.1 % | 0.77 | 78 % | 2 % |
| 3 | 0.52 | 6 % | 52 % | −0.003 / 0.0 % | 0.76 | 31 % | 0 % |

- Same-index pairs co-fire far above chance in every layer; the distribution is a spike at r ≈ 1 plus a long tail (figure, top row). The tail grows with depth: in layer 3 the median pair has r = 0.52.
- **Geometry predicts co-CI strongly** (Spearman 0.6–0.78; scatter in the bottom row): geometrically aligned pairs almost always co-fire, and pairs whose halves have become orthogonal in hidden space (|c| < 0.2) almost never reach r > 0.9. The relation is monotone but not sharp — many pairs with |c| ≈ 0.3 still have r > 0.9. This says the CI function gates the two halves of a *generalized* neuron together even when the shared hidden direction is only a preferred direction of the write/read vectors.
- Consequently the behavioural set (r > 0.9 cluster pairs: 921 / 401 / 342 / 88) and the geometric set (|c| > 0.5: 451 / 126 / 179 / 159) overlap only partly: of the cluster pairs, 47 / 25 / 41 / 57 % have |c| > 0.5.

## 3. CI vs neuron activation

| layer | median Pearson r(a_i, CI c_fc:i) | r(a_i, CI down:i) | r(s_i, CI c_fc:i) | E[CI c_fc \| a_i top 10 %] aligned / unaligned | E[CI \| a_i low] (both) | Spearman(\|c\|, r(a,CI c_fc)) |
|---|---|---|---|---|---|---|
| 0 | 0.18 | 0.19 | 0.37 | 0.70 / 0.03 | 0.03 | 0.55 |
| 1 | 0.21 | 0.21 | 0.39 | 0.91 / 0.04 | 0.03 | 0.54 |
| 2 | 0.20 | 0.19 | 0.38 | 0.95 / 0.08 | 0.03 | 0.56 |
| 3 | 0.15 | 0.19 | 0.33 | 0.88 / 0.05 | 0.03 | 0.58 |

("aligned" = |c| > 0.5, "unaligned" = |c| < 0.2, both halves alive; "low" = 0 ≤ a_i/max < 0.1.)

- **Pearson correlations between CI and the neuron's activation are modest** (median ≈ 0.2; only 6–15 % of components above 0.5; almost none negative). Pearson understates the relation because CI is bounded, mostly near zero, and the activation is heavy-tailed, so the conditional means (figure, rows 2–3) are the better view.
- **E[CI | a_i] is monotone increasing for essentially every alive component** (75–84 % have higher CI in the top activation bins than in the lowest positive bins) — but its *amplitude* is set by geometry: for aligned pairs CI reaches 0.7–0.95 when the neuron is at its maximum, for unaligned pairs it stays at the floor. Both halves of a pair follow the same curve (c_fc and down lines coincide in layers 0–2; in layer 3 the down half tracks the neuron better than the c_fc half).
- **The clean relation is with the component's own input:** E[CI(c_fc:i) | s_i] is a sigmoid-like ramp — CI at the ≈0.03 floor for $s_i \lesssim 0.2\,\max|s_i|$ and for all negative $s_i$, rising to ≈0.95 at the maximum, nearly identical across layers and tight across units (IQR band). So the CI function has learned, for each c_fc component, a soft threshold on that component's own pre-activation, on the positive side only: a component is "important" when it is well into GELU's on-regime. For an aligned component $s_i$ *is* the neuron's pre-activation, which is why aligned pairs' CI tracks $a_i$.
- Because $f_{fc}$ is small, $a_i$ generally mixes many components' contributions, which is why the un-aligned components' CI ignores $a_i$: the neuron they were born on no longer carries their signal.
- Example joint histograms (fourth figure) show the two regimes directly: e.g. L0 c_fc:2179 / down:2179 (|c| 0.69, co-CI 0.98) have CI graded with a_i, while L1 c_fc:1235 (mean CI 0.89, dense) and L2 c_fc:2844 are always-on regardless of a_i and have no aligned down partner (co-CI −0.02 / 0.15).

## Caveats

- Sample statistics over 2.05 M tokens; CI is the continuous clip(preact, 0, 1) as in all F analyses.
- Histogram activation axes are normalised by the per-unit max over the first 320 rows (values beyond fall in the edge bins); this affects only the x-scale, not the conditional means' shape.
- "Neuron activation" is the post-GELU value; its slightly negative range (−0.17) is the leftmost bin, where CI is at the floor.
