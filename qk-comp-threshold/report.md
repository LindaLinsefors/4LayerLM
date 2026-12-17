# Layer-0 attention through q/k component activations, and thresholding the component-pair interactions

Decomposition **F** (`p-c45e0001`, the corrected-RoPE decomposition) of **sink seed 45** (`t-87f91319`). Every forward here uses the fitted RoPE spectrum, which is F's training-time forward — no broken-RoPE caveat. Scripts in `hide/`: `comp_attn_modal.py` (Modal, A10G, one container per (strength, threshold)) and `plot.py`.

## 1. Attention scores from component activations

F factorizes the layer-0 query and key matrices as $W = \sum_c U_c V_c^\top$ (nn.Linear orientation; $V_c$ = read-in, $U_c$ = write). For the layer-0 attention input $x_i = \mathrm{rms}_1(\mathrm{wte}[t_i])$ (no positional embedding, so this depends on the token only) define the two **component-activation vectors** per position,

$$a^q_c(i) = x_i \cdot V^q_c, \qquad a^k_{c'}(j) = x_j \cdot V^k_{c'}, \qquad c, c' = 1..768 .$$

Then $q_i = \sum_c a^q_c(i)\, U^q_c$ and $k_j = \sum_{c'} a^k_{c'}(j)\, U^k_{c'}$, and the per-head pre-softmax score is *exactly* the bilinear form

$$\mathrm{score}_h(i,j) = \frac{(R_i q_{i,h})\cdot(R_j k_{j,h})}{\sqrt{128}} = \sum_{c,c'} a^q_c(i)\, a^k_{c'}(j)\; S_h(c,c',\,i-j), \qquad S_h(c,c',D) = \frac{(R_D U^q_{c,h})\cdot U^k_{c',h}}{\sqrt{128}},$$

where $S_h(c,c',D)$ is precisely the per-pair, per-head, per-distance map drawn in `components/F/q_dot_k` (RoPE relative-position identity $(R_i u)\cdot(R_j v) = (R_{i-j} u)\cdot v$). The rest of the attention block (sink-slot softmax with `h.0.attn.sinks`, values, `o_proj`) and layers 1–3 are the model's own.

**Verification** (`hide/cache/verify.npz`; 8 Pile rows = 4,096 positions, float64, `torch.backends.cuda.matmul.allow_tf32 = False`):

| comparison | score max abs diff | score RMS diff | KL (nats/token) | max logit diff |
|---|---|---|---|---|
| component form vs. model with $W \to \sum_c U_c V_c^\top$ (the components' sum) | 2.6e-13 | 2.7e-14 | 1.8e-11 | — |
| component form vs. **original** model | 0.074 | 0.013 | 1.2e-5 | 0.22 |

(score RMS over causal pairs = 8.15 logits, max 24.4.) So the component-activation form is the reconstructed-weight model to floating-point precision, and it differs from the original model only through F's parameter-faithfulness error ($\|W - \sum_c U_c V_c^\top\|_F / \|W\|_F = 0.28\%$ for both `h.0.attn.q_proj` and `k_proj`): KL 1.2e-5 nats/token, NLL 2.90223 → 2.90216 on these rows. This floor appears as the leftmost point (threshold 0) of every curve below.

## 2. Thresholding pair interactions

Pair strength = the typical-activation-weighted map of the `q_dot_k` figures, maximized over distance:

$$m_{\text{total}}(c,c') = \max_D \Big| t_c\, t_{c'} \sum_h S_h(c,c',D) \Big| \quad\text{(the "all heads (sum)" panel)}, \qquad m_{\text{head}}(c,c') = \max_{D,h} \big| t_c\, t_{c'}\, S_h(c,c',D) \big| ,$$

and — **the intended variant (user clarification 2026-09-21): the decision is made per head**,

$$\mathrm{keep}_h(c,c') = \Big[\max_D \big| t_c\, t_{c'}\, S_h(c,c',D) \big| \ge \theta\Big],$$

so a pair can stay in one head and be removed from another ("perhead"; the two one-mask-for-all-heads variants "total"/"head" are kept as comparisons). Here $t_c = \sum \mathrm{CI}\cdot a / \sum \mathrm{CI}$ is the typical activation from `components/hide/cache/typical_act_F.npz` (all 768 components of each matrix, dead ones included — the exact identity needs all of them). Given a threshold $\theta$, every pair with $m(c,c') < \theta$ has its term removed from the bilinear form ($\mathrm{keep}(c,c') = 0$); the actual per-token activations $a^q, a^k$ are still used for the surviving pairs. Measured on the first 400 of the shared 4,000 cached Pile rows (204,800 tokens): mean $\mathrm{KL}(P_\text{orig}\,\|\,P_\theta)$ of the next-token distribution, ΔNLL, top-1 agreement. Strength matrices in `hide/cache/strength.npz`, per-token results in `hide/cache/sweep*.npz`.

![KL vs threshold](kl_vs_threshold.png)

![KL vs kept fraction](kl_vs_kept.png)

![KL vs kept fraction, linear axes](kl_vs_kept_linear.png)

For the per-head variant "fraction kept" counts (pair, head) slots out of 6 × 589,824 = 3,538,944.

### Numbers (per-head masks — the main result)

| threshold θ [logits] | (pair, head) slots kept | KL mean | KL median | ΔNLL | top-1 agree |
|---|---|---|---|---|---|
| 0 (all) | 100 % | 1.2e-5 | 5e-6 | −0.0000 | 0.998 |
| 1e-4 | 75.8 % | 0.0059 | 0.0023 | +0.006 | 0.962 |
| 1e-3 | 39.2 % | 0.044 | 0.017 | +0.043 | 0.902 |
| 0.01 | 9.3 % | 0.117 | 0.049 | +0.117 | 0.839 |
| 0.1 | 0.73 % (25,935) | 0.142 | 0.057 | +0.138 | 0.825 |
| 0.3 | 0.14 % (4,810) | 0.178 | 0.068 | +0.172 | 0.808 |
| 1 | 562 slots | 0.278 | 0.103 | +0.270 | 0.768 |
| 3 | 50 slots | 0.527 | 0.249 | +0.521 | 0.672 |
| 5 / 8 | 8 / 5 slots | 0.656 / 0.652 | 0.33 | +0.65 | 0.634 |
| 12 | 2 slots | 3.09 | 2.57 | +3.11 | 0.303 |
| 20 | 0 slots = uniform attention + sink | 6.87 | 6.51 | +6.90 | 0.084 |

### Numbers (one mask for all heads, strength = total; the per-head-max strength definition tracks it within ~10 %)

| threshold θ [logits] | pairs kept | KL mean | KL median | ΔNLL | top-1 agree |
|---|---|---|---|---|---|
| 0 (all 589,824) | 100 % | 1.2e-5 | 5e-6 | −0.0000 | 0.998 |
| 1e-4 | 89.7 % | 0.0027 | 0.0010 | +0.002 | 0.974 |
| 1e-3 | 63.1 % | 0.024 | 0.009 | +0.023 | 0.926 |
| 0.01 | 25.0 % | 0.096 | 0.039 | +0.096 | 0.855 |
| 0.1 | 3.4 % | 0.146 | 0.062 | +0.144 | 0.821 |
| 0.3 | 0.81 % (4,783) | 0.159 | 0.062 | +0.154 | 0.818 |
| 1 | 0.11 % (668) | 0.215 | 0.081 | +0.207 | 0.791 |
| 3 | 70 pairs | 0.459 | 0.214 | +0.452 | 0.693 |
| 8 | 11 pairs | 0.553 | 0.261 | +0.546 | 0.666 |
| 12–20 | 1 pair (q:282 × k:346) | 0.616 | 0.302 | +0.610 | 0.644 |
| (head, 20) | 0 pairs = uniform attention + sink | 6.87 | 6.51 | +6.90 | 0.084 |

Controls (same rows):

| variant | pairs kept | KL mean | ΔNLL | top-1 agree |
|---|---|---|---|---|
| alive × alive pairs only (sample mean CI > 1e-6 on both sides: 386 q × 458 k), no threshold | 30.0 % | 0.073 | +0.069 | 0.872 |
| threshold on alive×alive pairs only, all dead-component pairs kept: θ = 0.01 | 89.2 % | 0.0077 | +0.007 | 0.960 |
| … θ = 0.05 | 76.6 % | 0.029 | +0.028 | 0.922 |
| … θ = 0.2 | 71.4 % | 0.052 | +0.050 | 0.899 |
| … θ = 1 | 70.1 % | 0.134 | +0.127 | 0.845 |
| … θ = 3 | 70.0 % | 0.393 | +0.386 | 0.723 |

### One head at a time

User request: since the right threshold is probably head-specific, sweep the threshold of ONE head with the other five heads left fully intact (`head<h>` variants, 6 × 22 parallel containers; `hide/cache/sweep_singlehead.npz`). "Kept fraction" is of that head's 768×768 pairs.

![KL per head](kl_per_head.png)

| θ | head 0 | head 1 | head 2 | head 3 | head 4 | head 5 |
|---|---|---|---|---|---|---|
| 1e-4 | 0.0011 | 0.0006 | 0.0004 | 0.0008 | 0.0022 | 0.0013 |
| 1e-3 | 0.0089 | 0.0034 | 0.0026 | 0.0060 | 0.0175 | 0.0098 |
| 0.01 | 0.0232 | 0.0102 | 0.0079 | 0.0169 | 0.0416 | 0.0273 |
| 0.1 | 0.0203 | 0.0154 | 0.0155 | 0.0204 | 0.0525 | 0.0297 |
| 1 | 0.0446 | 0.0198 | 0.0421 | 0.0258 | 0.0522 | 0.0661 |
| 3 | 0.0610 | 0.0851 | 0.0690 | 0.0283 | 0.0575 | 0.0943 |
| 8 (1–3 pairs left) | 0.064 | 0.102 | 0.087 | 0.057 | 0.071 | 0.099 |
| 20 (no pairs: uniform attention + sink in this head) | 1.22 | 0.10 | 4.03 | 0.37 | 1.24 | 2.15 |

Per-head role labels from `attention-patherns/sink45_report_h0.md`: heads 0/2/5 = sink-defaulted previous-token heads, head 1 = the context head (sink mass 0.09, n_eff 58), heads 3/4 intermediate.

- **Any single head can be pruned to a handful of pairs for 0.03–0.10 nats.** With the other five heads intact, thresholding one head down to its last 1–3 pairs (θ = 8) costs only 0.06–0.10 nats, and down to 0.1–0.2 % of its pairs (θ = 0.3) 0.02–0.05. The heads differ by a factor ~3: head 2 and head 1 are the cheapest at low θ, **head 4 the most expensive** (0.042 already at θ = 0.01, plateauing at ~0.053 from θ = 0.1 on), head 5 next.
- **The per-head KLs are roughly additive.** Sum of the six single-head KLs at θ = 0.1: 0.154 vs 0.142 for thresholding all six heads jointly (perhead) — no strong interaction between heads' pruning; at θ = 1: 0.251 vs 0.278.
- **Non-monotone segments**: head 0's KL *drops* from 0.023 at θ = 0.01 to 0.020 at θ = 0.05–0.1, head 3's from 0.021 to 0.020 (θ 0.2–0.3), head 4's 0.054 → 0.050 (θ 0.3 → 0.5): removing an additional batch of weak pairs can slightly *undo* the damage of the previous batch (the dropped terms partly cancel each other), which is what one expects when the pair strengths are max-over-distance magnitudes with mixed signs.
- **Removing a head's QK entirely is a different regime**: uniform attention in a previous-token head is catastrophic (head 2: 4.0 nats, head 5: 2.1, heads 0/4: 1.2), while the context head 1 with uniform attention costs only 0.10 nats and head 3 0.37 — the value written by head 1's broad average is nearly what uniform attention would give anyway (its n_eff is already 58). The jump from "1 pair kept" (0.06–0.10) to "no pairs" (0.4–4) is where the single dense locality pair q:282 × k:346 lives: it is the last survivor in every head and by itself holds each head's local profile.

### CI-masked reference line (user request 2026-09-21)

Every KL panel carries a magenta dash-dot horizontal line at the KL of the **CI-masked forward at the two layer-0 q/k sites**: $a_c \to a_c \cdot \mathrm{CI}_c(\text{token})$ for all 768 q and 768 k components, all pairs kept, nothing else in the model changed (this is what the library's masked forward does at a site, restricted to just these two sites). CI = F's own per-token causal importance, clip(preactivation, 0, 1), from `hide/ci_dump_modal.py` (JAX, fitted RoPE, in-job NLL 2.903 → `/data/qk_ci_L0_F.npz` on the volume); KL from `comp_attn_modal.py --mode ci-masked` → `hide/cache/ci_masked.npz`. Same 400 rows.

| mask at L0 q/k | KL | ΔNLL | top-1 agree |
|---|---|---|---|
| continuous CI (the line) | 0.238 | +0.222 | 0.776 |
| binarized CI > 0.1 | 0.236 | +0.221 | 0.777 |

Mean CI over all 768 components: 0.0019 (q), 0.0020 (k); mean number of components with CI > 0.1 per token: 1.55 (q), 1.64 (k). For scale: the one-mask "total" threshold reaches 0.238 at θ ≈ 1.1 (668 pairs at θ = 1 give 0.215, 309 pairs at θ = 1.5 give 0.281); the per-head masks at θ ≈ 0.75; every single-head sweep stays below it until that head has ≤ 3 pairs left; and F's logged all-24-site `kl_ci_masked` is 0.369.

**Per-head CI-masked references** (user request): head h uses $a_c \cdot \mathrm{CI}_c$ scores while the other five heads use the exact component scores (`comp_attn_modal.py --mode ci-masked-heads`, six parallel containers → `hide/cache/ci_masked_heads.npz`); drawn as dash-dot lines in the head's color in `kl_per_head.png` / `kl_per_head_alive.png`:

| head | 0 | 1 | 2 | 3 | 4 | 5 | all six at once |
|---|---|---|---|---|---|---|---|
| KL | 0.036 | 0.023 | 0.030 | 0.023 | 0.052 | 0.055 | 0.238 |
| top-1 agree | 0.927 | 0.927 | 0.929 | 0.924 | 0.895 | 0.901 | 0.776 |

The six single-head values sum to 0.220 vs 0.238 for all heads at once. Against the single-head threshold sweeps: a head's CI-masked KL is reached by its own threshold sweep at roughly θ ≈ 0.3–1 (head 0: 0.031 at θ = 0.3, 0.045 at θ = 1; head 4: 0.054 at θ = 0.2), i.e. at a few hundred to a few thousand surviving pairs, which is where the sweeps reach the cost of the ~1.6-components-per-token CI mask.

**Interactive version:** `kl_per_head_interactive.html` (4.9 MB, self-contained; `hide/build_interactive.py`): one plot with buttons for x quantity (threshold / kept fraction), x scale, y scale, dataset (all components / alive only); all points incl. θ = 0 and no-pairs; per-head and all-heads CI-masked lines; legend click hides/shows a head (curve + its CI line), double-click isolates one; plotly zoom/pan; hover gives θ, kept fraction, KL, top-1 agreement.

## 3. Alive components only (user request 2026-09-21)

Everything in section 2 repeated with **only the alive components** (sample mean CI > 1e-6: 386 q × 458 k = 176,788 pairs; every pair touching a dead component is dropped before thresholding, so θ = 0 is the green control at 0.073 nats — this is the baseline of these curves, not the faithfulness floor). `modal run comp_attn_modal.py --mode sweep --alive-only ...` → `hide/cache/asweep_{main,singlehead}.npz`; `python hide/plot.py alive` → the `*_alive.png` figures. Kept fractions are of the alive pairs (per-head: of the 6 × 176,788 slots).

![KL vs threshold, alive](kl_vs_threshold_alive.png)

![KL vs kept fraction, alive](kl_vs_kept_alive.png)

![KL vs kept fraction, alive, linear axes](kl_vs_kept_linear_alive.png)

| θ | per-head masks: slots kept | KL | one mask ("total"): pairs kept | KL |
|---|---|---|---|---|
| 0 (alive×alive) | 100 % | 0.0727 | 100 % | 0.0727 |
| 1e-3 | 79.4 % | 0.0769 | 93.8 % | 0.0750 |
| 0.01 | 27.2 % | 0.1007 | 63.9 % | 0.0894 |
| 0.05 | 5.7 % | 0.1340 | 22.0 % | 0.1239 |
| 0.1 | 2.4 % | 0.1428 | 10.9 % | 0.1378 |
| 0.3 | 0.45 % | 0.1788 | 2.7 % | 0.1597 |
| 1 | 562 slots | 0.2779 | 668 pairs | 0.2152 |
| 3 | 50 slots | 0.527 | 70 pairs | 0.459 |
| 12 | 2 slots | 3.09 | 1 pair | 0.616 |
| 20 | 0 | 6.87 | 1 pair | 0.616 |

One head at a time, alive only (`kl_per_head_alive.png`), KL. **Here the alive restriction applies to the swept head only** — head h keeps its alive×alive pairs above θ, the other five heads are exact (corrected 2026-09-21 after the user noticed every curve sat above the per-head CI lines: the first version had dropped the dead pairs in all six heads, giving every curve the 0.073 baseline; that run is superseded):

| θ | head 0 | head 1 | head 2 | head 3 | head 4 | head 5 |
|---|---|---|---|---|---|---|
| 0 (this head alive×alive, others exact) | 0.0065 | 0.0088 | 0.0075 | 0.0125 | 0.0418 | 0.0081 |
| 0.01 | 0.0125 | 0.0120 | 0.0100 | 0.0189 | 0.0474 | 0.0158 |
| 0.1 | 0.0206 | 0.0157 | 0.0158 | 0.0206 | 0.0526 | 0.0295 |
| 1 | 0.0446 | 0.0198 | 0.0421 | 0.0258 | 0.0522 | 0.0661 |
| 8 (1–3 pairs left) | 0.064 | 0.102 | 0.087 | 0.057 | 0.071 | 0.099 |
| 20 (no pairs in this head) | 1.22 | 0.10 | 4.03 | 0.37 | 1.24 | 2.15 |
| per-head CI-masked reference | 0.036 | 0.023 | 0.030 | 0.023 | 0.052 | 0.055 |

- Dropping only one head's dead-component pairs costs 0.007–0.013 for heads 0/1/2/3/5 but **0.042 for head 4**; the six single-head dead-pair costs sum to 0.085 vs 0.073 when all six heads lose them at once. Head 4's CI-masked reference (0.052) is likewise the highest.
- From θ ≥ 0.3 upward the alive-only single-head values equal the all-component ones (same surviving pairs).
- Each head's curve crosses its own CI-masked line at: head 0 θ ≈ 0.5 (0.040 vs 0.036), head 1 θ ≈ 2 (0.024 vs 0.023), head 2 θ ≈ 1 (0.042 vs 0.030 — between 0.7 and 1), head 3 θ ≈ 0.5–1 (0.023–0.026 vs 0.023), head 4 θ ≈ 0.1 (0.053 vs 0.052), head 5 θ ≈ 0.7 (0.051 vs 0.055).

![KL per head, alive](kl_per_head_alive.png)

Observations, stated as what the numbers are:

- For θ ≥ 0.3 the alive-only curves coincide with the all-component curves ("total" θ = 0.3: 0.1597 vs 0.1594; θ = 1: 0.2152 vs 0.2152; per-head θ = 1: 0.2779 vs 0.2779): there every surviving pair is alive×alive in both runs, so the two sweeps are the same computation. Between θ ≈ 0.02 and 0.3 the alive-only run is slightly below the all-component run ("total" θ = 0.1: 0.1378 vs 0.1464; θ = 0.05: 0.1239 vs 0.1404).
- Below θ ≈ 0.05 the alive-only curves sit flat at the 0.073 baseline and rise from it: at θ = 0.01 the alive-only "total" run has dropped 36 % of the alive pairs for +0.017 nats over the baseline (0.0894 vs 0.0727); the all-component run at the same θ is at 0.096.
- Single heads, alive only (swept head restricted, others exact; table below): the θ = 0 points are the cost of one head's dead-component pairs alone — 0.007–0.013 for five heads, 0.042 for head 4. Head 4's all-component value at θ = 0.01 (0.042) is therefore almost entirely its dead-pair cost; its alive-pair thresholding adds only +0.006 up to θ = 0.01 and +0.011 up to θ = 0.1.

### Reading the curve (all components; section 2)

- **Per-head vs. one-mask: same curve in kept-fraction, per-head is cheaper per surviving slot at high θ.** Plotted against the fraction of (pair, head) slots kept, the per-head curve lies *below* the one-mask curves everywhere (linear figure: e.g. 0.044 nats at 39 % kept vs ≈ 0.06 interpolated for "total" (0.053 at 44 %, 0.070 at 36 %); 0.117 at 9.3 % vs ≈ 0.13 (0.121 at 16 %, 0.140 at 7 %)) — a per-head decision spends its budget better, as expected. At equal θ, however, per-head KL is slightly *higher* than "total" (0.117 vs 0.096 at θ = 0.01; 0.278 vs 0.215 at θ = 1), because the per-head criterion removes a pair from every head where its own contribution is weak even when the pair's summed-over-heads contribution is strong. The survivors at the top end split across heads: at θ = 12 only two (pair, head) slots remain — q:282 × k:346 in two heads — and that is already far worse (3.1 nats) than the same pair kept in all six heads (0.62), i.e. the dense locality pair acts through all heads at once.
- **There is no "free" region.** KL rises smoothly from the faithfulness floor as soon as any pairs are removed; the log-log slope is roughly $\mathrm{KL} \propto \theta^{0.8}$ from 1e-4 up to ~0.01. Even a threshold of 1e-4 logits (dropping the weakest 10 % of pairs) costs 2.7e-3 nats, 200× the floor.
- **Plateau at 0.1–0.16 nats for θ ≈ 0.02–0.3.** Between keeping 16 % and 0.8 % of the pairs the KL barely moves (0.12 → 0.16 nats, top-1 agreement 0.84 → 0.82). Nearly all of this cost is incurred *below* 0.02: a few thousand strong pairs reproduce layer-0 attention about as well as 100k weak-but-nonzero ones do, once the weak tail is gone.
- **The dead components matter — and they are most of the early cost.** Removing every pair in which either component is dead (mean CI < 1e-6) costs 0.073 nats on its own. Conversely, thresholding only the alive×alive pairs while keeping all dead pairs (purple control) is far cheaper at the same θ: 0.0077 nats at θ = 0.01 (vs 0.096 when dead pairs go too), 0.052 at θ = 0.2 (vs 0.150), 0.134 at θ = 1 (vs 0.215). So up to θ ≈ 0.3 the plateau is mostly the price of the dead components, not of the dropped alive pairs. Dead components have negligible *CI* but not negligible *activation* (the dead-component near-copy floor, component-analasys 2026-08-26): their summed contribution to $q$ and $k$ is a real part of the weight matrix, and F's CI-masked forward (logged `kl_ci_masked` 0.37 over all 24 sites) pays for it everywhere. The two costs are close to additive: alive-only 0.073 + keepdead-θ=1 0.134 = 0.207 vs the measured 0.215 for the full θ = 1 threshold.
- **The top of the hierarchy is the dense pair.** Above θ ≈ 1 the survivors are dominated by the two dense always-on components (q:282, mean CI 0.99, and k:346, mean CI 0.998, both firing on essentially every token): of the 668 pairs at θ = 1, 153 involve one of them, and the single strongest pair q:282 × k:346 (58 logits at typical activation, 5× the runner-up) is the last one standing. That one pair alone keeps KL at 0.62 nats and top-1 agreement at 0.64 — whereas dropping it too (uniform attention over all previous keys plus the sink) is catastrophic (6.9 nats, agreement 0.08). It is the F analogue of pile_4l's q:28 ⟷ k:29 locality bias (`pile-att-L0/report.md`): one bilinear term writes the "attend locally, suppress far" profile that every layer-0 head relies on. The next tier (10–12 logits) is dense × single-token detectors: k:346 with the '\n' / '.' / ' of' / ',' / '-' / ' to' query detectors, and q:282 with the '\n' / '.' / ' (' / ',' key detectors — i.e. the *token-dependent* part of the locality profile is carried by (dense, detector) pairs, and detector × detector pairs (e.g. q:448 '\n' × k:513 '\n' at 9.9, q:260 ',' × k:324 ',' at 4.4) follow.
- **The strength matrix is not low-rank**: singular values fall as 1 : 0.35 : 0.12 : 0.10 : 0.08. The CCDF of strengths (figure, bottom right) is a smooth power-law-ish tail with no gap anywhere, which is why no threshold separates "structure" from "noise".
- The two strength definitions give the same picture; the per-head max keeps fewer pairs at equal θ (a pair whose heads cancel in the sum still counts) and lands at slightly higher KL at equal θ but on the same KL-vs-kept-fraction curve.

### Caveats

- Typical activations $t_c$ are CI-weighted means; for dead components (CI ≈ 0 everywhere) they are ratios of tiny numbers and can be moderate in size, which is why dead pairs are not automatically the weakest ones — 25 % of the pairs kept at θ = 0.01 involve a dead component.
- KL is measured on the first 400 cached rows (204,800 tokens); the medians and p90s (in the sweep caches) show the mean is driven by a heavy tail of tokens (p90 ≈ 3–5× the mean throughout).
- Faithfulness floor 1.2e-5 nats/token is F's, not the components' form: anything at or below it is indistinguishable from the original model.
