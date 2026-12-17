# Which components predict "Lorem ipsum dolor sit amet, …"? (freqtest47, decomposition J)

**Model:** `t-freqtest47` (our own 4L Pile sink LM), run with its learned RoPE spectrum.
**Decomposition:** J = `p-47de0002` (H's recipe, 36,864 subcomponents, causal global-transformer CI function).
**Text:** `<|endoftext|>Lorem ipsum| dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.` We score the 37 tokens after the cue "Lorem ipsum". This is the same snippet as in [report.md](report.md), where freqtest47 reproduces 15 tokens greedily and gets 36/37 right teacher-forced.

![](lorem_components.png)

## Short answer

**No component is specific to Lorem ipsum.** The passage is carried by about 1,500 general-purpose components. They detect "foreign-language / Latin-like text" and "inside an uncommon word". Each one fires on 1–3 % of ordinary Pile tokens. Together they are necessary for the memorized continuation, but you cannot single out a handful of them. Removing all of them destroys the passage (top-1 accuracy 0.97 → 0.16) and costs ordinary Pile text only 0.26 nats/token. Removing any one layer's share costs much less than removing all four layers' shares together.

## 1. The decomposition reproduces the model on this text

Masking every component by its own causal importance (mask $m_c(t) = \mathrm{CI}_c(t)$, no weight-delta term) keeps the memorized passage:

| forward | $\sum_t \log p$ over the 37 tokens | top-1 acc |
|---|---|---|
| clean model | −5.92 | 0.97 |
| all components on (mask 1) | −6.04 | |
| CI mask | −8.04 | 0.97 |
| binarized CI > 0.01 / 0.1 / 0.5 | −6.01 / −7.53 / −8.67 | |

At each position about 820 components have CI > 0.1, out of 36,864. Over the passage, 2,760 components have mean CI > 0.05.

## 2. None of them is Lorem-specific

For each component we compare its mean CI on the passage with its sample mean CI over 2.05M Pile tokens (the 4,000 cached rows; `neuron-alignment/hide/cache/meanci_J.npz`). We split the 2,760 active components by Pile mean CI:

| Pile mean CI | # active comps | interpretation |
|---|---|---|
| ≥ 0.3 | 31 | **dense**: always-on infrastructure |
| 0.03 – 0.3 | 1,215 | **mid**: common features |
| 1e-4 – 0.03 | 1,514 | **selective** |
| < 1e-4 | **0** | (would-be Lorem-specific components) |

The most enriched component (passage CI / Pile mean CI ≈ 600) still fires on ~1,000 Pile tokens. The cached rows contain no Lorem ipsum: the only "orem" token is in "Doremus".

## 3. Group ablations (causal)

Start from each text's own CI mask and set a group's masks to 0 at every position. Panel B compares the passage with 8 control windows of the same length (first 42 tokens of Pile rows 0, 100, …, 700, each with its own CI mask):

| ablated group | # comps | Lorem Δ log p / token | controls Δ log p / token | Lorem top-1 |
|---|---|---|---|---|
| dense | 31 | −0.11 | −1.06 | 0.95 |
| mid | 1,215 | −4.42 | −1.02 | 0.38 |
| **selective** | 1,514 | **−3.94** | **−0.26** | **0.16** |
| selective, attention only | 184 | −0.19 | −0.02 | 0.95 |
| selective, MLP only | 1,330 | −3.39 | −0.24 | 0.35 |
| selective, layer 0 | 494 | −0.26 | −0.04 | 0.97 |
| selective, layer 1 | 113 | −0.02 | −0.00 | 0.97 |
| selective, layer 2 | 401 | −0.37 | −0.02 | 0.92 |
| selective, layer 3 | 506 | −1.50 | −0.10 | 0.89 |
| 20 most enriched | 20 | −0.02 | −0.00 | 0.97 |

Readings:

- **The selective group carries the memorized text.** Its ablation costs 15× more on the passage than on ordinary text. Panel A shows the model still predicts some generic tokens (",", "et", the final ".") but loses the Lorem words.
- **MLPs, not attention.** Selective attention components barely matter; the selective MLP subset accounts for most of the effect.
- **Distributed and redundant across layers.** Ablating the selective components one layer at a time costs $0.26+0.02+0.37+1.50 = 2.15$ nats/token in total. Ablating all four layers together costs 3.94. Each layer's share can be partly compensated by the others, and the knowledge is spread over all of them. Layer 3 matters most.
- **Dense components behave the opposite way.** Removing the 31 always-on components hurts ordinary text (−1.06) far more than the memorized passage (−0.11). The memorized continuation does not need the generic next-token machinery.
- Mid-frequency components are also necessary (−4.4), but they are less specific to the passage (controls −1.0).

## 4. Which components recur, and what they are

**Attribution.** For predicted position $j$ we use

$$a_c(j) = \sum_t \mathrm{CI}_c(t)\,\frac{\partial \log p(x_{j+1})}{\partial m_c(t)}\Big|_{m=\mathrm{CI}},$$

the first-order effect of switching component $c$ off. Single-component attributions are small (mostly < 0.1 nats), and the passage's predictions are confident ($p \approx 0.9$–$1$). So the first-order picture saturates, and the group ablations above are the reliable evidence. A few components still appear among the top selective attributions for many different tokens. A short Pile scan (top-CI contexts over the 4,000 cached rows; fire = CI > 0.1) labels them:

| component | Pile fires / 2.05M | role in the passage | fires in the Pile on (our reading of the top contexts) |
|---|---|---|---|
| L0 `mlp.c_fc`+`down_proj`:1458 (same-index pair) | 40,786 | top-4 selective attribution for 23 (c_fc) / 15 (down) of 37 tokens | non-English word pieces: Dutch, Spanish, French, Chinese, Russian |
| L0 `attn.v_proj`+`o_proj`:439 | 33k / 44k | top-4 for 10 (v) / 18 (o) tokens | foreign names / word pieces (Stellenbosch, Bouillon, Guarnerius del Gesù, 的) |
| L0 `attn.q_proj`+`k_proj`:496 | 15–27k | | Spanish / French text, foreign names |
| L2 `mlp.c_fc`+`down_proj`:711 | 41,982 (c_fc) | top-4 for 8 tokens | mid-word fragments of uncommon words (WikiLeaks, sarcolemma, polyunsaturated) |
| L2 `mlp.down_proj`:1450, L2 `c_fc`:430 | 14k / 37k | ',' after "elit" | Russian / Spanish / Turkish / Czech text |
| L3 `mlp.down_proj`:1435 | 18,417 | " sed" | Latin-like scientific names (Daphnia magna, mycelia, carcinoma) |
| L3 `attn.v_proj`:585 | 26,904 | final "." | Latin/foreign word endings (modus operandi, Baccalaureate, Milagros) |
| L3 `mlp.down_proj`:2359 | 45,741 | "cing" (the passage's hardest subword) | rare word-start fragments in Dutch / English |
| L2 `mlp.c_fc`:1141 | 32,118 | " do" after "sed" | code / math identifiers |
| L3 `mlp.down_proj`:857 | 60,478 | " dol" (first token) | list continuations (", histological," / ", including") |

The individually largest effects are dense components. Single ablations from the CI mask: L1 `c_fc`:2612 costs −14.0 nats over the passage, L3 `c_fc`:992 −10.1, L2 `c_fc`:1249 −8.7. All three fire on essentially every Pile token (Pile mean CI ≈ 0.9–1.0). Removing all 31 dense components *together* costs only −0.11 nats/token on the passage. Removing one of them alone is far worse than removing the whole set. They likely act in cancelling sets: one dense component's write is offset by another's.

**Overall picture:** freqtest47 recalls Lorem ipsum by combining generic "this is Latin / foreign / an unusual word" features, mostly MLP components in all four layers with layer 3 the largest share. In the decomposition, the memorized sequence is a particular *combination* of shared features, not a dedicated circuit.

## Caveats

- One decomposition (J, the H recipe, largely un-neuron-aligned). F/G-style decompositions might split this differently.
- CI > 0 depends on numerical precision (bf16 here, as in training); "active" uses CI > 0.05–0.1.
- The Pile reference set is 2.05M tokens with no Lorem ipsum, so "Pile mean CI" measures generality outside this kind of text.
- Group ablations remove whole components at all positions, including at the cue tokens "Lorem ipsum".

## Files

- `hide/lorem_components_modal.py` — Modal (A10G, ~3 min per mode). Default mode: CI, masked forwards, attributions, top-60 single ablations + Pile scan → `hide/cache/lorem_J.npz`. `--groups hide/cache/lorem_groups.json`: group ablations on the passage + 8 controls → `hide/cache/lorem_J_groups.npz`. `--scan site:c,...`: Pile scan of chosen components → `hide/cache/lorem_J_scan.npz`.
- `hide/lorem_groups.py` builds the groups (local); `hide/lorem_plot.py` makes the figure (local).
