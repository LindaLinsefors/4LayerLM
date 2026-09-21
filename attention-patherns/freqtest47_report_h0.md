# Layer-0 attention patterns of the freqtest47 model

**Model:** `t-freqtest47` — Linda's own 100k-step replication pretrain of the sink-model
recipe (4L Pile model with untied head and one learned zero-value attention-sink logit per
head; identical config to sink seed 45 = `t-87f91319` except training seed 47; see
`own-pretrain/`). Loaded with `load.load_sink(47)`, which installs the **exact learned RoPE
spectrum** from the run's own `inv_freq_trajectory.npz` (the safetensors export drops the
trained inv_freq) — unlike seeds 45/46 this is the training-time spectrum, not a numerical
fit, so these attention patterns are trustworthy at all ranges with no fitting caveat.

**Data / method:** the first 1000 cached Pile rows (`context-loss/hide/cache/pile_rows.pt`),
truncated to the 512-token context. Layer 0's attention input is exactly
$x_i = \mathrm{rms}_1(W_E[t_i])$ (pre-norm, first block), so per-head attention is recomputed
directly, including the sink slot (GPT-OSS convention): with per-head logits
$\ell_{ij} = q_i\cdot k_j/\sqrt{128}$ and the learned scalar $s_h$,

$$A_{ij} = \frac{e^{\ell_{ij}}}{e^{s_h} + \sum_{j'\le i} e^{\ell_{ij'}}},\qquad
A_{i,\mathrm{sink}} = \frac{e^{s_h}}{e^{s_h} + \sum_{j'\le i} e^{\ell_{ij'}}} .$$

The sink column is dropped before the value average, so sink mass = attention paid to zero.
Compute: `hide/compute.py 47` → `hide/cache/l0_attn_stats_freqtest47.npz` and
`hide/ov_compute.py 47` → `hide/cache/ov_stats_freqtest47.npz`; figures/tables:
`hide/report_freqtest47.py`.
All positions kept (EOS included); token-level stats use query positions ≥ 64 and, for
received mass, keys with a full 64-query following window.

## Head summary

| head | sink logit $s_h$ | mean sink mass (qpos ≥ 64) | mean content mass | mean $n_\mathrm{eff}$ | content share $d\le 8$ | $d\le 32$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.49 | 0.878 | 0.121 | 1.6 | 0.91 | 0.97 |
| 1 | 3.28 | 0.845 | 0.153 | 2.5 | 0.73 | 0.94 |
| 2 | 3.12 | 0.870 | 0.129 | 2.1 | 0.80 | 0.93 |
| 3 | 2.59 | 0.095 | 0.891 | 61.7 | 0.26 | 0.58 |
| 4 | 2.44 | 0.891 | 0.108 | 1.6 | 0.92 | 0.97 |
| 5 | 2.47 | 0.716 | 0.269 | 8.4 | 0.30 | 0.54 |

$n_\mathrm{eff} = e^H$ of the full (keys + sink) distribution; content share = fraction of
non-sink mass within query−key distance $d$.

**The same three-way structure as sink seed 45 appears, with the roles dealt to different
heads** (45: heads 0/2/5 previous-token, 1 context, 3/4 intermediate):

- **Heads 0, 1, 2, 4 — sink-defaulted previous-token heads, parked in the sink 85–89% of
  the time.** Heads 0 and 4 are the purest ($n_\mathrm{eff} \approx 1.6$, 91–92% of content
  within $d \le 8$); heads 1 and 2 are the same family slightly broadened
  ($n_\mathrm{eff}$ 2.5 / 2.1, 73% / 80% within $d \le 8$). All four act as *conditional
  bigram heads*: for most tokens they write ~nothing (sink), and wake up on specific
  trigger tokens (tables below).
- **Head 3 — the context head.** Only 0.10 mean sink mass, $n_\mathrm{eff} \approx 62$, and
  the flattest distance profile (58% of content within $d \le 32$, measurable mass at
  $d > 256$). The one L0 head that reads broadly by default — the exact analogue of seed
  45's head 1 (0.09 sink, $n_\mathrm{eff} \approx 58$).
- **Head 5 — intermediate.** Sink mass 0.72, $n_\mathrm{eff} \approx 8.4$, medium-range
  profile (only 54% of content within $d \le 32$ — flatter than the bigram heads).
  This seed has one intermediate head where seed 45 had two.

## Spread of sink mass across individual queries

![per-query sink mass histograms](freqtest47-figs/l0_sink_mass_query_hist.png)

![per-query sink mass histograms, linear y](freqtest47-figs/l0_sink_mass_query_hist_linear.png)

Same data twice: log y (top; shows the tails) and linear y (bottom, per-head y scale;
shows where the bulk actually sits). Distribution of $A_{i,\mathrm{sink}}$ over all ~448k individual
queries (positions ≥ 64; log y, bin width 0.01). Tail fractions:

| head | P(sink < 0.1) | P(sink < 0.5) | P(sink > 0.9) | P(sink > 0.98) |
|---:|---:|---:|---:|---:|
| 0 | 0.000 | 0.041 | 0.618 | 0.225 |
| 1 | 0.000 | 0.008 | 0.388 | 0.000 |
| 2 | 0.000 | 0.018 | 0.516 | 0.008 |
| 3 | 0.699 | 0.997 | 0.000 | 0.000 |
| 4 | 0.000 | 0.006 | 0.607 | 0.035 |
| 5 | 0.001 | 0.120 | 0.067 | 0.000 |

The means hide very different shapes:

- **Heads 0, 2, 4**: the bulk sits in a sharp peak at 0.93–0.98 with a hard upper edge just
  below 1 (the $d{=}1$ key is always present, so a little always leaks to the previous
  token), and the low-sink side is a long, roughly exponential tail — 0.6–4% of queries
  below 0.5, essentially none below 0.1. The tail is the conditional-bigram behavior: the
  rare woken-up queries pull most of their mass out of the sink, but there is no separate
  low-sink mode.
- **Head 1** is the same shape shifted slightly down: peak at ~0.92 and — despite the
  largest sink logit in the layer — **no queries at all above 0.98**: its previous-token
  leak is always a bit larger than the purest heads'.
- **Head 3** is the mirror image: peak at 0.02–0.06, monotone decay, P(sink < 0.5) = 0.997
  and nothing above 0.9 at these positions — the high-sink behavior it shows in the
  position plot lives entirely in the early-context transient, which is excluded here.
- **Head 5** has a main lobe at ~0.82 with a fat low-side tail (12% of queries below 0.5,
  only 7% above 0.9) — a genuine mixture of engagement levels, the closest this seed comes
  to seed 45's broad head 3.

## Is it position dependent?

![sink mass vs position](freqtest47-figs/l0_sink_mass_vs_position.png)

Mostly **no** — with two systematic exceptions:

1. **Very early positions.** At $i = 0$ the only choices are self and sink; all heads put
   0.69–0.99 on the sink there (head 3: 0.69 → it self-attends with the rest). Head 3's sink
   mass then decays quickly (0.58 at $i{=}1$, 0.31 at $i{=}8$,
   0.16 at $i{=}32$) as real context accumulates: the sink acts exactly as
   designed, absorbing mass while there is nothing to attend to yet.
2. **A slow drift in head 5** (and mildly head 3): head 5 falls from 0.77
   (positions 64–128) to 0.69 (384–511), head 3 from
   0.11 to 0.09 — longer context gives
   the medium/long-range heads more worth attending to, so they leave the sink slightly
   more often. Heads 0, 1, 2, 4 are flat to < 0.01 over the same span.

There is **no residual position-0 attention sink**: mass on key 0 from queries ≥ 64 is
≤ 0.006 in every head (≤ 0.0001 in the four bigram heads). The built-in sink slot fully
replaces the emergent first-token sink of the original pile_4l model (which parked 20–30%
per head on key 0 in its layers 2–3, per `endoftext-pos0/`) — replicating the seed-45
finding on an independently trained model.

## Distance profile

![offset profile](freqtest47-figs/l0_offset_profile.png)

Mean mass at distance $d$ (conditional on the query having a key at that distance). Five of
six heads peak at **$d = 1$** — layer 0 is previous-token-flavored across the board — with
very different decay rates: the bigram heads fall ~2 orders of magnitude by $d \approx 10$,
while head 3 decays roughly like a power law and still has ~3e-04 mean mass
per key at $d \approx 448$ (times ~hundreds of far keys — that's where its
$n_\mathrm{eff} \approx 62$ lives). **Head 3 is also the exception at $d = 0$**: its
self-attention (0.048) *exceeds* its $d{=}1$ mass (0.029) — in
every other head self-attention is weak. Head 5's tail is nearly as fat as head 3's beyond
$d \approx 100$ (its medium-range character), without the broad plateau at small $d$.

![logit offset profile](freqtest47-figs/l0_offset_logits.png)

The same profile in **pre-softmax logit** units, $\langle \ell_{i,i-d}\rangle$ with
$\ell_{ij} = q_i\cdot k_j/\sqrt{128}$ (linear y — logits can be negative), with each
head's sink logit $s_h$ dotted in its color. This is the comparison the softmax actually
makes: a single key at distance $d$ beats the sink where its logit exceeds the dotted line
($A_{ij}/A_{i,\mathrm{sink}} = e^{\ell_{ij} - s_h}$). As in seed 45: **no head's
mean logit reaches its sink logit at any distance** — even head 3's $d{=}1$ mean
(0.76) sits almost two logits below its $s_3 = 2.59$.
The heads escape the sink in the same two ways: **head 3 by aggregation** — its logits decay
so slowly (still ≈ +0.5 at $d \approx 10$, only ≈ −4 at $d \approx 500$) that hundreds of
keys sum to far more than the single sink term — and the **bigram heads 0/1/2/4 by
fluctuations**: their mean logits plunge to −9…−11 at range (far keys are actively
suppressed, guaranteeing the sink wins by default) and even their $d{=}1$ means are
−0.3…−1.3, so all their content attention comes from rare specific query/key token pairs
whose logits spike far above $s_h$ — the exponential low-sink tail of the query histograms
above. Head 5 sits between the regimes ($d{=}1$ mean -1.99 — the lowest
in the layer, matching its weak previous-token peak — decaying to only ≈ −6 at range).

## Which query tokens attend to content vs mostly sink?

![token sink histograms](freqtest47-figs/l0_token_sink_hist.png)

Per-query-token mean sink mass over the 232 token ids with ≥ 200 occurrences at
positions ≥ 64. The split is again strikingly **syntax vs prose**:

**Lowest sink mass (these tokens' queries actually search the context) — all-head mean:**

| token | count | h0 | h1 | h2 | h3 | h4 | h5 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `'}'` | 1210 | 0.72 | 0.50 | 0.64 | 0.03 | 0.89 | 0.39 | 0.53 |
| `'="'` | 601 | 0.64 | 0.73 | 0.72 | 0.06 | 0.68 | 0.39 | 0.54 |
| `'>'` | 766 | 0.76 | 0.50 | 0.74 | 0.02 | 0.82 | 0.43 | 0.54 |
| `'\n'` | 17097 | 0.79 | 0.68 | 0.61 | 0.03 | 0.83 | 0.33 | 0.55 |
| `'\t'` | 842 | 0.85 | 0.55 | 0.79 | 0.04 | 0.81 | 0.23 | 0.55 |
| `'{'` | 1315 | 0.77 | 0.66 | 0.81 | 0.04 | 0.82 | 0.22 | 0.55 |
| `'                '` | 296 | 0.81 | 0.53 | 0.81 | 0.05 | 0.82 | 0.40 | 0.57 |
| `'"'` | 957 | 0.67 | 0.57 | 0.78 | 0.03 | 0.85 | 0.52 | 0.57 |
| `');'` | 440 | 0.82 | 0.58 | 0.86 | 0.02 | 0.84 | 0.39 | 0.58 |
| `'    '` | 1189 | 0.84 | 0.58 | 0.83 | 0.04 | 0.85 | 0.37 | 0.59 |
| `' {'` | 486 | 0.83 | 0.64 | 0.82 | 0.04 | 0.80 | 0.38 | 0.59 |
| `' to'` | 5300 | 0.46 | 0.80 | 0.63 | 0.06 | 0.89 | 0.72 | 0.59 |
| `'            '` | 378 | 0.80 | 0.58 | 0.86 | 0.05 | 0.86 | 0.43 | 0.60 |
| `']'` | 392 | 0.61 | 0.63 | 0.84 | 0.04 | 0.90 | 0.57 | 0.60 |
| `'<'` | 677 | 0.85 | 0.77 | 0.71 | 0.02 | 0.88 | 0.34 | 0.60 |
| `'",'` | 225 | 0.68 | 0.62 | 0.81 | 0.04 | 0.90 | 0.53 | 0.60 |
| `'        '` | 710 | 0.88 | 0.58 | 0.85 | 0.04 | 0.87 | 0.38 | 0.60 |
| `';'` | 1048 | 0.79 | 0.67 | 0.81 | 0.04 | 0.83 | 0.46 | 0.60 |
| `'\n\n'` | 567 | 0.83 | 0.74 | 0.73 | 0.03 | 0.92 | 0.36 | 0.60 |
| `'  '` | 1287 | 0.89 | 0.64 | 0.78 | 0.04 | 0.87 | 0.43 | 0.61 |

**Highest sink mass (these tokens ask layer 0 for nothing):**

| token | count | h0 | h1 | h2 | h3 | h4 | h5 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `'<\|endoftext\|>'` | 290 | 0.96 | 0.95 | 0.95 | 0.46 | 0.97 | 0.71 | 0.83 |
| `' F'` | 258 | 0.98 | 0.92 | 0.95 | 0.11 | 0.96 | 0.84 | 0.79 |
| `' P'` | 219 | 0.99 | 0.92 | 0.95 | 0.09 | 0.97 | 0.82 | 0.79 |
| `' S'` | 332 | 0.97 | 0.91 | 0.94 | 0.10 | 0.96 | 0.84 | 0.79 |
| `' L'` | 208 | 0.98 | 0.91 | 0.95 | 0.09 | 0.97 | 0.81 | 0.79 |
| `' C'` | 250 | 0.98 | 0.91 | 0.94 | 0.08 | 0.96 | 0.83 | 0.78 |
| `' M'` | 267 | 0.98 | 0.92 | 0.94 | 0.09 | 0.96 | 0.82 | 0.78 |
| `' just'` | 200 | 0.94 | 0.93 | 0.93 | 0.11 | 0.89 | 0.88 | 0.78 |
| `' p'` | 204 | 0.98 | 0.92 | 0.94 | 0.06 | 0.96 | 0.83 | 0.78 |
| `' T'` | 272 | 0.99 | 0.91 | 0.90 | 0.07 | 0.96 | 0.84 | 0.78 |
| `' only'` | 263 | 0.93 | 0.91 | 0.92 | 0.15 | 0.88 | 0.88 | 0.78 |
| `' s'` | 219 | 0.98 | 0.92 | 0.94 | 0.06 | 0.96 | 0.82 | 0.78 |
| `' more'` | 355 | 0.91 | 0.91 | 0.92 | 0.17 | 0.89 | 0.86 | 0.77 |
| `' such'` | 291 | 0.93 | 0.90 | 0.95 | 0.11 | 0.94 | 0.78 | 0.77 |
| `' data'` | 235 | 0.98 | 0.92 | 0.90 | 0.06 | 0.93 | 0.81 | 0.77 |

- The content-attending queries are **code / math / markup structure tokens**: closing and
  opening delimiters, attribute/equals signs, quotes, indentation runs, tabs and newlines —
  exactly the tokens whose local meaning depends on matching structure earlier in the
  line/expression. Head-specific versions of the same story: head 3's strongest content
  queries are `');'`, `'>'`, `'<'` (0.02–0.03 sink), head 5's are `'{'`, tab and newlines
  (0.22–0.33), head 0's are `' of'` and `' to'` (0.46) — the bigram heads wake on
  collocation-hungry function words as much as on markup.
- The sink-heavy queries are **plain-prose tokens**: single capital letters (initials —
  `' F'`, `' P'`, `' S'`, `' L'`, `' C'`, `' M'`, `' T'`), and common
  adverbs/particles/quantifiers (`' just'`, `' only'`, `' more'`, `' such'`). For ordinary
  running text, layer-0 attention (beyond the previous-token peak) has little to offer,
  and the sink absorbs the mass.
- `'<|endoftext|>'` is the single most sink-heavy query (mean 0.83) —
  at a document start the preceding context is by definition irrelevant, and the built-in sink
  lets every head express that directly (in pile_4l this required the emergent massive-vector
  machinery).

## Which tokens receive a lot of attention?

Received mass = for key $j$, the mean of $A_{j+d,\,j}$ over the following 64 queries
($d = 1..64$; self excluded, key position ≥ 1, full window required). Top 20 by all-head
mean:

| token | count | h0 | h1 | h2 | h3 | h4 | h5 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `'<\|endoftext\|>'` | 287 | 0.017 | 0.011 | 0.042 | 0.248 | 0.008 | 0.113 | 0.073 |
| `'//'` | 224 | 0.001 | 0.006 | 0.005 | 0.033 | 0.002 | 0.008 | 0.009 |
| `' {'` | 464 | 0.003 | 0.006 | 0.004 | 0.022 | 0.005 | 0.007 | 0.008 |
| `' [@'` | 223 | 0.005 | 0.007 | 0.004 | 0.022 | 0.003 | 0.004 | 0.008 |
| `'if'` | 266 | 0.005 | 0.007 | 0.003 | 0.013 | 0.006 | 0.007 | 0.007 |
| `'\n\n'` | 593 | 0.004 | 0.007 | 0.004 | 0.019 | 0.002 | 0.007 | 0.007 |
| `');'` | 437 | 0.002 | 0.007 | 0.002 | 0.016 | 0.004 | 0.008 | 0.007 |
| `'){'` | 221 | 0.017 | 0.005 | 0.004 | 0.007 | 0.002 | 0.004 | 0.006 |
| `'_{'` | 391 | 0.004 | 0.005 | 0.003 | 0.019 | 0.002 | 0.003 | 0.006 |
| `'<'` | 643 | 0.002 | 0.006 | 0.003 | 0.018 | 0.002 | 0.005 | 0.006 |
| `'mathcal'` | 207 | 0.001 | 0.005 | 0.001 | 0.016 | 0.001 | 0.012 | 0.006 |
| `' your'` | 256 | 0.000 | 0.001 | 0.002 | 0.024 | 0.001 | 0.003 | 0.005 |
| `'ref'` | 281 | 0.002 | 0.002 | 0.002 | 0.006 | 0.003 | 0.017 | 0.005 |
| `' $\\'` | 477 | 0.002 | 0.005 | 0.002 | 0.019 | 0.001 | 0.003 | 0.005 |
| `' “'` | 205 | 0.002 | 0.005 | 0.004 | 0.011 | 0.001 | 0.007 | 0.005 |
| `'",'` | 228 | 0.003 | 0.005 | 0.003 | 0.012 | 0.003 | 0.004 | 0.005 |
| `'**'` | 389 | 0.003 | 0.004 | 0.007 | 0.010 | 0.001 | 0.005 | 0.005 |
| `' This'` | 235 | 0.001 | 0.003 | 0.002 | 0.016 | 0.003 | 0.004 | 0.005 |
| `' In'` | 361 | 0.002 | 0.003 | 0.003 | 0.015 | 0.002 | 0.003 | 0.005 |
| `' you'` | 695 | 0.001 | 0.002 | 0.002 | 0.017 | 0.002 | 0.003 | 0.004 |

- **`'<|endoftext|>'` is by far the strongest attention magnet** — the context head 3 gives
  a preceding EOS 0.248 of each following query's mass on
  average (≈ 16× a uniform share of its window), head 5 0.113.
  Even with a built-in sink slot available, the model still marks document boundaries with
  real attention: EOS-as-key is *read* (boundary information), not just used as a parking spot.
  (As a *query*, EOS sinks: 0.96 / 0.95 / 0.95 / 0.46 / 0.97 / 0.71 per head — consistent with `eos-isolation`'s finding
  that L0 reads boundaries while later layers enforce isolation.)
- The other top receivers are again **structure openers**: `'//'`, `' {'`, `' [@'`, `'if'`,
  `'\n\n'`, `');'`, `'){'`, `'_{'`, `'<'`, `'mathcal'` — the left ends of constructions
  whose right ends (the content-attending queries above) need them. Layer 0 looks like a
  **local bracket/construction-matching + previous-token layer**, with head 3 additionally
  supplying broad context. One seed-47 novelty: head 3 also boosts `' your'`/`' you'` and
  sentence openers as receivers — a prose-side antecedent signal absent from seed 45's
  top-20.
- The weakest receivers are mid-word fragments (`'ing'`, `'o'`, `'r'`, `'s'`, single
  letters) — nothing looks back at pieces of words.

## Which tokens — head by head

Per-head versions of the token tables above, heads ordered by **ascending mean sink mass**
(most content-attending first). Same conventions: query-token sink mass over positions ≥ 64
(≥ 200 occurrences), received mass = mean mass from the following 64 queries. Each
head also gets its own distance profile (log–log full range + linear zoom on $d \le 32$),
in attention-mass and in logit units. In the zoom panels the error bars are per-query
quantile bands (thick = p25–p75, thin = p5–p95) — note the distributions are heavily
skewed, so the mean line can sit *outside* the interquartile bar (the mean is dominated by
the strong-attention tail while the median query gets far less), which is exactly the
mean-mass-vs-mean-logit discrepancy discussed above.

### Head 3 — mean sink mass 0.10

**The context head**: sink mass below 0.1 for almost every token; broad distance profile and the only head where self-attention ($d{=}0$) beats $d{=}1$. EOS towers over its receivers (0.248 ≈ 16× uniform), followed by comment/math openers and — unusually — the pronouns `' your'`/`' you'` and sentence openers (`' This'`, `' In'`): prose antecedent reading on top of structure reading.

![head 3 distance profile](freqtest47-figs/l0_offset_h3.png)

![head 3 logit distance profile](freqtest47-figs/l0_offset_logits_h3.png)

**Query tokens with the lowest sink mass** (most content-attending):

| token | count | sink mass |
|---|---:|---:|
| `');'` | 440 | 0.02 |
| `'>'` | 766 | 0.02 |
| `'<'` | 677 | 0.02 |
| `' $'` | 1107 | 0.02 |
| `' &'` | 305 | 0.03 |
| `'}'` | 1210 | 0.03 |
| `' ['` | 391 | 0.03 |
| `' ''` | 234 | 0.03 |
| `'\n'` | 17097 | 0.03 |
| `'\n\n'` | 567 | 0.03 |
| `'\\'` | 1328 | 0.03 |
| `'['` | 414 | 0.03 |
| `' \\'` | 1075 | 0.03 |
| `'"'` | 957 | 0.03 |
| `').'` | 561 | 0.03 |

**Query tokens with the highest sink mass:**

| token | count | sink mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 290 | 0.46 |
| `' out'` | 261 | 0.28 |
| `'y'` | 306 | 0.25 |
| `'ing'` | 271 | 0.25 |
| `'in'` | 399 | 0.24 |
| `' up'` | 224 | 0.23 |
| `'ref'` | 288 | 0.21 |
| `'o'` | 221 | 0.21 |
| `'h'` | 277 | 0.20 |
| `'c'` | 365 | 0.19 |

**Top receiving tokens** (mean mass from the following 64 queries):

| token | count | received mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 287 | 0.248 |
| `'//'` | 224 | 0.033 |
| `' your'` | 256 | 0.024 |
| `' {'` | 464 | 0.022 |
| `' [@'` | 223 | 0.022 |
| `'\n\n'` | 593 | 0.019 |
| `'_{'` | 391 | 0.019 |
| `' $\\'` | 477 | 0.019 |
| `'<'` | 643 | 0.018 |
| `' you'` | 695 | 0.017 |
| `' my'` | 266 | 0.017 |
| `' This'` | 235 | 0.016 |
| `');'` | 437 | 0.016 |
| `'mathcal'` | 207 | 0.016 |
| `' his'` | 349 | 0.016 |

### Head 5 — mean sink mass 0.72

The intermediate medium-range head (sink 0.72, $n_\mathrm{eff}$ 8.4): wakes on **braces, tabs, newlines and indentation**; receivers are EOS (0.113) and LaTeX/code references (`'ref'`, `'mathcal'`) — reference/boundary flavored, and the one head with a clear downward sink drift over the chunk.

![head 5 distance profile](freqtest47-figs/l0_offset_h5.png)

![head 5 logit distance profile](freqtest47-figs/l0_offset_logits_h5.png)

**Query tokens with the lowest sink mass** (most content-attending):

| token | count | sink mass |
|---|---:|---:|
| `'{'` | 1315 | 0.22 |
| `'\t'` | 842 | 0.23 |
| `'\n'` | 17097 | 0.33 |
| `'<'` | 677 | 0.34 |
| `'\n\n'` | 567 | 0.36 |
| `'    '` | 1189 | 0.37 |
| `'        '` | 710 | 0.38 |
| `' {'` | 486 | 0.38 |
| `'}'` | 1210 | 0.39 |
| `'="'` | 601 | 0.39 |
| `');'` | 440 | 0.39 |
| `'                '` | 296 | 0.40 |
| `'{\\'` | 327 | 0.41 |
| `').'` | 561 | 0.42 |
| `'>'` | 766 | 0.43 |

**Query tokens with the highest sink mass:**

| token | count | sink mass |
|---|---:|---:|
| `' up'` | 224 | 0.92 |
| `' out'` | 261 | 0.91 |
| `'ing'` | 271 | 0.90 |
| `' just'` | 200 | 0.88 |
| `' only'` | 263 | 0.88 |
| `'ref'` | 288 | 0.87 |
| `' over'` | 212 | 0.86 |
| `' more'` | 355 | 0.86 |
| `'e'` | 307 | 0.86 |
| `' first'` | 225 | 0.85 |

**Top receiving tokens** (mean mass from the following 64 queries):

| token | count | received mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 287 | 0.113 |
| `'ref'` | 281 | 0.017 |
| `'mathcal'` | 207 | 0.012 |
| `');'` | 437 | 0.008 |
| `'//'` | 224 | 0.008 |
| `' {'` | 464 | 0.007 |
| `'if'` | 266 | 0.007 |
| `' “'` | 205 | 0.007 |
| `'\n\n'` | 593 | 0.007 |
| `').'` | 551 | 0.006 |
| `'}'` | 1224 | 0.006 |
| `' between'` | 277 | 0.005 |
| `' two'` | 288 | 0.005 |
| `'The'` | 509 | 0.005 |
| `'**'` | 389 | 0.005 |

### Head 1 — mean sink mass 0.84

A previous-token head keyed to **closing delimiters and indentation** (`'>'`, `'}'`, indent runs, tab, `'"'`, `');'`); receivers are the matching *openers* (`'if'`, `' [@'`, `'<'`, `'//'`, `' {'`) — local bracket matching. Largest sink logit in the layer ($s_1$ = 3.28) and no query ever exceeds 0.98 sink.

![head 1 distance profile](freqtest47-figs/l0_offset_h1.png)

![head 1 logit distance profile](freqtest47-figs/l0_offset_logits_h1.png)

**Query tokens with the lowest sink mass** (most content-attending):

| token | count | sink mass |
|---|---:|---:|
| `'>'` | 766 | 0.50 |
| `'}'` | 1210 | 0.50 |
| `'                '` | 296 | 0.53 |
| `'\t'` | 842 | 0.55 |
| `'"'` | 957 | 0.57 |
| `');'` | 440 | 0.58 |
| `'        '` | 710 | 0.58 |
| `'    '` | 1189 | 0.58 |
| `'            '` | 378 | 0.58 |
| `')'` | 2648 | 0.61 |
| `'",'` | 225 | 0.62 |
| `'      '` | 245 | 0.63 |
| `']'` | 392 | 0.63 |
| `'){'` | 230 | 0.63 |
| `' {'` | 486 | 0.64 |

**Query tokens with the highest sink mass:**

| token | count | sink mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 290 | 0.95 |
| `' up'` | 224 | 0.93 |
| `' out'` | 261 | 0.93 |
| `' just'` | 200 | 0.93 |
| `' P'` | 219 | 0.92 |
| `' M'` | 267 | 0.92 |
| `' time'` | 267 | 0.92 |
| `' s'` | 219 | 0.92 |
| `' p'` | 204 | 0.92 |
| `' F'` | 258 | 0.92 |

**Top receiving tokens** (mean mass from the following 64 queries):

| token | count | received mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 287 | 0.011 |
| `'if'` | 266 | 0.007 |
| `' [@'` | 223 | 0.007 |
| `'\n\n'` | 593 | 0.007 |
| `');'` | 437 | 0.007 |
| `'<'` | 643 | 0.006 |
| `'//'` | 224 | 0.006 |
| `' {'` | 464 | 0.006 |
| `' ('` | 2985 | 0.006 |
| `' ['` | 391 | 0.006 |
| `'('` | 1861 | 0.005 |
| `'{\\'` | 337 | 0.005 |
| `'['` | 376 | 0.005 |
| `'){'` | 221 | 0.005 |
| `' “'` | 205 | 0.005 |

### Head 2 — mean sink mass 0.87

Wakes on **newlines, `' to'` and closing braces**; its receivers are almost all **indentation runs** and `'**'` — a line-start/indentation-structure head.

![head 2 distance profile](freqtest47-figs/l0_offset_h2.png)

![head 2 logit distance profile](freqtest47-figs/l0_offset_logits_h2.png)

**Query tokens with the lowest sink mass** (most content-attending):

| token | count | sink mass |
|---|---:|---:|
| `'\n'` | 17097 | 0.61 |
| `' to'` | 5300 | 0.63 |
| `'}'` | 1210 | 0.64 |
| `' into'` | 236 | 0.68 |
| `' on'` | 1333 | 0.69 |
| `'/'` | 1538 | 0.71 |
| `'<'` | 677 | 0.71 |
| `'="'` | 601 | 0.72 |
| `'\n\n'` | 567 | 0.73 |
| `' -'` | 1394 | 0.73 |
| `'.,'` | 341 | 0.73 |
| `'>'` | 766 | 0.74 |
| `'?'` | 481 | 0.74 |
| `','` | 12929 | 0.77 |
| `' +'` | 631 | 0.77 |

**Query tokens with the highest sink mass:**

| token | count | sink mass |
|---|---:|---:|
| `' In'` | 343 | 0.97 |
| `' F'` | 258 | 0.95 |
| `' This'` | 233 | 0.95 |
| `'<\|endoftext\|>'` | 290 | 0.95 |
| `' The'` | 1014 | 0.95 |
| `' L'` | 208 | 0.95 |
| `' P'` | 219 | 0.95 |
| `' such'` | 291 | 0.95 |
| `' C'` | 250 | 0.94 |
| `'j'` | 212 | 0.94 |

**Top receiving tokens** (mean mass from the following 64 queries):

| token | count | received mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 287 | 0.042 |
| `'**'` | 389 | 0.007 |
| `'                '` | 277 | 0.006 |
| `'   '` | 437 | 0.006 |
| `'        '` | 721 | 0.006 |
| `'            '` | 377 | 0.005 |
| `'    '` | 1169 | 0.005 |
| `'                        '` | 657 | 0.005 |
| `'      '` | 259 | 0.005 |
| `'//'` | 224 | 0.005 |
| `' [@'` | 223 | 0.004 |
| `'="'` | 574 | 0.004 |
| `'){'` | 221 | 0.004 |
| `' “'` | 205 | 0.004 |
| `'\n\n'` | 593 | 0.004 |

### Head 0 — mean sink mass 0.88

A previous-token head that wakes on **prepositions and word/markup glue** (`' of'`, `' to'`, `'ref'`, `' into'`, `'ing'`, `'='"'`-style attribute glue) — bigram/collocation completion; `'){'` is its one outsize receiver.

![head 0 distance profile](freqtest47-figs/l0_offset_h0.png)

![head 0 logit distance profile](freqtest47-figs/l0_offset_logits_h0.png)

**Query tokens with the lowest sink mass** (most content-attending):

| token | count | sink mass |
|---|---:|---:|
| `' of'` | 7142 | 0.46 |
| `' to'` | 5300 | 0.46 |
| `'ref'` | 288 | 0.53 |
| `' into'` | 236 | 0.56 |
| `'ing'` | 271 | 0.58 |
| `']'` | 392 | 0.61 |
| `' from'` | 948 | 0.62 |
| `'="'` | 601 | 0.64 |
| `'/'` | 1538 | 0.64 |
| `' out'` | 261 | 0.65 |
| `'type'` | 296 | 0.65 |
| `' by'` | 1280 | 0.66 |
| `'"'` | 957 | 0.67 |
| `' with'` | 1740 | 0.67 |
| `' as'` | 1315 | 0.68 |

**Query tokens with the highest sink mass:**

| token | count | sink mass |
|---|---:|---:|
| `' T'` | 272 | 0.99 |
| `' P'` | 219 | 0.99 |
| `' C'` | 250 | 0.98 |
| `' L'` | 208 | 0.98 |
| `' F'` | 258 | 0.98 |
| `' M'` | 267 | 0.98 |
| `' p'` | 204 | 0.98 |
| `' data'` | 235 | 0.98 |
| `' In'` | 343 | 0.98 |
| `' A'` | 341 | 0.98 |

**Top receiving tokens** (mean mass from the following 64 queries):

| token | count | received mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 287 | 0.017 |
| `'){'` | 221 | 0.017 |
| `' used'` | 245 | 0.005 |
| `' [@'` | 223 | 0.005 |
| `'if'` | 266 | 0.005 |
| `' between'` | 277 | 0.005 |
| `' such'` | 285 | 0.004 |
| `' F'` | 258 | 0.004 |
| `'_{'` | 391 | 0.004 |
| `'^'` | 386 | 0.004 |
| `'\n\n'` | 593 | 0.004 |
| `' use'` | 293 | 0.003 |
| `'**'` | 389 | 0.003 |
| `'",'` | 228 | 0.003 |
| `' so'` | 278 | 0.003 |

### Head 4 — mean sink mass 0.89

The most sink-parked head (0.89). Wakes weakly on **attribute/link markup** (`'="'`, `'](#'`) and a few content nouns; receivers are code-condition openers (`'if'`, `' {'`, `'type'`) at small mass — a mostly-idle conditional head.

![head 4 distance profile](freqtest47-figs/l0_offset_h4.png)

![head 4 logit distance profile](freqtest47-figs/l0_offset_logits_h4.png)

**Query tokens with the lowest sink mass** (most content-attending):

| token | count | sink mass |
|---|---:|---:|
| `'="'` | 601 | 0.68 |
| `'](#'` | 201 | 0.73 |
| `' time'` | 267 | 0.77 |
| `' have'` | 849 | 0.79 |
| `'1'` | 1949 | 0.79 |
| `' {'` | 486 | 0.80 |
| `'''` | 500 | 0.80 |
| `'9'` | 299 | 0.81 |
| `'ing'` | 271 | 0.81 |
| `' of'` | 7142 | 0.81 |
| `'\t'` | 842 | 0.81 |
| `'//'` | 207 | 0.81 |
| `'0'` | 1488 | 0.81 |
| `'6'` | 325 | 0.82 |
| `''s'` | 700 | 0.82 |

**Query tokens with the highest sink mass:**

| token | count | sink mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 290 | 0.97 |
| `' L'` | 208 | 0.97 |
| `' P'` | 219 | 0.97 |
| `' In'` | 343 | 0.97 |
| `' T'` | 272 | 0.96 |
| `' F'` | 258 | 0.96 |
| `' S'` | 332 | 0.96 |
| `' C'` | 250 | 0.96 |
| `' p'` | 204 | 0.96 |
| `' This'` | 233 | 0.96 |

**Top receiving tokens** (mean mass from the following 64 queries):

| token | count | received mass |
|---|---:|---:|
| `'<\|endoftext\|>'` | 287 | 0.008 |
| `'if'` | 266 | 0.006 |
| `' {'` | 464 | 0.005 |
| `' there'` | 329 | 0.005 |
| `'type'` | 285 | 0.004 |
| `');'` | 437 | 0.004 |
| `' It'` | 211 | 0.004 |
| `' [@'` | 223 | 0.003 |
| `' if'` | 300 | 0.003 |
| `' ='` | 1160 | 0.003 |
| `'",'` | 228 | 0.003 |
| `';'` | 1010 | 0.003 |
| `'ref'` | 281 | 0.003 |
| `' This'` | 235 | 0.003 |
| `'   '` | 437 | 0.003 |


## Do the sink-heavy heads compensate with a large OV circuit?

**Yes — the seed-45 finding replicates cleanly.** Per head, define the actual residual
write of query $i$ (the sink slot contributes exactly zero value):

$$w_i^h = W_O^h \sum_{j\le i} A_{ij}\, v_j,\qquad
\lVert w_i^h\rVert \;\lesssim\; c_i \cdot \max_j \lVert W_O^h v_j\rVert,
\qquad c_i = 1 - A_{i,\mathrm{sink}} .$$

| head | top OV $\sigma_1$ | $\lVert W_O^h W_V^h\rVert_F$ | mean $\lVert W_O^h v_j\rVert$ | mean $c_i$ | median $\lVert w\rVert$ | mean $\lVert w\rVert$ | p99 $\lVert w\rVert$ | mean $\lVert w\rVert$ at $c\approx 0.5$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.51 | 2.94 | 2.09 | 0.12 | 0.07 | 0.20 | 1.33 | 0.94 |
| 1 | 0.99 | 3.30 | 3.44 | 0.15 | 0.19 | 0.23 | 0.84 | 0.68 |
| 2 | 0.84 | 2.87 | 2.54 | 0.13 | 0.13 | 0.18 | 0.84 | 0.73 |
| 3 | 0.32 | 0.65 | 0.89 | 0.89 | 0.60 | 0.61 | 0.84 | 0.38 |
| 4 | 0.63 | 3.12 | 2.50 | 0.11 | 0.13 | 0.20 | 0.94 | 1.03 |
| 5 | 0.60 | 2.06 | 1.56 | 0.27 | 0.13 | 0.16 | 0.67 | 0.28 |

(Reference scale: the residual stream at this point is the raw embedding, mean norm
0.78.)

![OV write norms](freqtest47-figs/l0_ov_write_norms.png)

- **The compensation is real and large.** The sink-heavy bigram heads have the biggest OV
  circuits in the layer: per-key write norm $\lVert W_O^h v_j\rVert$ averages 2.1–3.4 vs
  **0.89 for the context head 3** — a 2.5–4× gap — and the same factor
  shows in the static $\lVert W_O W_V\rVert_F$ (2.9–3.3 vs 0.65).
  The right panel makes it graphic: per unit of content mass the bigram heads write far more
  residual norm than head 3, whose writes are further shrunk by averaging over ~62 keys,
  which partially cancel.
- **And yet, most of the time they still do relatively little.** Median write norms: the
  bigram heads ≈ 0.07–0.19 vs head 3 = 0.60 — the OV
  boost only partially offsets the ~8× smaller typical content mass. Relative to the
  residual stream (norm ≈ 0.78) the bigram heads' typical write
  is a genuine near-no-op, while head 3's typical write is a large fraction of the stream
  norm.
- The two facts together are exactly the **conditional-head design**: a large OV multiplier
  means the head does not need much softmax mass to act, and the sink keeps the head silent
  (write ∝ $c$) the rest of the time. The write norm is almost perfectly linear in content
  mass (right panel), so for these heads the sink fraction *is* the head's activation
  level, with heavy tails: head 0's p99 write (1.33) clearly exceeds anything
  head 3 produces (p99 0.84), and heads 1/2/4's p99s match it — from ~8×
  less content mass. (This is milder than seed 45, where the bigram heads' p99s all beat
  the context head's.)
- **Head 5 is the weakest per unit content mass** (~0.28 at
  $c \approx 0.5$, the flattest line in the right panel): like seed 45's head 3, its
  medium-range attention averages several keys, so even at high content mass its net write
  stays small — the averaging-and-cancelling regime rather than the sharp bigram one.

## Take-aways

1. Layer 0 of freqtest47 spends most of its attention budget on the built-in sink: 5 of 6
   heads park 72–89% of their mass there (learned logits $s_h$ = 2.49, 3.28, 3.12, 2.59, 2.44, 2.47).
2. The sink usage is essentially **token-driven, not position-driven**: profiles are flat in
   query position (except the trivial early-context transient and a mild drift in heads 3/5),
   and per-token sink mass separates syntax tokens (attend) from prose tokens (sink).
3. No emergent pos-0 sink (key-0 mass ≤ 0.006), but **EOS keys still attract outsize genuine
   attention** — boundary reading survives; boundary *parking* moved into the architecture.
4. Head roles: 0/1/2/4 = sink-defaulted previous-token/bigram heads; 3 = broad context head
   (the only head that is mostly *not* in the sink); 5 = medium-range intermediate.
5. The sink-heavy heads carry the **largest OV circuits** (per-key writes 2.5–4× head 3's):
   low-duty-cycle but strong-when-active conditional heads, exactly as in seed 45.
6. **Cross-seed comparison (the point of the replication):** every qualitative seed-45
   finding reproduces on this independently trained model — the three-way head-role split
   (with the roles dealt to different head indices: 45's {0,2,5}/1/{3,4} vs 47's
   {0,1,2,4}/3/5), the syntax-vs-prose sink split, EOS as most-sink-heavy query and
   strongest receiver, the absence of a residual pos-0 sink, sink-escape by aggregation
   (context head) vs fluctuations (bigram heads), and the OV compensation. The head-role
   *counts* differ slightly (four bigram + one intermediate here vs three + two in seed 45).
