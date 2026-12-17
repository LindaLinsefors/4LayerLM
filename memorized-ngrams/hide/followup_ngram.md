## Follow-up: is Lorem ipsum just a chain of bigrams?

**Question.** Lorem ipsum's tokens look unusual. Could a model reproduce it simply by learning each token → next-token transition, a bigram chain, if those tokens hardly occur anywhere else?

**No, on both counts.**

**1. The tokens are not rare.** Counts come from the first 8 training shards of `danbraunai/pile-uncopyrighted-tok-shuffled` (0.998B tokens; `hide/ngram_stats.py`, about 1 min on CPU).

- The tokenizer cuts Lorem ipsum into common sub-word pieces: `'or'`, `'et'`, `','`, `'is'`, `'it'`, `'id'`, `'ore'`, `'a'`, `' do'`, `' e'`, `' am'`. Each occurs 10⁵–10⁷ times per billion tokens in other contexts.
- Even the "exotic" pieces (`' dol'`, `' adip'`, `'sect'`, `' tempor'`, `' aliqu'`) occur 3–45k times, of which only a few hundred are inside Lorem ipsum.
- The text itself appears about 900 times per billion tokens (count of `L`→`orem`). Over the ≈ 52B training tokens (100k steps × 1024 × 512), that is roughly 5×10⁴ sightings.

So the empirical bigram probability $P(x_i \mid x_{i-1})$ is small: median **0.01**, and **none** of the 37 continuation tokens has $P_\text{bi} > 0.5$. One token of context is far from enough. The trigram probability $P(x_i \mid x_{i-2} x_{i-1})$ is already mostly decisive (median 0.67, > 0.5 for 76 % of tokens). The table at the end of this section gives the counts.

**2. The models use far more than the local n-gram.** `hide/context_k.py` gives each model unrelated Pile text (48 tokens, averaged over 8 different prefixes) followed by only the last $k$ snippet tokens, and measures top-1 accuracy on the next snippet token:

| $k$ | 1 | 2 | 3 | 4 | 6 | all |
|---|---|---|---|---|---|---|
| pile_4l, Lorem | 0.03 | 0.13 | 0.25 | 0.32 | 0.47 | 0.96 |
| freqtest47, Lorem | 0.02 | 0.11 | 0.24 | 0.42 | 0.61 | 0.97 |
| pile_4l, all 12 boilerplate | 0.04 | 0.20 | 0.32 | 0.42 | 0.59 | 0.84 |
| freqtest47, all 12 boilerplate | 0.04 | 0.24 | 0.39 | 0.51 | 0.68 | 0.88 |

With a 3-token window the models do *worse* than the data trigram would allow (0.25 vs the trigram's 76 % above 0.5). Even 6 tokens recover only about half of the full-context accuracy.

Recall therefore depends on recognizing over a longer range that the text is Lorem ipsum (or the MIT licence, etc.), not on a sliding local n-gram. A plausible reading is that the many-token context switches the model into a "this is Lorem ipsum" state, and inside that state each next piece becomes predictable. The short-window drop is partly an artifact, since the k-gram follows unrelated prose that argues against the boilerplate. But that is exactly the point: the local n-gram alone does not trigger recall.

freqtest47 extracts more from medium windows ($k$ = 4–6) than pile_4l does, which is consistent with its higher overall memorization score.

![context_k](context_k.png)

Left: per-token probability of the true Lorem token, for the data bigram/trigram (black) and for each model given the last 3 / 6 / all tokens. Right: top-1 accuracy vs $k$ for every boilerplate snippet; Lorem ipsum is drawn bold.

**Lorem ipsum continuation, training-data counts (0.998B tokens):**
