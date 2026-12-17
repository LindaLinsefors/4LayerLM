# Memorized n-grams: pile_4l vs freqtest47

**Question.** Which word-exact texts — sayings, famous quotes, scripture, nursery rhymes, boilerplate — have the two 4-layer Pile models memorized? These are texts whose continuation can't be worked out from grammar or context; you have to know them by heart.

**Models.**
- **pile_4l** is `t-9d2b8f02`, the paper's target model: tied embeddings, no sinks.
- **freqtest47** is `t-freqtest47`, Linda's own sink-model pretrain: untied head, learned attention sinks, and its learned RoPE spectrum (via `load.load_sink(47)`).

Both saw the same training budget, 100k steps × 1024 × 512 tokens of the Pile, so any difference comes from architecture and seed.

## Method

The probe set has 117 snippets in 6 categories (`hide/snippets.py`). Each one is written `cue|continuation`, with continuations from 1 to 37 tokens. The model reads $[\texttt{<|endoftext|>}, x_1, \dots, x_n]$ (document start, no framing text), and only the continuation tokens $x_i$, $i > n_\text{cue}$, are scored:

- **teacher-forced top-1 accuracy**: $\text{acc} = \frac{1}{|C|}\sum_{i\in C} [\arg\max_v p(v \mid x_{<i}) = x_i]$. This is the main measure. "Memorized" means acc ≥ 0.8 and "partial" means 0.5 ≤ acc < 0.8.
- **greedy exact match**: decode greedily from the cue alone and count how many continuation tokens come out right before the first mismatch. This is a strict test, because one early slip ends the count.
- **gain** $= \frac{1}{|C|}\sum_{i\in C} \big[\ln p(x_i \mid x_{<i}) - \ln p(x_i \mid \texttt{EOS}, x_{i-1})\big]$ in nats/token. It measures how much the full context helps compared with the previous token alone. It is large (≈ +4.4) for nearly every snippet, so it shows the model uses context but does not separate memorized from unmemorized snippets. Accuracy is the informative column.

Compute: `hide/compute.py`, about 15 s on CPU, writes `hide/cache/results.json`. `hide/report.py` then renders this report and `memorization.png`.

## Findings

1. **Boilerplate is memorized nearly verbatim by both models** (mean acc 0.87 / 0.93). This covers Lorem ipsum, the MIT, BSD, GPL and Apache license texts, "The authors declare that they have no competing interests", the Creative Commons open-access line, and "All rights reserved". Most greedy breaks here are *formatting*, not memory failures: inside license texts the models predict a line break (`↵`) where the real file wraps, e.g. Apache "…(the "License");↵you may not use…". The one real slip in Lorem ipsum is `elit,` vs `elit.`, and both variants are common on the web. These texts occur thousands of times in the Pile, and that is the regime where a 67M model memorizes reliably.

2. **Famous non-boilerplate text is mostly not memorized.**
   - Mean accuracy is only 0.2–0.5 per category.
   - Only 10 (pile_4l) and 14 (freqtest47) of the 105 non-boilerplate snippets reach acc ≥ 0.8. Both models get "Better late than never", "Actions speak louder than words", "You can't have your cake and eat it too", "The quick brown fox jumps over the lazy dog", "You hit the nail on the head", "barking up the wrong tree", "Congress shall make no law respecting an establishment of religion" and "Life, liberty and the pursuit of happiness".
   - 21 snippets get *zero* continuation tokens right from either model, among them "See you later, alligator", "Ignorance is bliss", "Haste makes waste", "To be, or not to be, that is the question", "Elementary, my dear Watson", "Luke, I am your father", "Winter is coming" and "Tyger Tyger, burning bright". On short cues the models usually fall back on a generic continuation (`Ignorance is` → ` a`).
   - Long literary passages (Austen, Tolstoy, Poe, Orwell, Gettysburg, the Pledge) come out as fluent paraphrase-like guesses. Function words are right, but most content words are wrong: Gettysburg "our fathers brought forth on this continent" → `, family were us a day`. Some salient chunks do survive, e.g. "…all men are … equal", where the models even jump ahead and predict `equal` at `created`.

3. **Memorization is chunky, not sequential.** A model often knows a late piece of a quote without knowing the piece before it. "See you later, alligator" fails even on the second half of the word: after ` all` the next prediction is ` the`, not `igator`.

4. **freqtest47 memorizes measurably more than pile_4l.**
   - Mean accuracy is 0.46 vs 0.37.
   - Per snippet, freqtest47 is better on 40, worse on 15, and tied on 62. A sign test gives p = 0.001.
   - The gap is clearest on mid-frequency civic and pop-culture items. freqtest47 alone fully reproduces "We hold these truths to be self-evident, that all men are created equal" (6/6 greedy; pile_4l 0/6), "Live long and prosper", "Space: the final frontier", "Once in a blue moon" and "piece of cake". It also has much higher confidence on the shared hits (e.g. "Actions speak louder…" p 0.93 vs 0.70).
   - The training data and budget are the same, so the difference has to come from architecture (untied output head, attention sinks, learned RoPE) or seed. With one model of each kind this cannot be split between the two.

**Caveats.**
- Every snippet starts right after `<|endoftext|>` with no framing. In the Pile, quotes usually appear mid-text, often after a quotation mark or an attribution, so these numbers are a lower bound on recall in natural contexts.
- Tokenization makes continuation lengths uneven. A rare word such as "expialidocious" costs four tokens.
- The verdict cuts (0.8 / 0.5) are round numbers, not principled thresholds.
