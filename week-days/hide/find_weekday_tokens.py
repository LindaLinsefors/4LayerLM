"""Find all GPT-NeoX tokenizer tokens (pile_4l / freqtest47 vocab) that refer to a
weekday, and measure how often each is actually used as one in Pile text.

Candidates were found by scanning the full vocab (50,277 tokens) for full day
names, abbreviations (Mon/Tue/Tues/Wed/Thu/Thur/Thurs/Fri/Sat/Sun, any case) and
the sub-word pieces that weekday spellings tokenize into (e.g. 'wednesday' ->
'wed' + 'nesday'). Generic day/week tokens are listed as "related" for reference.

Usage share, per token: over occurrences in train shard 0 of
danbraunai/pile-uncopyrighted-tok-shuffled (~125M tokens, HF cache), up to
MAX_OCC random occurrences per token:
  * rebuild the word containing the token (join adjacent pieces with no space),
  * full-name usage = the word is a weekday name (+ optional plural s),
  * abbreviation usage = the word is a day abbreviation AND the +-10-token context
    looks like a date (another weekday word, a capitalised month, a time hh:mm,
    or a day number right after it). Heuristic - an estimate, not ground truth.

Writes ../weekday_tokens.csv. ~1-2 min CPU.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from load import load_tokenizer  # noqa: E402

MAX_OCC = 5000
WIN = 10

# (id, group): group = full | fragment | abbrev | related
CANDIDATES = {
    "full": [7216, 26788, 7948, 28266, 8330, 28781, 8216, 28549, 6794, 25897,
             7814, 28007, 6926, 27180, 45999],
    "fragment": [6461, 7131, 7502, 7376, 7023, 4705, 19341, 19004, 5210, 955,
                 2244, 16768, 42538, 9456, 13049, 7184, 8764],
    "abbrev": [1114, 2163, 4200, 9304, 22362, 33995,   # mon
               40915, 50110,                            # tue
               7213, 21091,                             # wed
               38792, 44644, 39623,                     # thu / thur
               2054, 30867, 33228,                      # fri
               2206, 11191, 20794, 22354, 38176,        # sat
               4146, 5101, 13998, 14594, 40686],        # sun
    "related": [1201, 1388, 6258, 15490, 29807, 39045, 1897, 11015, 23264, 41430,
                2129, 11151, 12664, 26477, 3618, 24464, 8849, 29665, 13772, 33022],
}

FULL_RE = re.compile(r"(mon|tues|wednes|thurs|fri|satur|sun)days?")
ABBREV = {"mon", "tue", "tues", "wed", "weds", "thu", "thur", "thurs", "fri", "sat", "sun"}
DAYWORD_RE = re.compile(r"\b(mon|tues?|weds?|thu|thurs?|fri|sat|sun)(day)?s?\b", re.I)
DATE_RE = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\b|\b\d{1,2}:\d\d\b")
NUM_AFTER_RE = re.compile(r"^[.,]?\s*\d{1,2}\b")


def main():
    tok = load_tokenizer("pile_4l")
    pieces = [tok.decode([i]) for i in range(len(tok))]

    path = hf_hub_download("danbraunai/pile-uncopyrighted-tok-shuffled",
                           "data/train-00000-of-02021.parquet", repo_type="dataset")
    rows = np.stack(pq.read_table(path, columns=["input_ids"])["input_ids"].to_numpy(zero_copy_only=False))
    flat = rows.reshape(-1)
    L = rows.shape[1]
    print(f"{flat.size:,} tokens")
    total = np.bincount(flat, minlength=len(pieces))

    rng = np.random.default_rng(0)
    out = []
    for group, ids in CANDIDATES.items():
        for tid in ids:
            pos = np.flatnonzero(flat == tid)
            if len(pos) > MAX_OCC:
                pos = rng.choice(pos, MAX_OCC, replace=False)
            n_full = n_abbr = 0
            words = {}
            for p in pos:
                r0 = p - p % L
                a = b = p
                while a > r0 and not pieces[flat[a]][:1].isspace() and pieces[flat[a - 1]][-1:].isalnum():
                    a -= 1
                while b + 1 < r0 + L and pieces[flat[b + 1]][:1].isalpha() and pieces[flat[b]][-1:].isalpha():
                    b += 1
                word = "".join(pieces[t] for t in flat[a:b + 1]).strip()
                wl = word.lower().rstrip(".")
                words[word] = words.get(word, 0) + 1
                if FULL_RE.fullmatch(wl):
                    n_full += 1
                elif wl in ABBREV:
                    before = "".join(pieces[t] for t in flat[max(r0, a - WIN):a])
                    after = "".join(pieces[t] for t in flat[b + 1:min(r0 + L, b + 1 + WIN)])
                    other_day = any(m.group(0).lower() != wl for m in DAYWORD_RE.finditer(before + " " + after))
                    if other_day or DATE_RE.search(before + after) or NUM_AFTER_RE.match(after):
                        n_abbr += 1
            n = max(len(pos), 1)
            top = sorted(words.items(), key=lambda kv: -kv[1])[:5]
            out.append((tid, pieces[tid], group, int(total[tid]), len(pos),
                        n_full / n, n_abbr / n, (n_full + n_abbr) / n,
                        "; ".join(f"{w} ({c / n:.0%})" for w, c in top)))
            print(f"{tid:6d} {pieces[tid]!r:14} {group:8} {total[tid]:9,} weekday {(n_full + n_abbr) / n:.2f}")

    import csv
    with open(HERE.parent / "weekday_tokens.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["token_id", "token", "group", "count_shard0", "n_sampled",
                    "share_full_name", "share_abbrev_date", "share_weekday", "top_words"])
        for r in out:
            w.writerow([r[0], repr(r[1]), r[2], r[3], r[4], f"{r[5]:.3f}", f"{r[6]:.3f}", f"{r[7]:.3f}", r[8]])


if __name__ == "__main__":
    main()
