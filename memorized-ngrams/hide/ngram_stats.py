"""Training-data n-gram statistics for the boilerplate snippets (local CPU).

For every continuation token x_i (and the transitions inside the cue, too — the
whole snippet is a chain), count over the first N_SHARDS cached training shards of
danbraunai/pile-uncopyrighted-tok-shuffled (513-token rows; pairs never cross rows):
  uni[t]            total count of token t
  bi[(a, b)]        count of bigram a b
  tri[(a, b, c)]    count of trigram a b c
from which  P_bi(x_i | x_{i-1}) = bi / uni[x_{i-1}]   (approximately: uni counts
include row-final positions) and P_tri(x_i | x_{i-2} x_{i-1}) = tri / bi.

usage: python ngram_stats.py [n_shards]   -> hide/cache/ngram_stats.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
V = 50277
CATS = {"boilerplate"}


def shard(i):
    path = hf_hub_download("danbraunai/pile-uncopyrighted-tok-shuffled",
                           f"data/train-{i:05d}-of-02021.parquet", repo_type="dataset")
    col = pq.read_table(path, columns=["input_ids"]).column("input_ids")
    return np.asarray(col.combine_chunks().flatten(), dtype=np.int64).reshape(-1, 513)


def main():
    n_shards = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    R = json.loads((HERE / "cache" / "results.json").read_text())
    snips = [r for r in R if r["category"] in CATS]
    chains = [r["cue_ids"] + r["cont_ids"] for r in snips]
    bi_keys = {a * V + b for c in chains for a, b in zip(c, c[1:])}
    tri_keys = {(a * V + b) * V + c_ for c in chains for a, b, c_ in zip(c, c[1:], c[2:])}
    firsts = np.array(sorted({k // V for k in bi_keys}))
    bi_arr, tri_arr = np.array(sorted(bi_keys)), np.array(sorted(tri_keys))

    uni = np.zeros(V, np.int64)
    bi = np.zeros(len(bi_arr), np.int64)
    tri = np.zeros(len(tri_arr), np.int64)
    n_tok = 0
    for i in range(n_shards):
        t0 = time.time()
        a = shard(i)
        n_tok += a.size
        uni += np.bincount(a.ravel(), minlength=V)
        p, n = a[:, :-1], a[:, 1:]
        m = np.isin(p, firsts)  # only pairs whose first token is in a snippet
        k2 = p[m] * V + n[m]
        idx = np.searchsorted(bi_arr, k2).clip(0, len(bi_arr) - 1)
        hit = bi_arr[idx] == k2
        np.add.at(bi, idx[hit], 1)
        # trigrams: extend the hit bigram positions by one token where possible
        m3 = np.zeros_like(m)
        m3[:, :-1] = m[:, :-1]
        pp, pn, nn = a[:, :-2][m3[:, :-1]], a[:, 1:-1][m3[:, :-1]], a[:, 2:][m3[:, :-1]]
        k3 = (pp * V + pn) * V + nn
        idx = np.searchsorted(tri_arr, k3).clip(0, len(tri_arr) - 1)
        hit = tri_arr[idx] == k3
        np.add.at(tri, idx[hit], 1)
        print(f"shard {i}: {a.size / 1e6:.0f}M tokens, {time.time() - t0:.0f} s", flush=True)

    bi_d = dict(zip(bi_arr.tolist(), bi.tolist()))
    tri_d = dict(zip(tri_arr.tolist(), tri.tolist()))
    out = []
    for r, c in zip(snips, chains):
        rows = []
        for i in range(1, len(c)):
            a_, b_ = c[i - 1], c[i]
            row = dict(pos=i, cont=i >= len(r["cue_ids"]), tok=b_, prev=a_,
                       uni_prev=int(uni[a_]), uni_tok=int(uni[b_]), bi=bi_d[a_ * V + b_])
            if i >= 2:
                row["bi_pp"] = bi_d[c[i - 2] * V + a_]
                row["tri"] = tri_d[(c[i - 2] * V + a_) * V + b_]
            rows.append(row)
        out.append(dict(text=r["text"], ids=c, rows=rows))
    (HERE / "cache" / "ngram_stats.json").write_text(json.dumps(dict(n_tokens=n_tok, snippets=out)))
    print(f"done: {n_tok / 1e9:.2f}B tokens")


if __name__ == "__main__":
    main()
