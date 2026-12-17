"""Fetch a sample of Pythia's actual training sequences (standard Pile, preshuffled).

EleutherAI/pile-standard-pythia-preshuffled = one flat uint16 token stream split into
30 GB shards; sequence k (2049 tokens) sits at global byte offset 4098*k and was trained
at step k // 1024 (batch = 1024 sequences, 143k steps). We range-request N sequences
spread evenly over the whole run -> hide/cache/tokens.npy  (N, 2049) uint16.

Run: python fetch_tokens.py [N=1024]   (~1 min, local CPU)
"""
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
N_SEQ, SEQ_BYTES, SHARD_BYTES = 146_432_000, 4098, 30_000_000_000
BASE = "https://huggingface.co/datasets/EleutherAI/pile-standard-pythia-preshuffled/resolve/main/"
OUT = Path(__file__).parent / "cache" / "tokens.npy"


def get(shard, a, b):
    url = BASE + f"document-{shard:05d}-of-00020.bin"
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(req, timeout=60).read()
            assert len(data) == b - a
            return data
        except Exception:
            if attempt == 4:
                raise


def fetch(k):
    start, end = k * SEQ_BYTES, (k + 1) * SEQ_BYTES
    s0, s1 = start // SHARD_BYTES, (end - 1) // SHARD_BYTES
    if s0 == s1:
        data = get(s0, start % SHARD_BYTES, end - s0 * SHARD_BYTES)
    else:  # sequence straddles a shard boundary
        data = get(s0, start % SHARD_BYTES, SHARD_BYTES) + get(s1, 0, end - s1 * SHARD_BYTES)
    return np.frombuffer(data, np.uint16)


seq_ids = ((np.arange(N) + 0.5) * N_SEQ / N).astype(np.int64)
with ThreadPoolExecutor(16) as pool:
    tokens = np.stack(list(pool.map(fetch, seq_ids)))
OUT.parent.mkdir(parents=True, exist_ok=True)
np.save(OUT, tokens)
np.save(OUT.with_name("seq_ids.npy"), seq_ids)
print(tokens.shape, "train steps", seq_ids[0] // 1024, "...", seq_ids[-1] // 1024)
