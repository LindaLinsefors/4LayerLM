"""Compute causal importance (CI) and component activations for your own text with the public
param-decomp library (https://github.com/goodfire-ai/param-decomp, commit 7b1197d).

    python compute_ci.py "Your text here" [--out ci.npz] [--top 5]

Run it from a checkout of that commit (`uv sync`, or `uv sync --extra cuda` for a GPU),
e.g. `uv run python /path/to/bundle/compute_ci.py ...`. It works on CPU; a GPU is faster.
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from tokenizers import Tokenizer

from param_decomp.core.ci_fn.runtime import evaluate_ci_from_captures
from param_decomp.core.configs import HsdpMeshShape
from param_decomp.core.sharding import batch_axes
from param_decomp.experiments.lm.load_run import ConsumerLayout, open_run
from param_decomp.lm.batch import LMBatchWithDocuments

BUNDLE = Path(__file__).resolve().parent
DATA_ROOT = BUNDLE / "param-decomp-run"
RUN_DIR = DATA_ROOT / "runs/p-2e0f7537"
TOKENIZER = DATA_ROOT / "pretrain_cache/spd-t-9d2b8f02/tokenizer.json"
N_CTX = 512


def load():
    layout = ConsumerLayout(
        mesh=HsdpMeshShape(replicate=1, fsdp=jax.device_count(), tp=1), sharding="owner"
    )
    return open_run(RUN_DIR, None, data_root=DATA_ROOT, layout=layout)


def measure(run, token_ids: np.ndarray) -> tuple[dict, dict]:
    """CI (in [0, 1]) and raw component activations `x @ V`, per site, each [B, T, C].
    `token_ids` is [B, T] with T <= 512, tokenised without BOS as in training."""
    sites = run.placed.model.site_names
    batch_size = token_ids.shape[0]
    # The library's sequence layout loses its batch sharding on a batch of one; pad to two.
    padded = np.concatenate([token_ids, token_ids]) if batch_size == 1 else token_ids

    @jax.jit
    def forward(tokens):
        batch = LMBatchWithDocuments.from_unsegmented_sequences(tokens)
        clean, raw = run.placed.component_activation_forward(
            run.prepared_weights, batch, sites=sites, capture_keys=run.prepared_ci_fn.capture_keys
        )
        ci = evaluate_ci_from_captures(
            run.prepared_ci_fn, clean.captures, clean.conditioning, run.prepared_weights,
            sequence=clean.sequence, remat=False,
        )
        return ({s: ci.lower[s].astype(jnp.float32) for s in sites},
                {s: raw[s].astype(jnp.float32) for s in sites})

    with jax.set_mesh(run.mesh):
        sharding = NamedSharding(run.mesh, P(batch_axes(run.mesh), None))
        ci, act = forward(jax.device_put(jnp.asarray(padded, dtype=jnp.int32), sharding))
    return ({s: np.asarray(v)[:batch_size] for s, v in ci.items()},
            {s: np.asarray(v)[:batch_size] for s, v in act.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--out", type=Path, help="save CI and activations to this .npz")
    parser.add_argument("--top", type=int, default=5, help="components to print per token")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    ids = np.array([tokenizer.encode(args.text).ids[:N_CTX]])
    run = load()
    ci, act = measure(run, ids)
    for t, token_id in enumerate(ids[0]):
        hits = [(float(ci[s][0, t, c]), s, int(c)) for s in ci for c in np.flatnonzero(ci[s][0, t] > 0)]
        hits.sort(reverse=True)
        top = ", ".join(f"{s}:{c} ({v:.2f})" for v, s, c in hits[: args.top])
        print(f"{tokenizer.decode([int(token_id)])!r:>14}  CI>0: {len(hits):4d}  top: {top}")
    if args.out:
        np.savez_compressed(args.out, token_ids=ids,
                            **{f"ci/{s}": v for s, v in ci.items()},
                            **{f"act/{s}": v for s, v in act.items()})
        print("saved", args.out)


if __name__ == "__main__":
    main()
