"""Dump decomposition F's per-token causal importance (CI) for the two layer-0
q/k sites over the first N_ROWS cached Pile rows, for the CI-masked reference
line of the threshold plots (user request 2026-09-21).

CI = clip(ci_fn preactivation, 0, 1) (lower_leaky / continuous, the same
values the coci/top_tokens caches use), computed with F's training-time
fitted RoPE spectrum (in-job NLL assert).  Output: /data/qk_ci_L0_F.npz on
volume vpd-4layer with keys "q" and "k", float16 (N_ROWS, 512, 768) each;
consumed by comp_attn_modal.py --mode ci-masked.  Modal A10G, ~2 min.
"""
from pathlib import Path

import modal

app = modal.App("qk-comp-threshold-ci")
vol = modal.Volume.from_name("vpd-4layer")

COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git", "curl", "zstd")
         .pip_install("param-decomp[cuda] @ "
                      f"git+https://github.com/goodfire-ai/param-decomp.git@{COMMIT}"))
RUN, STEP = "p-c45e0001", 100000   # F
N_ROWS = 400


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def dump(inv_freq: list) -> None:
    import time
    import numpy as np
    import jax
    import jax.numpy as jnp
    import equinox as eqx
    jax.config.update("jax_default_matmul_precision", "highest")
    from param_decomp.targets import llama_simple_mlp as lsm
    from param_decomp.experiments.lm.load_run import open_jax_run
    from param_decomp.core.ci_fn import ci_preactivations
    from param_decomp.core.model import select_captures

    spec = jnp.asarray(np.asarray(inv_freq, np.float64), jnp.float32)
    lsm.plain_rope_inv_freq = lambda cfg: spec       # fitted RoPE = F's forward
    root = Path("/data/sink-models")
    loaded = open_jax_run(root / "runs" / RUN, step=STEP, data_root=root)
    rows = np.load("/data/pile_rows.npy")[:N_ROWS]
    placed, ci_fn = loaded.placed, loaded.ci_fn
    keys = ci_fn.fn.capture_keys
    sites = list(ci_fn.fn.output_names)
    want = {n: s for n in ("q", "k") for s in sites
            if s.endswith(f"h.0.attn.{n}_proj") or s == f"h.0.attn.{n}_proj"}
    assert len(want) == 2, sites

    with jax.set_mesh(loaded.mesh):   # NLL sanity check under the fitted RoPE
        lg = np.asarray(placed.clean_forward(jnp.asarray(rows[:8]), keys).output,
                        np.float32)[:, :-1]
    lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
    nll = float((lse - np.take_along_axis(lg, rows[:8, 1:][..., None], -1)[..., 0]).mean())
    print(f"F target NLL (8 rows, fitted RoPE): {nll:.3f}", flush=True)
    assert nll < 4.0

    @eqx.filter_jit
    def step(placed, ci_fn, tokens):
        caps = placed.clean_forward(tokens, keys).captures
        pre = ci_preactivations(ci_fn, select_captures(caps, keys), remat=False)
        return {n: jnp.clip(pre[s], 0.0, 1.0).astype(jnp.float16)
                for n, s in want.items()}

    B, t0 = 16, time.time()
    out = {n: [] for n in want}
    for i in range(0, N_ROWS, B):
        with jax.set_mesh(loaded.mesh):
            o = step(placed, ci_fn, jnp.asarray(rows[i:i + B]))
        for n in want:
            out[n].append(np.asarray(o[n]).reshape(-1, 512, 768))
    out = {n: np.concatenate(v) for n, v in out.items()}
    for n, v in out.items():
        print(f"{want[n]}: {v.shape}, mean CI {v.astype(np.float32).mean():.4f}, "
              f"frac > 0.1 {(v > 0.1).mean():.4f}", flush=True)
    np.savez("/data/qk_ci_L0_F.npz", **out)
    vol.commit()
    print(f"saved /data/qk_ci_L0_F.npz ({time.time() - t0:.0f}s)")


@app.local_entrypoint()
def main():
    import numpy as np
    here = Path(__file__).resolve().parent
    lif = np.exp(np.load(here.parents[1] / "sink-models/hide/cache/fitted_freqs_avg.npz"
                         )["log_inv_freq"]).tolist()
    dump.remote(lif)
