"""Modal GPU job: FULL cross-site co-CI matrix for decomposition F
(p-c45e0001) -- Pearson r of per-token causal importance between EVERY pair
of alive components, same or different matrix (all 24 decomposed matrices
pooled into one series).

Per batch of 16 rows (8,192 tokens) the CI of every site is computed
(clip(preact, 0, 1), continuous), the alive columns of all sites are
concatenated into one (T_b, K) matrix (K = 17,722 alive = sample mean CI >
1e-6 from coci-heatmaps/hide/cache/coci_F.npz, passed in as the member
list), and sum / CI>0.1 fire count / Gram are accumulated (Gram in fp32 on
the GPU, flushed into a float64 host accumulator every 10 batches).  Output
/data/cross_ci_F.npz: "site" (K, int16 index into SITES = ci_fn output
order), "ids" (K, int32), "mean" (K,), "F" (K,), "r" (K, K) float16, "T".

RoPE: F was trained with the fitted corrected spectrum
(sink-models/hide/cache/fitted_freqs_avg.npz); it is monkeypatched into
plain_rope_inv_freq exactly as in components/hide/f_stats_modal.py, with the
same in-job NLL assert.

Run (project root; Modal needs UTF-8 on this machine):
  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run ci-clusters/hide/cross_site_ci_modal.py
  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal volume get vpd-4layer /cross_ci_F.npz ci-clusters/hide/cache/
"""

import modal

app = modal.App("ci-clusters-cross-site-F")
vol = modal.Volume.from_name("vpd-4layer")

COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"  # sink loader PR #1002
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "zstd")
    .pip_install(
        f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{COMMIT}"
    )
)

RUN, STEP = "p-c45e0001", 100000
FIRE_THRESH = 0.1
FLUSH_EVERY = 10


@app.function(image=image, gpu="A10G", volumes={"/data": vol},
              memory=49152, timeout=3 * 3600)
def cross_ci(inv_freq: list, members: dict) -> None:
    import time
    from pathlib import Path

    import numpy as np
    import jax
    import jax.numpy as jnp
    import equinox as eqx
    from jax.sharding import PartitionSpec as P

    jax.config.update("jax_default_matmul_precision", "highest")
    from param_decomp.targets import llama_simple_mlp as lsm
    from param_decomp.experiments.lm.load_run import open_jax_run
    from param_decomp.core.ci_fn import ci_preactivations
    from param_decomp.core.model import select_captures

    # --- fitted RoPE = F's training-time forward -------------------------
    spec = jnp.asarray(np.asarray(inv_freq, np.float64), jnp.float32)
    lsm.plain_rope_inv_freq = lambda cfg: spec
    root = Path("/data/sink-models")
    loaded = open_jax_run(root / "runs" / RUN, step=STEP, data_root=root)
    placed, ci_fn = loaded.placed, loaded.ci_fn
    keys = ci_fn.fn.capture_keys
    sites = list(ci_fn.fn.output_names)
    rows = np.load("/data/pile_rows.npy")  # (4000, 512) int32

    with jax.set_mesh(loaded.mesh):
        logits = np.asarray(placed.clean_forward(jnp.asarray(rows[:8]), keys).output,
                            np.float32)
    lg = logits[:, :-1]
    lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
    nll = float((lse - np.take_along_axis(lg, rows[:8, 1:][..., None], -1)[..., 0]).mean())
    print(f"F target NLL (first 8 rows, fitted RoPE): {nll:.3f}", flush=True)
    assert nll < 4.0, f"RoPE patch did not take effect (NLL {nll:.2f})"

    # --- member columns in ci_fn site order ------------------------------
    msites = [s for s in sites if s in members]
    idx = {s: jnp.asarray(np.asarray(members[s], np.int32)) for s in msites}
    K = sum(len(members[s]) for s in msites)
    print(f"F = {RUN}: {K} alive components over {len(msites)} sites", flush=True)

    @eqx.filter_jit
    def step_fn(placed, ci_fn, tokens):
        caps = placed.clean_forward(tokens, keys).captures
        pre = ci_preactivations(ci_fn, select_captures(caps, keys), remat=False)
        cols = [jnp.clip(pre[s], 0.0, 1.0).reshape(-1, pre[s].shape[-1])[:, idx[s]]
                for s in msites]
        c = jnp.concatenate(cols, axis=1)  # (t, K)
        g = jnp.einsum("tc,td->cd", c, c, out_sharding=P(None, None))
        return c.sum(0), (c > FIRE_THRESH).sum(0), g

    add = jax.jit(lambda a, b: a + b, donate_argnums=(0,))

    B = 16
    S1 = np.zeros(K, np.float64)
    F = np.zeros(K, np.float64)
    G = np.zeros((K, K), np.float64)
    G_dev = None
    T = 0
    t0 = time.time()
    with jax.set_mesh(loaded.mesh):
        for bi, i in enumerate(range(0, len(rows), B)):
            tok = jnp.asarray(rows[i:i + B])
            s1, f, g = step_fn(placed, ci_fn, tok)
            S1 += np.asarray(s1, np.float64)
            F += np.asarray(f, np.float64)
            G_dev = g if G_dev is None else add(G_dev, g)
            T += tok.size
            if (bi + 1) % FLUSH_EVERY == 0:
                G += np.asarray(G_dev, np.float64)
                G_dev = None
            if bi % 25 == 0:
                print(f"batch {bi + 1}/{len(rows) // B}, {time.time() - t0:.0f}s",
                      flush=True)
    if G_dev is not None:
        G += np.asarray(G_dev, np.float64)
    del G_dev
    print(f"forward done, {T} tokens, {time.time() - t0:.0f}s", flush=True)

    mean = S1 / T
    G /= T
    G -= np.outer(mean, mean)          # covariance, in place
    sd = np.sqrt(np.clip(np.diag(G), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        G /= sd[:, None]
        G /= sd[None, :]
    G[~np.isfinite(G)] = np.nan
    site = np.concatenate([np.full(len(members[s]), sites.index(s), np.int16)
                           for s in msites])
    ids = np.concatenate([np.asarray(members[s], np.int32) for s in msites])
    np.savez("/data/cross_ci_F.npz", site=site, ids=ids, sites=np.array(sites),
             mean=mean, F=F, r=G.astype(np.float16), T=np.array(T))
    vol.commit()
    print(f"saved /data/cross_ci_F.npz ({time.time() - t0:.0f}s total)", flush=True)


@app.local_entrypoint()
def main() -> None:
    from pathlib import Path

    import numpy as np

    here = Path(__file__).resolve().parent
    root = here.parents[1]
    lif = np.exp(np.load(root / "sink-models" / "hide" / "cache"
                         / "fitted_freqs_avg.npz")["log_inv_freq"]).tolist()
    coci = np.load(root / "coci-heatmaps" / "hide" / "cache" / "coci_F.npz")
    members = {}
    for k in coci.files:
        if k.endswith("|mean"):
            s = k[:-5]
            alive = np.nonzero(coci[k] > 1e-6)[0]
            members[s] = alive.astype(int).tolist()
    print(f"alive members: {sum(len(v) for v in members.values())}")
    cross_ci.remote(lif, members)
