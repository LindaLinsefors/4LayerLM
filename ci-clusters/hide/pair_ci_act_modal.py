"""Modal GPU job: per-token causal importance of F's MLP components vs the
activation of the neuron they were initialized on (decomposition F =
p-c45e0001, target sink seed 45 = t-87f91319, fitted RoPE = F's training
forward).

For every hidden unit i of every layer l (all 3072, alive or not) and every
token of the 4,000 cached Pile rows (2,048,000 tokens) we look at

    a_i    = post-GELU hidden activation of neuron i        (capture tap mlp_hidden.l)
    s_i    = x . V_{c_fc:i}   input activation of component c_fc:i
             (= the neuron's pre-activation if the component is still neuron-aligned)
    CI_fc  = clip(CI preactivation, 0, 1) of h.l.mlp.c_fc:i
    CI_dn  = clip(CI preactivation, 0, 1) of h.l.mlp.down_proj:i

and accumulate, per unit, the sufficient statistics for Pearson correlations
between all of them (sums, squares, cross products in float64 on the host)
plus two 2-D histograms (a_i / amax_i in NA bins over [-0.2, 1.0], CI in NC
bins over [0, 1]) for CI_fc and CI_dn, and one for (s_i / smax_i, CI_fc).
amax/smax come from a pre-pass over the first 320 rows (values beyond the
range fall into the edge bins).

One container per layer (each redoes the cheap forward).  Output per layer
/data/pair_ci_act_F_L<l>.npz with keys
  S (11, 3072) float64 sums: a, a2, s, s2, cf, cf2, cd, cd2, a*cf, a*cd, s*cf, cf*cd
  H_fc, H_dn (3072, NA, NC) int64  hist of (a, CI_fc) / (a, CI_dn)
  H_s        (3072, NA, NC) int64  hist of (s, CI_fc)
  amax, smax (3072,), a_edges/s_edges relative bin edges, T

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run ci-clusters/hide/pair_ci_act_modal.py
Then: PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal volume get vpd-4layer /pair_ci_act_F_L0.npz ci-clusters/hide/cache/   (etc.)
"""
from pathlib import Path

import modal

app = modal.App("ci-clusters-pair-ci-act")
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
NA, NC = 30, 20          # activation bins (relative to per-unit max), CI bins
A_LO, A_HI = -0.2, 1.0   # a / amax range covered by the NA bins
S_LO, S_HI = -1.0, 1.0   # s / smax range (pre-activations are two-sided)
PRE_ROWS = 320           # rows used to estimate amax / smax
B = 16
STAT_NAMES = ["a", "a2", "s", "s2", "cf", "cf2", "cd", "cd2", "a_cf", "a_cd", "s_cf", "cf_cd"]


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, memory=32768, timeout=3 * 3600)
def layer_stats(inv_freq: list, layer: int) -> None:
    import time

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

    spec = jnp.asarray(np.asarray(inv_freq, np.float64), jnp.float32)
    lsm.plain_rope_inv_freq = lambda cfg: spec
    root = Path("/data/sink-models")
    loaded = open_jax_run(root / "runs" / RUN, step=STEP, data_root=root)
    placed, ci_fn, pw = loaded.placed, loaded.ci_fn, loaded.prepared_weights
    keys = ci_fn.fn.capture_keys
    rows = np.load("/data/pile_rows.npy")
    fc_site, dn_site, hid_key = f"h.{layer}.mlp.c_fc", f"h.{layer}.mlp.down_proj", f"mlp_hidden.{layer}"

    with jax.set_mesh(loaded.mesh):
        logits = np.asarray(placed.clean_forward(jnp.asarray(rows[:8]), keys).output, np.float32)
    lg = logits[:, :-1]
    lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
    nll = float((lse - np.take_along_axis(lg, rows[:8, 1:][..., None], -1)[..., 0]).mean())
    print(f"L{layer}: F target NLL (fitted RoPE) {nll:.3f}", flush=True)
    assert nll < 4.0

    def rep(x):  # unshard, flatten tokens
        return jax.sharding.reshard(x, P(*([None] * x.ndim))).reshape(-1, x.shape[-1]).astype(jnp.float32)

    @eqx.filter_jit
    def raw_fn(placed, pw, ci_fn, tokens):
        fwd, acts = placed.component_activation_forward(
            pw, tokens, capture_keys=frozenset(keys) | {hid_key})
        pre = ci_preactivations(ci_fn, select_captures(fwd.captures, keys), remat=False)
        a = rep(fwd.captures[hid_key])
        s = rep(acts[fc_site])
        cf = jnp.clip(rep(pre[fc_site]), 0.0, 1.0)
        cd = jnp.clip(rep(pre[dn_site]), 0.0, 1.0)
        return a, s, cf, cd

    @eqx.filter_jit
    def pre_fn(placed, pw, ci_fn, tokens):
        a, s, _, _ = raw_fn(placed, pw, ci_fn, tokens)
        return a.max(0), jnp.abs(s).max(0)

    def hist(x, xmax, lo, hi, ci):
        ia = jnp.clip(jnp.floor((x / xmax - lo) / (hi - lo) * NA), 0, NA - 1).astype(jnp.int32)
        ic = jnp.clip(jnp.floor(ci * NC), 0, NC - 1).astype(jnp.int32)
        unit = jnp.arange(x.shape[1], dtype=jnp.int32)[None, :]
        idx = (unit * NA + ia) * NC + ic
        return jnp.bincount(idx.reshape(-1), length=x.shape[1] * NA * NC).reshape(x.shape[1], NA, NC)

    @eqx.filter_jit
    def step_fn(placed, pw, ci_fn, tokens, amax, smax):
        a, s, cf, cd = raw_fn(placed, pw, ci_fn, tokens)
        S = jnp.stack([a.sum(0), (a * a).sum(0), s.sum(0), (s * s).sum(0),
                       cf.sum(0), (cf * cf).sum(0), cd.sum(0), (cd * cd).sum(0),
                       (a * cf).sum(0), (a * cd).sum(0), (s * cf).sum(0), (cf * cd).sum(0)])
        return S, hist(a, amax, A_LO, A_HI, cf), hist(a, amax, A_LO, A_HI, cd), hist(s, smax, S_LO, S_HI, cf)

    t0 = time.time()
    amax = smax = None
    with jax.set_mesh(loaded.mesh):
        for i in range(0, PRE_ROWS, B):
            am, sm = pre_fn(placed, pw, ci_fn, jnp.asarray(rows[i:i + B]))
            am, sm = np.asarray(am), np.asarray(sm)
            amax = am if amax is None else np.maximum(amax, am)
            smax = sm if smax is None else np.maximum(smax, sm)
    amax = np.maximum(amax, 1e-6)
    smax = np.maximum(smax, 1e-6)
    print(f"L{layer}: pre-pass done {time.time() - t0:.0f}s, amax median {np.median(amax):.2f} "
          f"max {amax.max():.2f}; smax median {np.median(smax):.2f}", flush=True)

    D = 3072
    S = np.zeros((len(STAT_NAMES), D), np.float64)
    H_fc = np.zeros((D, NA, NC), np.int64)
    H_dn = np.zeros((D, NA, NC), np.int64)
    H_s = np.zeros((D, NA, NC), np.int64)
    am_j, sm_j = jnp.asarray(amax), jnp.asarray(smax)
    T = 0
    with jax.set_mesh(loaded.mesh):
        for bi, i in enumerate(range(0, len(rows), B)):
            tok = jnp.asarray(rows[i:i + B])
            s_, h1, h2, h3 = step_fn(placed, pw, ci_fn, tok, am_j, sm_j)
            S += np.asarray(s_, np.float64)
            H_fc += np.asarray(h1)
            H_dn += np.asarray(h2)
            H_s += np.asarray(h3)
            T += tok.size
            if bi % 25 == 0:
                print(f"L{layer}: batch {bi + 1}/{len(rows) // B} {time.time() - t0:.0f}s", flush=True)
    assert int(H_fc.sum()) == T * D
    a_edges = np.linspace(A_LO, A_HI, NA + 1)
    s_edges = np.linspace(S_LO, S_HI, NA + 1)
    np.savez_compressed(f"/data/pair_ci_act_F_L{layer}.npz", S=S, stat_names=np.array(STAT_NAMES),
                        H_fc=H_fc, H_dn=H_dn, H_s=H_s, amax=amax, smax=smax,
                        a_edges=a_edges, s_edges=s_edges, T=np.array(T))
    vol.commit()
    print(f"L{layer}: saved /data/pair_ci_act_F_L{layer}.npz ({time.time() - t0:.0f}s)", flush=True)


@app.local_entrypoint()
def main() -> None:
    import numpy as np

    root = Path(__file__).resolve().parents[2]
    lif = np.exp(np.load(root / "sink-models" / "hide" / "cache"
                         / "fitted_freqs_avg.npz")["log_inv_freq"]).tolist()
    list(layer_stats.starmap([(lif, l) for l in range(4)]))
    print("all layers done")
