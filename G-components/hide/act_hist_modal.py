"""Modal GPU job: activation histograms for the top-2 mean-CI components of
every decomposed matrix of decomposition G (p-47de0001).

Activation = the component input activation a = x . V_c (same quantity as the
act-signs / activation-examples pipelines; ||U_c|| NOT folded in). Over the
4,000 cached Pile rows (2.05M tokens) the job collects each selected
component's full activation series plus its CI>0.1 fire mask and returns, per
component, a 300-bin histogram (edges + all-token counts + firing-token
counts) -> cache/act_hist_G.npz. Sign gauge is applied later at plot time.

RoPE: freqtest47's exact learned spectrum (raw inv_freq, final trajectory
step) = G's training-time forward (no caveat); NLL assert in-job.

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run G-components/hide/act_hist_modal.py
"""

import modal

app = modal.App("g-components-act-hist")
vol = modal.Volume.from_name("vpd-4layer")

COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "zstd")
    .pip_install(
        f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{COMMIT}"
    )
)

RUN = "p-47de0001"  # G
STEP = 100000
FIRE_THRESH = 0.1
N_BINS = 300


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def compute(sel: dict, inv_freq: list) -> dict:
    import time
    from pathlib import Path

    import numpy as np
    import jax
    import jax.numpy as jnp
    import equinox as eqx

    jax.config.update("jax_default_matmul_precision", "highest")

    from param_decomp.core.ci_fn import ci_preactivations
    from param_decomp.core.model import select_captures
    from param_decomp.targets import llama_simple_mlp as lsm
    from param_decomp.experiments.lm.load_run import open_jax_run

    fitted = jnp.asarray(np.asarray(inv_freq, np.float64), jnp.float32)
    lsm.plain_rope_inv_freq = lambda cfg: fitted

    root = Path("/data/sink-models")
    loaded = open_jax_run(root / "runs" / RUN, step=STEP, data_root=root)
    placed, ci_fn, pw = loaded.placed, loaded.ci_fn, loaded.prepared_weights
    keys = ci_fn.fn.capture_keys
    mods = sorted(sel)
    idx = {m: jnp.asarray(sel[m]) for m in mods}

    @eqx.filter_jit
    def step(placed, pw, ci_fn, tokens):
        fwd, acts = placed.component_activation_forward(pw, tokens,
                                                        capture_keys=keys)
        pre = ci_preactivations(ci_fn, select_captures(fwd.captures, keys),
                                remat=False)
        # component axis is tp-sharded: reshard to replicated before indexing
        rep = jax.sharding.PartitionSpec(None, None, None)
        out = {}
        for m in mods:
            a = jax.sharding.reshard(acts[m], rep)[:, :, idx[m]]
            ci = jnp.clip(jax.sharding.reshard(pre[m], rep)[:, :, idx[m]],
                          0.0, 1.0)
            out[m] = (a.astype(jnp.float32), ci > FIRE_THRESH)
        return out

    rows = np.load("/data/pile_rows.npy")  # (4000, 512) int32
    B = 16

    # sanity: with the fitted spectrum the target must be good (~2.5 NLL)
    with jax.set_mesh(loaded.mesh):
        logits = placed.clean_forward(jnp.asarray(rows[:8]), keys).output
    logits = np.asarray(logits, np.float32)
    lse = np.log(np.exp(logits[:, :-1] - logits[:, :-1].max(-1, keepdims=True)
                        ).sum(-1)) + logits[:, :-1].max(-1)
    tgt = rows[:8, 1:]
    nll = float((lse - np.take_along_axis(
        logits[:, :-1], tgt[..., None], -1)[..., 0]).mean())
    print(f"target NLL (first 8 rows, fitted RoPE): {nll:.3f}", flush=True)
    assert nll < 4.0, f"RoPE patch did not take effect (NLL {nll:.2f})"

    a_all = {m: [] for m in mods}
    f_all = {m: [] for m in mods}
    t0 = time.time()
    for i in range(0, len(rows), B):
        with jax.set_mesh(loaded.mesh):
            out = step(placed, pw, ci_fn, jnp.asarray(rows[i:i + B]))
        for m in mods:
            a_all[m].append(np.asarray(out[m][0]).reshape(-1, len(sel[m])))
            f_all[m].append(np.asarray(out[m][1]).reshape(-1, len(sel[m])))
        if (i // B) % 50 == 0:
            print(f"batch {i // B + 1}/{len(rows) // B}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    print(f"forward done, {time.time() - t0:.0f}s", flush=True)

    res = {}
    for m in mods:
        a = np.concatenate(a_all[m])          # (2.05M, 2)
        f = np.concatenate(f_all[m])
        for j, c in enumerate(sel[m]):
            aj, fj = a[:, j], f[:, j]
            edges = np.linspace(aj.min(), aj.max(), N_BINS + 1)
            res[f"{m}|{c}|edges"] = edges
            res[f"{m}|{c}|counts"] = np.histogram(aj, edges)[0]
            res[f"{m}|{c}|counts_fire"] = np.histogram(aj[fj], edges)[0]
            res[f"{m}|{c}|nfire"] = np.array(int(fj.sum()))
    return res


@app.local_entrypoint()
def main() -> None:
    from pathlib import Path

    import numpy as np

    here = Path(__file__).resolve().parent
    root = here.parents[1]
    d = np.load(root / "own-pretrain" / "hide" / "cache"
                / "inv_freq_trajectory.npz")
    lif = np.asarray(d["inv_freq"][int(np.argmax(d["steps"]))],
                     np.float64).tolist()  # RAW learned spectrum (6 planes < 0)
    coci = np.load(root / "coci-heatmaps" / "hide" / "cache" / "coci_G.npz")
    sel = {}
    for l in range(4):
        for m in ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
                  "mlp.c_fc", "mlp.down_proj"]:
            mod = f"h.{l}.{m}"
            mean = coci[f"{mod}|mean"]
            sel[mod] = [int(c) for c in np.argsort(mean)[::-1][:2]]
    res = compute.remote(sel, lif)
    (here / "cache").mkdir(exist_ok=True)
    path = here / "cache" / "act_hist_G.npz"
    np.savez_compressed(path, **res)
    for mod, cs in sel.items():
        for c in cs:
            e = res[f"{mod}|{c}|edges"]
            print(f"{mod}:{c}  a in [{e[0]:.2f}, {e[-1]:.2f}], "
                  f"fires {int(res[f'{mod}|{c}|nfire'])}")
    print("saved", path)
