"""Modal: U/V factors + sample mean CI for the recipe-swap decompositions I and J
(neuron-alignment/report.md §7). One A10G container each, in parallel.

  I = p-9d2b0001: G's recipe on pile_4l t-9d2b8f02. Sink-PR commit, textbook RoPE (no patch).
  J = p-47de0002: H's recipe on freqtest47.
  Jcont = p-47de0003: J continued 100k more steps from J's final ckpt (same image/patches as J;
      run with --which Jcont -> /uv_Jcont.npz, /meanci_Jcont.npz).
  Jf100 / Jf10 = p-47de0004 / p-47de0005: J's recipe with FaithfulnessLoss coeff 100 / 10
      (J: 1000); --which Jf100,Jf10.
  J/Jcont: commit 7b1197d + our sink/untied port,
      freqtest47's raw learned RoPE (both installed exactly as in train_J_modal.py).

Outputs on volume vpd-4layer:
  /uv_{I,J}.npz      keys <site>|U (C, d_out), <site>|V (C, d_in); ALL comps, id order, f16
  /meanci_{I,J}.npz  keys <site>|mean = sample mean CI over the 4,000 cached Pile rows, T

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run neuron-alignment/hide/ij_stats_modal.py
Then: modal volume get vpd-4layer /uv_I.npz /uv_J.npz compare-decomps/hide/cache/
      modal volume get vpd-4layer /meanci_I.npz /meanci_J.npz neuron-alignment/hide/cache/
"""
from pathlib import Path

import modal

app = modal.App("neuron-alignment-ij")
vol = modal.Volume.from_name("vpd-4layer")

SINK_COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"
J_COMMIT = "7b1197d091c381f06861e09404da7b91d9b78246"
PORT = (Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")) / "sink-models/redo-decomps/hide/port_7b1197d/llama_simple_mlp.py"

image_I = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
           .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{SINK_COMMIT}"))
image_J = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
           .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{J_COMMIT}")
           .add_local_file(PORT, "/root/port/llama_simple_mlp.py"))

ROOT = "/data/sink-models"
STEP = 100000
B = 16


def _save(name, uv, mean, T):
    import numpy as np

    np.savez(f"/data/uv_{name}.npz", **uv)
    np.savez(f"/data/meanci_{name}.npz", T=np.array(T), **{f"{s}|mean": m for s, m in mean.items()})
    vol.commit()
    alive = sum(int((m > 1e-6).sum()) for m in mean.values())
    total = sum(len(m) for m in mean.values())
    return f"{name}: {len(mean)} sites, alive {alive}/{total}, T={T}"


@app.function(image=image_I, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def stats_I() -> str:
    import numpy as np
    import jax
    import jax.numpy as jnp
    import equinox as eqx

    from param_decomp.core.ci_fn import ci_preactivations
    from param_decomp.core.model import select_captures
    from param_decomp.experiments.lm.load_run import open_jax_run

    loaded = open_jax_run(Path(ROOT) / "runs/p-9d2b0001", step=STEP, data_root=Path(ROOT))
    placed, ci_fn, pw = loaded.placed, loaded.ci_fn, loaded.prepared_weights
    keys = ci_fn.fn.capture_keys
    sites = list(ci_fn.fn.output_names)
    rows = np.load("/data/pile_rows.npy")

    @eqx.filter_jit
    def step(placed, ci_fn, tokens):
        fwd = placed.clean_forward(tokens, keys)
        pre = ci_preactivations(ci_fn, select_captures(fwd.captures, keys), remat=False)
        return fwd.output, {s: jnp.clip(pre[s], 0.0, 1.0).sum((0, 1)) for s in sites}

    S = {s: 0.0 for s in sites}
    with jax.set_mesh(loaded.mesh):
        for i in range(0, len(rows), B):
            logits, sums = step(placed, ci_fn, jnp.asarray(rows[i:i + B]))
            if i == 0:  # textbook RoPE is pile_4l's true forward: NLL should be ~2.6
                lp = jax.nn.log_softmax(np.asarray(logits, np.float32)[:, :-1], -1)
                nll = -float(np.take_along_axis(np.asarray(lp), rows[:B, 1:, None], -1).mean())
                print(f"I target NLL {nll:.3f}", flush=True)
                assert nll < 3.5, nll
            for s in sites:
                S[s] = S[s] + np.asarray(sums[s], np.float64)
    T = rows.size
    uv = {}
    for s in sites:  # "h.<l>.<attn|mlp>.<kind>"; prepared weights stacked by kind
        _, l, mod = s.split(".", 2)
        kind = mod.split(".")[-1]
        uv[f"{s}|V"] = np.asarray(pw[kind]["V"][int(l)], np.float32).T.astype(np.float16)
        uv[f"{s}|U"] = np.asarray(pw[kind]["U"][int(l)], np.float32).astype(np.float16)
    return _save("I", uv, {s: S[s] / T for s in sites}, T)


@app.function(image=image_J, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def stats_J(run_id: str = "p-47de0002", name: str = "J") -> str:
    import glob
    import importlib.util
    import os
    import shutil

    dst = importlib.util.find_spec("param_decomp").submodule_search_locations[0] + "/targets/llama_simple_mlp.py"
    shutil.copyfile("/root/port/llama_simple_mlp.py", dst)
    for pyc in glob.glob(os.path.dirname(dst) + "/__pycache__/llama_simple_mlp*.pyc"):
        os.remove(pyc)

    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from param_decomp.targets import llama_simple_mlp as lsm
    assert hasattr(lsm, "AttentionSinkFrozenAttn"), "port not installed"
    d = np.load(f"{ROOT}/runs/t-freqtest47/inv_freq_trajectory.npz")
    spec = np.asarray(d["inv_freq"][int(np.argmax(d["steps"]))], np.float64)
    lsm.plain_rope_inv_freq = lambda cfg: jnp.asarray(spec, jnp.float32)

    from param_decomp.core.ci_fn.runtime import evaluate_ci_from_captures
    from param_decomp.core.configs import HsdpMeshShape
    from param_decomp.core.sharding import batch_axes
    from param_decomp.experiments.lm.load_run import ConsumerLayout, open_run
    from param_decomp.lm.batch import LMBatchWithDocuments

    run = open_run(Path(ROOT) / "runs" / run_id, STEP, data_root=Path(ROOT),
                   layout=ConsumerLayout(mesh=HsdpMeshShape(replicate=1, fsdp=1, tp=1), sharding="owner"))
    sites = run.placed.model.site_names
    rows = np.load("/data/pile_rows.npy").astype(np.int32)

    @jax.jit
    def step(tokens):
        batch = LMBatchWithDocuments.from_unsegmented_sequences(tokens)
        clean, _ = run.placed.component_activation_forward(
            run.prepared_weights, batch, sites=sites, capture_keys=run.prepared_ci_fn.capture_keys)
        ci = evaluate_ci_from_captures(run.prepared_ci_fn, clean.captures, clean.conditioning,
                                       run.prepared_weights, sequence=clean.sequence, remat=False)
        return {s: ci.lower[s].astype(jnp.float32).sum((0, 1)) for s in sites}

    S = {s: 0.0 for s in sites}
    with jax.set_mesh(run.mesh):
        from param_decomp.targets.transformer import unreduce

        pw = run.prepared_weights
        uv = {}
        for s in sites:
            layer, kind = pw.anatomy.family.parse(s)
            V = np.asarray(unreduce(pw.per_kind[kind]["V"])[layer], np.float32)  # (d_in, C)
            U = np.asarray(unreduce(pw.per_kind[kind]["U"])[layer], np.float32)  # (C, d_out)
            assert V.shape[1] == U.shape[0], (s, V.shape, U.shape)
            uv[f"{s}|V"], uv[f"{s}|U"] = V.T.astype(np.float16), U.astype(np.float16)
        sh = NamedSharding(run.mesh, P(batch_axes(run.mesh), None))
        for i in range(0, len(rows), B):
            sums = step(jax.device_put(jnp.asarray(rows[i:i + B]), sh))
            for s in sites:
                S[s] = S[s] + np.asarray(sums[s], np.float64)
            if i % 800 == 0:
                print(f"J batch {i // B}", flush=True)
    T = rows.size

    return _save(name, uv, {s: S[s] / T for s in sites}, T)


@app.local_entrypoint()
def main(which: str = "IJ"):
    """which: comma-separated subset of I, J, Jcont, Jf100, Jf10 ("IJ" = I,J)."""
    jobs = [("I", stats_I, ()), ("J", stats_J, ()), ("Jcont", stats_J, ("p-47de0003", "Jcont")),
            ("Jf100", stats_J, ("p-47de0004", "Jf100")), ("Jf10", stats_J, ("p-47de0005", "Jf10"))]
    picked = ["I", "J"] if which == "IJ" else which.split(",")
    calls = [f.spawn(*a) for n, f, a in jobs if n in picked]
    for c in calls:
        print(c.get())
