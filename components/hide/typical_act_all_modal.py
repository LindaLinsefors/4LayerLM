"""Modal GPU job: typical (CI-weighted mean) input activation per component for
ALL 24 decomposed matrices of ALL EIGHT decompositions, one parallel container
per decomposition, over the same 4,000 cached Pile rows as every other cache.

Per site m and component c (same statistics/keys as typical_act_modal_C.py,
which only covers the q/k matrices of C/F/G):
  Sci   = sum_t CI_c(t)                    (continuous clip-preact CI)
  Sa_ci = sum_t CI_c(t) * a_c(t)           a_c = x_t . V_c (input activation)
  F     = # tokens with CI_c > 0.1
  Sa_f  = sum over those tokens of a_c
  typical = Sa_ci / Sci  (0 where Sci = 0) -- the CI-weighted mean activation
used by the v_dot_o figures (v_dot_o.py) as the v-component weight.

Loaders / forwards per decomposition (see CLAUDE.md):
  old  (s-55ea3f9b)  Torch ComponentModel at the vpd-paper tag, lower_leaky CI
  A/B  (p-8383f5e5 / p-4d9a6a12)  pinned JAX commit facf2e7b, step 800k
  C/D/E (p-d60af588 / p-fecd6a6b / p-bd411e35)  sink PR commit 82a67f71c,
       loader AS-IS (configured base-1e4 RoPE = what they were trained on)
  F    (p-c45e0001)  same commit + the FITTED spectrum (F's training forward)
  G    (p-47de0001)  same commit + freqtest47's RAW learned spectrum
F/G assert target NLL < 4 in-job (the RoPE patch took effect).

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run components/hide/typical_act_all_modal.py [--names F,G,old,A,B,C,D,E]
Results come back over the wire -> cache/typical_act_all_<name>.npz (and are
also saved on volume vpd-4layer as /typical_act_all_<name>.npz).
"""

import modal

app = modal.App("components-typical-act-all")
vol = modal.Volume.from_name("vpd-4layer")

torch_image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install("git+https://github.com/goodfire-ai/param-decomp@vpd-paper")
    .pip_install("wandb==0.23.1", "wandb-workspaces==0.1.12")
)
PIN = "facf2e7b1d5273985ea1af277240f340f5bdeac0"
jax_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "zstd")
    .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{PIN}")
)
SINK = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"
sink_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "zstd")
    .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{SINK}")
)

NEW_RUNS = {"A": "p-8383f5e5", "B": "p-4d9a6a12"}
SINK_RUNS = {"C": "p-d60af588", "D": "p-fecd6a6b", "E": "p-bd411e35",
             "F": "p-c45e0001", "G": "p-47de0001"}
PATCHED_ROPE = {"F", "G"}
FIRE_THRESH = 0.1
MODULES = [f"h.{l}.{m}" for l in range(4)
           for m in ("attn.q_proj", "attn.k_proj", "attn.v_proj",
                     "attn.o_proj", "mlp.c_fc", "mlp.down_proj")]
STAT_NAMES = ("Sci", "Sa_ci", "F", "Sa_f")


def _finish(name, acc, t0):
    """acc: {mod: [Sci, Sa_ci, F, Sa_f] float64 arrays} -> npz dict, saved."""
    import time

    import numpy as np

    res = {}
    for m in MODULES:
        for k, s in enumerate(STAT_NAMES):
            res[f"{m}|{s}"] = np.asarray(acc[m][k], np.float64)
        with np.errstate(invalid="ignore"):
            res[f"{m}|typical"] = np.where(
                res[f"{m}|Sci"] > 0, res[f"{m}|Sa_ci"] / res[f"{m}|Sci"], 0.0)
    np.savez_compressed(f"/data/typical_act_all_{name}.npz", **res)
    vol.commit()
    print(f"{name}: done in {time.time() - t0:.0f}s; saved "
          f"/data/typical_act_all_{name}.npz", flush=True)
    return res


@app.function(image=torch_image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def compute_old() -> dict:
    import os
    import time
    from pathlib import Path

    os.environ["PARAM_DECOMP_OUT_DIR"] = "/data/param_decomp_out"

    import numpy as np
    import torch

    import param_decomp.pretrain.run_info as pri

    def _local_files(entity, project, run_id):
        d = Path(f"/data/param_decomp_out/pretrain_cache/{project}-{run_id}")
        assert d.exists(), d
        return pri.WandbDownloadedFiles(
            checkpoint=d / "model_step_99999.pt", config=d / "final_config.yaml",
            model_config=d / "model_config.yaml", tokenizer=d / "tokenizer.json")

    pri._download_wandb_files = _local_files

    from param_decomp.models.component_model import ComponentModel

    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda"
    model = ComponentModel.from_pretrained("/data/vpd/model_400000.pth")
    model.eval().to(device)
    params = dict(model.named_parameters())
    V = {m: params[f"_components.{m.replace('.', '-')}.V"] for m in MODULES}

    rows = torch.stack([r[:512] for r in torch.load("/data/pile_rows.pt")])
    acc = {m: [torch.zeros(V[m].shape[1], device=device, dtype=torch.float64)
               for _ in range(4)] for m in MODULES}
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(rows), 16):
            out = model(rows[b:b + 16].to(device), cache_type="input")
            ci_out = model.calc_causal_importances(out.cache, sampling="continuous")
            for m in MODULES:
                a = (out.cache[m] @ V[m]).flatten(0, 1)            # (B*S, C)
                ci = ci_out.lower_leaky[m].flatten(0, 1)
                fire = ci > FIRE_THRESH
                acc[m][0] += ci.sum(0).double()
                acc[m][1] += (ci * a).sum(0).double()
                acc[m][2] += fire.sum(0).double()
                acc[m][3] += (a * fire).sum(0).double()
            if (b // 16) % 50 == 0:
                print(f"old batch {b // 16 + 1}/{len(rows) // 16}, "
                      f"{time.time() - t0:.0f}s", flush=True)
    acc = {m: [v.cpu().numpy() for v in acc[m]] for m in MODULES}
    return _finish("old", acc, t0)


def _jax_sweep(name, loaded):
    """Shared JAX accumulation loop (new-decomps and sink commits alike)."""
    import time

    import numpy as np
    import jax
    import jax.numpy as jnp
    import equinox as eqx

    from param_decomp.core.ci_fn import ci_preactivations
    from param_decomp.core.model import select_captures

    placed, ci_fn, pw = loaded.placed, loaded.ci_fn, loaded.prepared_weights
    keys = ci_fn.fn.capture_keys
    sites = list(ci_fn.fn.output_names)
    assert set(sites) == set(MODULES), sites

    @eqx.filter_jit
    def step(placed, pw, ci_fn, tokens):
        fwd, acts = placed.component_activation_forward(pw, tokens,
                                                        capture_keys=keys)
        pre = ci_preactivations(ci_fn, select_captures(fwd.captures, keys),
                                remat=False)
        out = {}
        for s in MODULES:
            a = acts[s].astype(jnp.float32)                        # (B, T, C)
            ci = jnp.clip(pre[s], 0.0, 1.0).astype(jnp.float32)
            fire = ci > FIRE_THRESH
            out[s] = (jnp.sum(ci, axis=(0, 1)), jnp.sum(ci * a, axis=(0, 1)),
                      jnp.sum(fire, axis=(0, 1)), jnp.sum(a * fire, axis=(0, 1)))
        return out

    rows = np.load("/data/pile_rows.npy")  # (4000, 512) int32
    B = 16
    acc = None
    t0 = time.time()
    for i in range(0, len(rows), B):
        with jax.set_mesh(loaded.mesh):
            out = step(placed, pw, ci_fn, jnp.asarray(rows[i:i + B]))
        if acc is None:
            acc = {s: [np.zeros(v[0].shape[-1], np.float64) for _ in range(4)]
                   for s, v in out.items()}
        for s in MODULES:
            for k in range(4):
                acc[s][k] += np.asarray(out[s][k], dtype=np.float64)
        if (i // B) % 50 == 0:
            print(f"{name} batch {i // B + 1}/{len(rows) // B}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    return _finish(name, acc, t0)


@app.function(image=jax_image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def compute_new(name: str) -> dict:
    from pathlib import Path

    import jax

    from param_decomp.experiments.lm.load_run import open_jax_run

    jax.config.update("jax_default_matmul_precision", "highest")
    run = NEW_RUNS[name]
    root = Path(f"/data/new-decomps/{run}-decomposition-800000")
    loaded = open_jax_run(root / "runs" / run, step=800000, data_root=root)
    return _jax_sweep(name, loaded)


@app.function(image=sink_image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def compute_sink(name: str) -> dict:
    from pathlib import Path

    import numpy as np
    import jax
    import jax.numpy as jnp

    from param_decomp.experiments.lm.load_run import open_jax_run

    jax.config.update("jax_default_matmul_precision", "highest")
    if name in PATCHED_ROPE:
        from param_decomp.targets import llama_simple_mlp as lsm
        if name == "F":   # fitted corrected spectrum (log-parameterized fit)
            spec = np.exp(np.asarray(
                np.load("/data/fitted_freqs_avg.npz")["log_inv_freq"], np.float64))
        else:             # G: freqtest47's learned spectrum, RAW (6 planes < 0)
            d = np.load("/data/sink-models/runs/t-freqtest47/inv_freq_trajectory.npz")
            spec = np.asarray(d["inv_freq"][int(np.argmax(d["steps"]))], np.float64)
        spec = jnp.asarray(spec, jnp.float32)
        lsm.plain_rope_inv_freq = lambda cfg: spec
    root = Path("/data/sink-models")
    loaded = open_jax_run(root / "runs" / SINK_RUNS[name], step=100000,
                          data_root=root)
    if name in PATCHED_ROPE:   # sanity: patched spectrum => NLL ~2.5-3, not ~8
        rows = np.load("/data/pile_rows.npy")[:8]
        keys = loaded.ci_fn.fn.capture_keys
        with jax.set_mesh(loaded.mesh):
            logits = np.asarray(
                loaded.placed.clean_forward(jnp.asarray(rows), keys).output,
                np.float32)
        mx = logits[:, :-1].max(-1, keepdims=True)
        lse = np.log(np.exp(logits[:, :-1] - mx).sum(-1)) + mx[..., 0]
        nll = float((lse - np.take_along_axis(
            logits[:, :-1], rows[:, 1:, None], -1)[..., 0]).mean())
        print(f"{name} target NLL (first 8 rows, patched RoPE): {nll:.3f}", flush=True)
        assert nll < 4.0, f"RoPE patch did not take effect (NLL {nll:.2f})"
    return _jax_sweep(name, loaded)


@app.local_entrypoint()
def main(names: str = "F,G,old,A,B,C,D,E") -> None:
    from pathlib import Path

    import numpy as np

    here = Path(__file__).resolve().parent
    (here / "cache").mkdir(exist_ok=True)
    calls = {}
    for n in [s.strip() for s in names.split(",")]:   # F, G spawned first
        if n == "old":
            calls[n] = compute_old.spawn()
        elif n in NEW_RUNS:
            calls[n] = compute_new.spawn(n)
        else:
            calls[n] = compute_sink.spawn(n)
    for n, c in calls.items():
        res = c.get()
        path = here / "cache" / f"typical_act_all_{n}.npz"
        np.savez_compressed(path, **res)
        t = res["h.0.attn.v_proj|typical"]
        print(f"{n}: saved {path.name}; h.0.attn.v_proj typical range "
              f"[{t.min():.3f}, {t.max():.3f}], median |t| {np.median(np.abs(t)):.3f}")
