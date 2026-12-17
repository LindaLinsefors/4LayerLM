"""Upload decompositions F (p-c45e0001) and G (p-47de0001) as W&B artifacts.

Each artifact is a self-contained data root in the co-authors' share-bundle
layout (open_jax_run(root/"runs"/<id>, step=100000, data_root=root) works on it):

    runs/<id>/launch_config.yaml, metrics.jsonl
    runs/<id>/ckpts/100000/{decomposition/, _CHECKPOINT_METADATA}   (no optimizer state)
    pretrain_cache/spd-t-<target>/                                 (target model)
    rope/inv_freq.npy                                              (the RoPE to install)
    README.md

Destination: wandb project linda-linsefors-n-a/vpd-sink-decomps (both runs in
parallel, one container each). Make the project public afterwards.

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run sink-models/redo-decomps/hide/share_wandb_modal.py
"""

import modal

app = modal.App("share-fg-wandb")
vol = modal.Volume.from_name("vpd-4layer")
image = modal.Image.debian_slim(python_version="3.12").pip_install("wandb", "numpy")

ENTITY, PROJECT = "linda-linsefors-n-a", "vpd-sink-decomps"
STEP = 100000

COMMON = """\
## How it was trained

Recipe = decomposition C's (`p-d60af588`, task 1423) launch config, with only
substrate changes so it runs on one 8xH100 Modal container with the public code at
PR #1002 (`82a67f71c21d9cc9832f2dfced69c4f03d68e992`): `target.output_edge` stripped,
compiler options tuned-v1 + `xla_gpu_use_memcpy_local_p2p`, Muon `impl: stacked`,
`remat_recon_forwards`/`remat_ci_fn`, platform allocator, the disabled hidden-acts eval
block dropped. No algorithmic changes. 100k steps, batch 256, seed 0, C = 768 per
attention matrix and 3072 per MLP matrix (36,864 components). Training data:
`danbraunai/pile-uncopyrighted-tok-shuffled`. The same data should be used for harvesting.

## RoPE: read this before running any forward

The attention-sink base models were pretrained with a **trainable `inv_freq`**. In the
PR #1002 pretrainer, `inv_freq` is a plain array leaf: it gets updated, it isn't in the
decay mask (ndim < 2), and nothing stop-grads it. But `LlamaSimpleMLP.state_dict()` in
`pretrain/models.py` lists its keys by hand and leaves `inv_freq` out, so the exported
safetensors don't contain it. Every loader then rebuilds textbook base-10000 RoPE from
`rotary_base: 10000`. Under that textbook forward the sink bases score NLL ~ 8 on Pile
(their logged val is 2.65). C/D/E were trained and harvested under that broken forward.

This decomposition was trained with the correct spectrum installed. **Install
`rope/inv_freq.npy` (64 raw frequencies, float64) before `open_jax_run`, and use it for
every forward (harvest, CI, autointerp)**:

```python
import numpy as np, jax.numpy as jnp
from pathlib import Path
from param_decomp.targets import llama_simple_mlp as lsm
from param_decomp.experiments.lm.load_run import open_jax_run

root = Path("<this artifact dir>")
inv_freq = jnp.asarray(np.load(root / "rope" / "inv_freq.npy"), jnp.float32)
lsm.plain_rope_inv_freq = lambda cfg: inv_freq      # BEFORE open_jax_run
loaded = open_jax_run(root / "runs" / "{run}", step=100000, data_root=root)
```

Sanity check: target NLL on Pile rows should be about 2.5 (we get {nll} on 8 rows).
About 8 means the patch didn't take effect. The run dir has no `deliverable.yaml`;
`open_jax_run` falls back to `launch_config.yaml`, which loads fine at the PR #1002
commit on a single GPU. "Active" counts: CI is precision-sensitive, so use CI > 0.01
(or > 0.1), not CI > 0.

"""

RUNS = {
    "F": dict(
        run="p-c45e0001", target="t-87f91319", nll="2.90",
        header="""\
# Decomposition F: `p-c45e0001`

VPD decomposition of the sink-model base **`t-87f91319`** (4L Pile LM, untied head,
learned attention sinks, pretrain seed 45, from task 1423). This is the same target and
recipe as **C** (`p-d60af588`), but trained with the *correct* RoPE (see below). That
makes C vs F a controlled comparison of a broken vs a correct forward.

Final evals (C's logged values in brackets): kl_ci_masked 0.369 [0.618],
kl_unmasked 0.0010 [0.006], ce_difference_ci_masked +0.226 [C: -0.314, an impossible
value for a healthy target], L0 209 [182], PGD recon 0.626 [0.847].
Alive (sample mean CI > 1e-6 on 2.05M Pile tokens): 17,722 of 36,864 (C: 19,403).

`rope/inv_freq.npy` = the spectrum recovered numerically for the seed-45/46 sink bases
(64-plane NLL-gradient fit, averaged over both seeds; val NLL 2.79 vs 8.1 textbook).
""")
    ,
    "G": dict(
        run="p-47de0001", target="t-f4e40047", nll="2.90",
        header="""\
# Decomposition G: `p-47de0001`

VPD decomposition of **`t-freqtest47`**, which Linda Linsefors retrained herself with
the sink pretrain recipe (`pile_llama_simple_mlp-4L-768-untied-sinks.yaml`, identical to
t-87f91319's config) at seed 47, using the public PR #1002 pretrainer for 100k steps.
The model is included here under `pretrain_cache/spd-t-f4e40047/`. That's an alias,
because the config parser only accepts `t-<8hex>` ids.

Final evals: kl_ci_masked 0.407, ce_difference_ci_masked +0.250, L0 213,
PGD recon 0.751. Alive (sample mean CI > 1e-6 on 2.05M Pile tokens): 15,798 of 36,864.

`rope/inv_freq.npy` = t-freqtest47's **exact learned `inv_freq`**, the raw values at
the final step. Six slow planes ended slightly NEGATIVE (|w| <= 2.5e-4), so use the raw
values, never exp(log). `rope/inv_freq_trajectory.npz` holds the whole trajectory
(every 100 steps; keys steps, inv_freq, init). It confirms the trainable-inv_freq
mechanism: w0 goes 1.0 -> 1.57, and it lands on the spectrum recovered for seeds 45/46.
""")
    ,
}


@app.function(image=image, volumes={"/data": vol}, timeout=3 * 3600,
              secrets=[modal.Secret.from_name("wandb")])
def upload(name: str, inv_freq: list) -> str:
    import shutil
    from pathlib import Path

    import numpy as np
    import wandb

    cfg = RUNS[name]
    run_id, target = cfg["run"], cfg["target"]
    src = Path("/data/sink-models")
    out = Path("/tmp/bundle")
    rdir = out / "runs" / run_id
    (rdir / "ckpts" / str(STEP)).mkdir(parents=True)
    for f in ("launch_config.yaml", "metrics.jsonl"):
        shutil.copy2(src / "runs" / run_id / f, rdir / f)
    ck = src / "runs" / run_id / "ckpts" / str(STEP)
    shutil.copytree(ck / "decomposition", rdir / "ckpts" / str(STEP) / "decomposition")
    shutil.copy2(ck / "_CHECKPOINT_METADATA", rdir / "ckpts" / str(STEP))
    shutil.copytree(src / "pretrain_cache" / f"spd-{target}",
                    out / "pretrain_cache" / f"spd-{target}")
    (out / "rope").mkdir()
    np.save(out / "rope" / "inv_freq.npy", np.asarray(inv_freq, np.float64))
    if name == "G":
        shutil.copy2(src / "runs" / "t-freqtest47" / "inv_freq_trajectory.npz",
                     out / "rope" / "inv_freq_trajectory.npz")
    readme = cfg["header"] + "\n" + COMMON.replace("{run}", run_id).replace(
        "{nll}", cfg["nll"])
    (out / "README.md").write_text(readme, encoding="utf-8")

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{name}: bundle {size / 1e9:.2f} GB", flush=True)

    run = wandb.init(entity=ENTITY, project=PROJECT, name=f"upload-{name}-{run_id}",
                     job_type="upload", notes=readme.split("\n")[2])
    art = wandb.Artifact(f"{run_id}-decomposition-step{STEP}", type="decomposition",
                         description=readme,
                         metadata={"name": name, "run_id": run_id, "target": target,
                                   "step": STEP, "param_decomp_commit": "82a67f71c"})
    art.add_dir(str(out))
    run.log_artifact(art, aliases=["latest", f"step{STEP}"])
    art.wait()
    run.finish()
    return f"{name}: {ENTITY}/{PROJECT}/{art.name} ({size / 1e9:.2f} GB)"


@app.local_entrypoint()
def main() -> None:
    from pathlib import Path

    import numpy as np

    root = Path(__file__).resolve().parents[3]
    f = np.exp(np.load(root / "sink-models" / "hide" / "cache"
                       / "fitted_freqs_avg.npz")["log_inv_freq"])
    d = np.load(root / "own-pretrain" / "hide" / "cache" / "inv_freq_trajectory.npz")
    g = d["inv_freq"][int(np.argmax(d["steps"]))]
    assert f.shape == g.shape == (64,) and (g < 0).sum() == 6
    for msg in upload.starmap([("F", f.tolist()), ("G", g.tolist())]):
        print(msg)
