"""Modal launcher: pretrain a NEW 2-layer SimpleStories attention-sink LM
("t-simplesink48") — the simple_2l architecture (2L, d 192, 6 heads / 3 KV
heads, MLP 768, n_ctx 512, vocab 4019, full-head rotary) PLUS the two sink-model
architecture changes: `tie_word_embeddings: false` and `attention_sinks: true`
(GPT-OSS one learned zero-value sink logit per query head; the public
`causal_sink_sdpa` handles GQA via repeat_kv internally).

Training recipe = the original simple_2l pretrain (gf6rbga0 final_config:
100k iterations, 32,768 tokens/step = global batch 64 x 512, lr 1e-4,
warmup 600, decay to 0.1x, wd 0.1, grad clip 1.0, float32), seed 48.
Data = datasets/simplestories_tok_512 on volume vpd-4layer (prestaged by
prestage_simple_data_modal.py: ~stories tokenized with the simple_2l WordPiece
tokenizer incl. [EOS] boundaries, packed into 513-token rows; the ~10k-step
epochs repeat with fresh shuffles, ~9-10 epochs over the run — the original
also consumed ~8 epochs).

Like pretrain_modal.py (t-freqtest47): inv_freq is TRAINABLE in the public
pretrainer (16 planes here, head_dim 32), so the trajectory is recorded to
<run_dir>/inv_freq_trajectory.npz — needed at load time because the safetensors
export drops the learned inv_freq. Same patches: trajectory recording, fixed
spd- cache dir, periodic volume commits, sharding-correct resume (harmless on
one GPU).

Run (PowerShell; always PYTHONUTF8=1 PYTHONIOENCODING=utf-8 for modal on Windows):
  modal run own-pretrain/hide/pretrain_simple_modal.py --mode smoke   (500 steps, A10G)
  modal deploy own-pretrain/hide/pretrain_simple_modal.py             (once, + after edits)
  modal run own-pretrain/hide/pretrain_simple_modal.py --mode full    (100k steps)
--mode full .spawn()s on the DEPLOYED app and exits (substrate-recipe item 5;
never leave an attached client on a long run). Do NOT launch full twice
concurrently — the second container would race the first on the same run dir.
Relaunching full (once nothing is in flight) resumes from the latest orbax ckpt.

Monitor: wandb project "param-decomp", group "own-pretrain", run t-simplesink48;
final model /data/sink-models/pretrain_cache/spd-t-simplesink48/.
"""

import modal

app = modal.App("own-pretrain-simplesink48")
vol = modal.Volume.from_name("vpd-4layer")

SINK_COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"  # PR #1002 loader/pretrainer
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{SINK_COMMIT}"
    )
)

DATA_ROOT = "/data/sink-models"
FULL_RUN_ID = "t-simplesink48"
SMOKE_RUN_ID = "t-simplesink48-smoke"

BASE_CFG = {
    "run_name": "simplestories_llama_simple_mlp-2L-192-untied-sinks",
    "seed": 48,
    "dp": None,  # single process, 1 local GPU
    "gpus_per_node": 1,
    "dtype": "float32",  # the original simple_2l pretrain dtype (tiny model)
    "global_batch": 64,  # = 32,768 tokens/step, the original total_batch_size
    "num_iterations": 100000,
    "warmup_iters": 600,
    "learning_rate": 1e-4,
    "learning_rate_decay_frac": 0.1,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "log_every": 100,
    "val_every": 1000,
    "val_steps": 20,
    "save_every": 1000,
    "keep_last": 2,
    "model": {
        "model_type": "LlamaSimpleMLP",
        "tie_word_embeddings": False,
        "attention_sinks": True,
        "block_size": 512,
        "vocab_size": 4019,
        "n_layer": 2,
        "n_head": 6,
        "n_embd": 192,
        "n_intermediate": 768,
        "rotary_base": 10000,
        "n_ctx": 512,
        "n_key_value_heads": 3,
        "rms_norm_eps": 1e-6,
    },
    "data": {"kind": "name", "name": "simplestories_tok_512"},
    "val_data": None,
    "data_root": DATA_ROOT,
    "wandb": {"project": "param-decomp", "group": "own-pretrain"},
}


@app.function(
    image=image,
    gpu="A10G",
    cpu=8,
    memory=32768,
    volumes={"/data": vol},
    timeout=86400,
    secrets=[modal.Secret.from_name("wandb")],
    retries=modal.Retries(max_retries=5, initial_delay=10.0, backoff_coefficient=1.0),
)
def train(cfg_dict: dict, run_id: str) -> str:
    import json
    import threading
    import time
    from pathlib import Path

    import numpy as np

    def committer() -> None:
        while True:
            time.sleep(300)
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print(f"volume commit failed (retrying later): {e}", flush=True)

    threading.Thread(target=committer, daemon=True).start()

    import param_decomp.pretrain.train as T
    from param_decomp.pretrain.config import PretrainConfig
    from param_decomp.pretrain.models import _plain_rope_inv_freq

    cfg = PretrainConfig.model_validate({**cfg_dict, "run_id": run_id})
    run_dir = Path(DATA_ROOT) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    traj_path = run_dir / "inv_freq_trajectory.npz"
    init_inv = np.asarray(_plain_rope_inv_freq(cfg.model), np.float64)  # (16,) here

    steps: list[int] = []
    freqs: list[np.ndarray] = []
    losses: list[tuple[int, float]] = []
    if traj_path.exists():
        old = np.load(traj_path)
        steps = [int(s) for s in old["steps"]]
        freqs = [f for f in old["inv_freq"]]
        print(f"loaded existing trajectory: {len(steps)} snapshots", flush=True)

    def save_traj() -> None:
        tmp = traj_path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            steps=np.asarray(steps, np.int64),
            inv_freq=np.asarray(freqs, np.float32),
            init=init_inv.astype(np.float32),
        )
        tmp.replace(traj_path)

    # ---- patch 1: capture the latest TrainState from the jitted step wrapper
    latest: dict = {}
    orig_make_train_step = T.make_train_step

    def make_train_step(cfg_, optimizer):  # noqa: ANN001, ANN202
        inner = orig_make_train_step(cfg_, optimizer)

        def step_fn(state, tokens):  # noqa: ANN001, ANN202
            state, loss = inner(state, tokens)
            latest["state"] = state
            return state, loss

        return step_fn

    T.make_train_step = make_train_step

    # ---- patch 2: snapshot inv_freq at every train-loss log
    orig_log = T.MetricsSink.log

    def log(self, step: int, record: dict) -> None:  # noqa: ANN001
        if "train_loss" in record and "state" in latest:
            inv = np.asarray(latest["state"].model.inv_freq, np.float64)
            drift = inv - init_inv
            record = {
                **record,
                "inv_freq_0": float(inv[0]),
                "inv_freq_drift_l2": float(np.linalg.norm(drift)),
                "inv_freq_drift_linf": float(np.abs(drift).max()),
                "inv_freq_logdrift_l2": float(np.linalg.norm(np.log(np.abs(inv) / init_inv))),
            }
            while steps and steps[-1] >= step:  # resume overlap
                steps.pop(), freqs.pop()
            steps.append(step)
            freqs.append(inv.astype(np.float32))
            save_traj()
            losses.append((step, float(record["train_loss"])))
        orig_log(self, step, record)

    T.MetricsSink.log = log

    # ---- patch 3: fixed spd- cache prefix
    T._cache_dir = lambda cfg_, paths: Path(DATA_ROOT) / "pretrain_cache" / f"spd-{run_id}"

    # ---- patch 4: sharding-correct resume (see pretrain_modal.py; on a single
    # GPU the re-place is a no-op for model leaves but still fixes the
    # uncommitted-scalar adam counts)
    import equinox as eqx
    import jax

    n_dev = len(jax.devices())
    orig_restore = T._restore_latest

    def _restore_latest(mgr, reference):  # noqa: ANN001, ANN202
        out = orig_restore(mgr, reference)
        if out is None:
            return None
        state, step = out

        def _fix(got, ref):  # noqa: ANN001, ANN202
            if not eqx.is_array(ref):
                return got
            if hasattr(ref, "devices") and len(ref.devices()) >= n_dev and hasattr(ref, "sharding"):
                return jax.device_put(got, ref.sharding)
            return np.asarray(got)

        return jax.tree.map(_fix, state, reference), step

    T._restore_latest = _restore_latest

    T._enable_compilation_cache(cfg.paths)
    t0 = time.time()
    T.train(cfg)
    vol.commit()

    final = np.asarray(freqs[-1], np.float64)
    drift_l2 = float(np.linalg.norm(final - init_inv))
    cache = Path(DATA_ROOT) / "pretrain_cache" / f"spd-{run_id}"
    return json.dumps(
        {
            "run_id": run_id,
            "seconds": round(time.time() - t0),
            "loss_head": losses[:3],
            "loss_tail": losses[-3:],
            "inv_freq_drift_l2": drift_l2,
            "cache_files": sorted(p.name for p in cache.glob("*")),
            "traj_snapshots": len(steps),
        },
        indent=2,
    )


@app.local_entrypoint()
def main(mode: str = "smoke") -> None:
    if mode == "smoke":
        cfg = {
            **BASE_CFG,
            "run_name": BASE_CFG["run_name"] + "-smoke",
            "num_iterations": 500,
            "log_every": 50,
            "val_every": 250,
            "val_steps": 5,
            "save_every": 250,
        }
        print(train.remote(cfg, SMOKE_RUN_ID))
        return
    assert mode == "full", mode
    try:
        call = modal.Function.from_name(app.name, "train").spawn(BASE_CFG, FULL_RUN_ID)
    except modal.exception.NotFoundError:
        raise SystemExit(
            f"app '{app.name}' is not deployed yet -- run:\n"
            f"  modal deploy own-pretrain/hide/pretrain_simple_modal.py\nthen retry --mode full."
        )
    print(f"spawned server-side; function call id: {call.object_id}")
    print(f"Monitor: wandb run {FULL_RUN_ID}, or: modal app logs {app.name}")
