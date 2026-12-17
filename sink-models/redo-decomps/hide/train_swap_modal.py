"""Modal launcher for the G<->H recipe-swap decompositions (neuron-alignment/report.md).

Decomposition "I" (p-9d2b0001, provisional name): G's recipe (config_I_pile4l_Grecipe.yaml)
on H's model, the original pile_4l target t-9d2b8f02. Same public trainer, commit and
substrate as F/G (train_modal.py, CLAUDE.md Modal substrate recipe), but NO RoPE patch:
t-9d2b8f02 really was trained with textbook base-1e4 RoPE, so the library's
plain_rope_inv_freq is already correct.

Modes:
  modal run sink-models/redo-decomps/hide/train_swap_modal.py --mode check
      config parse + resolve only (CPU container).
  modal run sink-models/redo-decomps/hide/train_swap_modal.py --mode smoke
      600-step run on 8xH100 (run id p-9d2b000a), attached, NO retries.
  modal deploy sink-models/redo-decomps/hide/train_swap_modal.py   (once + after edits)
  modal run sink-models/redo-decomps/hide/train_swap_modal.py --mode full
      spawns `train` on the DEPLOYED app and exits (fully server-side, ~14 h).
      Relaunching resumes from the latest checkpoint. Never launch while a full
      run is in flight (check `modal app list` / wandb first).
"""

import modal

app = modal.App("recipe-swap")
vol = modal.Volume.from_name("vpd-4layer")

SINK_COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{SINK_COMMIT}"
    )
)

DATA_ROOT = "/data/sink-models"
CONFIGS = {"I": "config_I_pile4l_Grecipe.yaml"}
RUN_IDS = {"I": "p-9d2b0001"}
SMOKE_RUN_IDS = {"I": "p-9d2b000a"}


def _bootstrap_env(cfg_text: str) -> None:
    """Mimic experiments/lm/run.py: launch_env into os.environ BEFORE importing jax."""
    import os

    import yaml

    from param_decomp.experiments.lm.runtime import RuntimeConfig

    runtime = RuntimeConfig.model_validate(yaml.safe_load(cfg_text)["runtime"])
    os.environ.update(runtime.launch_env.as_env())


@app.function(image=image, volumes={"/data": vol}, timeout=1800)
def check(cfg_text: str) -> str:
    from pathlib import Path

    _bootstrap_env(cfg_text)
    Path("/tmp/config.yaml").write_text(cfg_text)
    from param_decomp.experiments.lm.config import load_config

    built, _ = load_config(Path("/tmp/config.yaml"), "p-00c0ffee", Path(DATA_ROOT))
    sites = built.target.sites
    return (f"config OK: {len(sites)} sites, total C {sum(s.C for s in sites)}, "
            f"steps {built.pd.steps}, batch {built.pd.batch_size}, seed {built.pd.seed}")


def _train_body(cfg_text: str, run_id: str) -> str:
    import threading
    import time
    from pathlib import Path

    Path("/tmp/config.yaml").write_text(cfg_text)
    ckpt_dir = Path(DATA_ROOT) / "runs" / run_id / "ckpts"

    def committer():  # checkpoints survive an unclean container death
        while True:
            time.sleep(300)
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print(f"volume commit failed (retrying later): {e}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    _bootstrap_env(cfg_text)
    from param_decomp.experiments.lm.training import main as train_main

    t0 = time.time()
    train_main(Path("/tmp/config.yaml"), Path(DATA_ROOT), 8, run_id)
    vol.commit()
    steps = sorted(int(p.name) for p in ckpt_dir.glob("*") if p.name.isdigit())
    return f"done in {time.time() - t0:.0f}s; checkpoints at steps {steps}"


_kw = dict(gpu="H100:8", cpu=32, memory=131072, volumes={"/data": vol},
           secrets=[modal.Secret.from_name("wandb")])


@app.function(image=image, timeout=7200, **_kw)
def smoke(cfg_text: str, run_id: str) -> str:
    return _train_body(cfg_text, run_id)


@app.function(image=image, timeout=86400,
              retries=modal.Retries(max_retries=5, initial_delay=10.0, backoff_coefficient=1.0),
              **_kw)
def train(cfg_text: str, run_id: str) -> str:
    return _train_body(cfg_text, run_id)


@app.local_entrypoint()
def main(mode: str = "check", which: str = "I", gpu: str = "H100:8") -> None:
    """--gpu: Modal GPU spec, e.g. H200:8 when 8xH100 capacity is unavailable (same
    Hopper arch, so the H100 substrate recipe carries over unchanged)."""
    from pathlib import Path

    import yaml

    cfg_text = (Path(__file__).resolve().parent / CONFIGS[which]).read_text()
    if mode == "check":
        print(check.remote(cfg_text))
        return
    if mode == "smoke":
        cfg = yaml.safe_load(cfg_text)
        cfg["run_name"] += "-smoke"
        cfg["pd"]["steps"] = 600
        cfg["cadence"]["train_log_every"] = 50
        cfg["cadence"]["checkpointing"]["save_every"] = 300
        cfg["eval"]["every"] = 200
        print(smoke.with_options(gpu=gpu).remote(yaml.safe_dump(cfg, sort_keys=False),
                                                  SMOKE_RUN_IDS[which]))
        return
    assert mode == "full", mode
    try:
        fn = modal.Function.from_name(app.name, "train").with_options(gpu=gpu)
        call = fn.spawn(cfg_text, RUN_IDS[which])
    except modal.exception.NotFoundError:
        raise SystemExit(f"app '{app.name}' not deployed -- run: modal deploy {__file__}")
    print(f"spawned {which} ({RUN_IDS[which]}) server-side; call id {call.object_id}")
