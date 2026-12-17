"""Modal launcher for decomposition "J" (p-47de0002, provisional name): H's recipe on G's
model t-freqtest47 -- the other half of the G<->H recipe swap (neuron-alignment/report.md;
the first half, "I", is train_swap_modal.py).

H was trained with internal code; its recipe exists publicly only at param-decomp commit
7b1197d (latest main), which supports tied, sink-free targets only. So:
  * the image installs 7b1197d and OVERWRITES targets/llama_simple_mlp.py with
    port_7b1197d/llama_simple_mlp.py (attention sinks + untied head, ported from PR #1002;
    rebuild it with port_7b1197d/make_patched.py);
  * the RoPE spectrum is freqtest47's exact learned one (raw final row of
    runs/t-freqtest47/inv_freq_trajectory.npz), monkeypatched into plain_rope_inv_freq;
  * data = the format-v2 copy with document_ids = 0 (prestage_v2_data_modal.py).
Config: config_J_freqtest47_Hrecipe.yaml (deviations from H documented in its header).

Modes:
  modal run .../train_J_modal.py --mode validate   1 GPU: target NLL through the port
  modal run .../train_J_modal.py --mode check      config parse + resolve (CPU)
  modal run .../train_J_modal.py --mode smoke [--batch N] [--gpu H200:8]   no retries
  modal deploy .../train_J_modal.py ; modal run .../train_J_modal.py --mode full [--gpu ...]
  add --cont to smoke/full: init from J's final ckpt (run p-47de0003; smoke p-47de000f)
  add --faith 100|10 to full: J's recipe with FaithfulnessLoss coeff 1000 -> 100/10
    (runs p-47de0004 / p-47de0005; fresh init, everything else identical to J)
"""

import modal

app = modal.App("recipe-swap-J")
vol = modal.Volume.from_name("vpd-4layer")

COMMIT = "7b1197d091c381f06861e09404da7b91d9b78246"
PORT = __import__("pathlib").Path(__file__).parent / "port_7b1197d" / "llama_simple_mlp.py"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{COMMIT}")
    .add_local_file(PORT, "/root/port/llama_simple_mlp.py")
)


def _install_port() -> None:
    """Overwrite the installed 7b1197d target module with the sink/untied port. Must run
    before anything imports param_decomp.targets.llama_simple_mlp."""
    import importlib.util
    import shutil
    import sys

    assert "param_decomp.targets.llama_simple_mlp" not in sys.modules
    dst = importlib.util.find_spec("param_decomp").submodule_search_locations[0] + "/targets/llama_simple_mlp.py"
    shutil.copyfile("/root/port/llama_simple_mlp.py", dst)
    # site-packages may hold unchecked-hash .pyc files that ignore the new source
    import glob, os
    for pyc in glob.glob(os.path.dirname(dst) + "/__pycache__/llama_simple_mlp*.pyc"):
        os.remove(pyc)
    from param_decomp.targets import llama_simple_mlp as lsm

    assert hasattr(lsm, "AttentionSinkFrozenAttn"), lsm.__file__


DATA_ROOT = "/data/sink-models"
TRAJ = f"{DATA_ROOT}/runs/t-freqtest47/inv_freq_trajectory.npz"
CACHE = f"{DATA_ROOT}/pretrain_cache/spd-t-freqtest47"
RUN_ID = "p-47de0002"
SMOKE_RUN_ID = "p-47de000a"
# --cont: a second 100k-step run of J's recipe initialized from J's final V/U + ci_fn
# (7b1197d's `resume_provenance` fine-tune: fresh optimizer/adversaries, schedules from step 0)
CONT_RUN_ID = "p-47de0003"
CONT_SMOKE_RUN_ID = "p-47de000f"
FAITH_RUN_IDS = {100.0: "p-47de0004", 10.0: "p-47de0005"}
CONT_PARENT = {"parent_run_dir": f"{DATA_ROOT}/runs/{RUN_ID}", "parent_step": 100000}


def _learned_spectrum():
    import numpy as np

    d = np.load(TRAJ)
    return np.asarray(d["inv_freq"][int(np.argmax(d["steps"]))], np.float64)


def _install_rope_patch() -> None:
    import jax.numpy as jnp

    from param_decomp.targets import llama_simple_mlp as lsm

    spec = _learned_spectrum()
    # build the array at call time: the loader calls this inside its CPU-staging context,
    # and 7b1197d's placement asserts every checkpoint array starts on CPU
    lsm.plain_rope_inv_freq = lambda cfg: jnp.asarray(spec, jnp.float32)
    assert hasattr(lsm, "AttentionSinkFrozenAttn"), "port file not installed"


def _bootstrap_env(cfg_text: str) -> None:
    import os

    import yaml

    from param_decomp.experiments.lm.runtime import RuntimeConfig

    runtime = RuntimeConfig.model_validate(yaml.safe_load(cfg_text)["runtime"])
    # Modal blocks NCCL all-to-all; compile them as local memcpys in EVERY jit (7b1197d passes
    # runtime.compiler_options only to some jits -- the CI-fn init jit failed without this)
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_use_memcpy_local_p2p=true").strip()
    os.environ.update(runtime.launch_env.as_env(os.environ.get("XLA_FLAGS")))


@app.function(image=image, volumes={"/data": vol}, gpu=["H100", "H200", "A100-80GB"], timeout=1800)
def validate() -> str:
    _install_port()
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    import numpy as np

    from param_decomp.lm.batch import LMBatchWithDocuments
    from param_decomp.targets import llama_simple_mlp as lsm
    from param_decomp.targets.lm_output import MaterializedOutputEdge
    from param_decomp.targets.testing import materialized_logits, run_clean

    rows = np.load("/data/pile_rows.npy")[64:128].astype(np.int32)
    # /pile_rows.npy rows are 512 tokens: score positions 0..510 against tokens 1..511
    x, y = jnp.asarray(rows[:, :512]), jnp.asarray(rows[:, 1:512])
    cfg = lsm.load_model_config(Path(CACHE))
    assert cfg.attention_sinks and not cfg.tie_word_embeddings, cfg
    out = []
    textbook = lsm.plain_rope_inv_freq
    for label, patch in [("learned RoPE", True), ("textbook RoPE (control)", False)]:
        if patch:
            _install_rope_patch()
        else:
            lsm.plain_rope_inv_freq = textbook
        model = lsm.load_target_from_pretrain_cache(Path(CACHE), cfg, jnp.float32,
                                                    MaterializedOutputEdge(), "xla")
        assert type(model.stacked.attn).__name__ == "AttentionSinkFrozenAttn"
        assert isinstance(model.lm_head, jax.Array), type(model.lm_head)
        nll = []
        for i in range(0, 64, 8):
            logits = materialized_logits(run_clean(
                model, LMBatchWithDocuments.from_unsegmented_sequences(x[i:i + 8])))
            lp = jax.nn.log_softmax(logits[:, :-1].astype(jnp.float32), -1)
            nll.append(-jnp.take_along_axis(lp, y[i:i + 8, :, None], -1).mean())
        out.append(f"{label}: NLL {float(np.mean(nll)):.4f}")
    return "; ".join(out) + "  (Torch load_sink(47) reference: 2.498)"


@app.function(image=image, volumes={"/data": vol}, timeout=1800)
def check(cfg_text: str) -> str:
    _install_port()
    from pathlib import Path

    _bootstrap_env(cfg_text)
    _install_rope_patch()
    Path("/tmp/config.yaml").write_text(cfg_text)
    from param_decomp.experiments.lm.config import load_config

    built, _ = load_config(Path("/tmp/config.yaml"), "p-00c0ffee", Path(DATA_ROOT))
    sites = built.target.sites
    return (f"config OK: {len(sites)} sites, total C {sum(s.C for s in sites)}, "
            f"steps {built.pd.steps}, batch {built.pd.batch_size}")


def _train_body(cfg_text: str, run_id: str) -> str:
    _install_port()
    import threading
    import time
    from pathlib import Path

    Path("/tmp/config.yaml").write_text(cfg_text)
    ckpt_dir = Path(DATA_ROOT) / "runs" / run_id / "ckpts"

    def committer():
        while True:
            time.sleep(300)
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print(f"volume commit failed (retrying later): {e}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    _bootstrap_env(cfg_text)
    if "t-f4e40047" in cfg_text:  # freqtest47's learned RoPE; t-9d2b8f02 is textbook
        _install_rope_patch()
    from param_decomp.experiments.lm.training import main as train_main

    t0 = time.time()
    import subprocess
    print("GPUS:", subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.splitlines()[0], flush=True)
    try:
        train_main(Path("/tmp/config.yaml"), Path(DATA_ROOT), 8, run_id)
    except Exception as e:  # jax exception types do not deserialize on the jax-free client
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"{type(e).__name__}: {e}"[:4000]) from None
    vol.commit()
    steps = sorted(int(p.name) for p in ckpt_dir.glob("*") if p.name.isdigit())
    return f"done in {time.time() - t0:.0f}s; checkpoints at steps {steps}"


_kw = dict(gpu="H100:8", cpu=32, memory=131072, volumes={"/data": vol},
           secrets=[modal.Secret.from_name("wandb")])


@app.function(image=image, timeout=7200, **{**_kw, "gpu": ["H200:8", "H100:8"]})
def smoke(cfg_text: str, run_id: str) -> str:
    return _train_body(cfg_text, run_id)


@app.function(image=image, timeout=86400,
              retries=modal.Retries(max_retries=5, initial_delay=10.0, backoff_coefficient=1.0),
              **{**_kw, "gpu": ["H100:8", "H200:8"]})
def train(cfg_text: str, run_id: str) -> str:
    return _train_body(cfg_text, run_id)


@app.local_entrypoint()
def main(mode: str = "validate", gpu: str = "H100:8", batch: int = 0, run_id: str = "",
         pool: int = 0, profile: int = 0, target: str = "freqtest47", sharding: str = "",
         allocator: str = "", cont: bool = False, faith: float = 0.0) -> None:
    """Diagnostics: --pool N (per-element adversary pool), --profile N (jax.profiler trace of
    N steps into <run_dir>/profile, then exit), --target pile (H's own model t-9d2b8f02,
    no sinks/untied head -> the port is not exercised)."""
    from pathlib import Path

    import yaml

    fallback = gpu == "any"  # smoke only: the decorator's [H200:8, H100:8] list, whichever is free
    if mode == "validate":
        print(validate.remote())
        return
    cfg = yaml.safe_load((Path(__file__).resolve().parent / "config_J_freqtest47_Hrecipe.yaml").read_text())
    if batch:  # keep H's TOTAL adversary pool (8192 particles) fixed
        cfg["pd"]["batch_size"] = batch
        pool_cfg = next(m for m in cfg["pd"]["loss_metrics"] if "pool" in m)["pool"]
        pool_cfg["size_per_batch_element"] = 8192 // batch
        cfg["run_name"] = cfg["run_name"].replace("-b256-", f"-b{batch}-")
        cfg["wandb"]["tags"] = [t if t != "batch-256" else f"batch-{batch}" for t in cfg["wandb"]["tags"]]
    if pool:  # diagnostic override of the per-element adversary pool size
        next(m for m in cfg["pd"]["loss_metrics"] if "pool" in m)["pool"]["size_per_batch_element"] = pool
        cfg["run_name"] += f"-pool{pool}"
    if target == "pile":
        cfg["target"]["spec"]["run_path"] = "goodfire/spd/runs/t-9d2b8f02"
        cfg["run_name"] += "-pileTarget"
    else:
        assert target == "freqtest47", target
    if allocator == "platform":  # diagnostic: the (13x slower here) platform allocator
        cfg["runtime"]["launch_env"]["xla_python_client_allocator"] = "platform"
        cfg["run_name"] += "-platform"
    if sharding:  # diagnostic: e.g. zero1 (all-gather staging) instead of owner (all-to-all)
        cfg["runtime"]["sharding"] = sharding
        cfg["run_name"] += f"-{sharding}"
    if cont:
        cfg["resume_provenance"] = CONT_PARENT
        cfg["run_name"] += "-cont"
        cfg["wandb"]["tags"].append("continued-from-p-47de0002")
    if faith:  # J's recipe with a lower faithfulness coefficient (J: 1000)
        assert not cont and faith in FAITH_RUN_IDS, faith
        faith_cfg = next(m for m in cfg["pd"]["loss_metrics"] if m.get("type") == "FaithfulnessLoss")
        assert faith_cfg["coeff"] == 1000.0, faith_cfg
        faith_cfg["coeff"] = faith
        cfg["run_name"] += f"-faith{faith:g}"
        cfg["wandb"]["tags"].append(f"faithfulness-{faith:g}")
    if profile:
        cfg["runtime"]["profiling"] = {"kind": "ad_hoc", "steps": profile}
        cfg["run_name"] += f"-profile{profile}"
    if mode == "check":
        print(check.remote(yaml.safe_dump(cfg, sort_keys=False)))
        return
    if mode == "smoke":
        cfg["run_name"] += f"-smoke-b{cfg['pd']['batch_size']}"
        cfg["pd"]["steps"] = 300
        cfg["cadence"]["train_log_every"] = 25
        cfg["cadence"]["checkpointing"]["save_every"] = 300
        cfg["eval"]["every"] = 150
        cfg["eval"]["slow_every"] = 300
        print((smoke if fallback else smoke.with_options(gpu=gpu)).remote(yaml.safe_dump(cfg, sort_keys=False),
                                                  run_id or (CONT_SMOKE_RUN_ID if cont else SMOKE_RUN_ID)))
        return
    assert mode == "full", mode
    fn = modal.Function.from_name(app.name, "train")  # decorator: [H100:8, H200:8] fallback
    if not fallback:
        fn = fn.with_options(gpu=gpu)
    rid = run_id or (FAITH_RUN_IDS[faith] if faith else CONT_RUN_ID if cont else RUN_ID)
    call = fn.spawn(yaml.safe_dump(cfg, sort_keys=False), rid)
    print(f"spawned J ({rid}) server-side; call id {call.object_id}")
