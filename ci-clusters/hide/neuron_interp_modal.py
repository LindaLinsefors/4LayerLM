"""Modal jobs for the neuron-interpretability comparison (F, sink seed 45):
are MLP neurons whose two F components stayed a neuron-aligned pair
(c_fc:i + down_proj:i co-firing at r > 0.9) more interpretable than neurons
whose components did not?

Local entrypoint selects, per layer, N_PER paired neurons (random, seed 0)
and N_PER unpaired neurons with both components alive, matched one-to-one on
log10 sample mean CI of the c_fc component (greedy nearest, no replacement) ->
cache/neuron_interp_selection.json.  Then two GPU jobs over the same 4,000
cached Pile rows (2,048,000 tokens):

  comp_fires  (JAX, sink PR commit, fitted RoPE = F's training forward):
      per selected component the CI > 0.1 firing mask over ALL tokens,
      bit-packed, + CI sum  -> /data/nf_comp_fires_F.npz
      keys: "units" (K,3) int32 [layer, kind(0=c_fc,1=down), id],
            "fires" (K, T/8) uint8 packed, "ci_sum" (K,), "T"
  neuron_acts (Torch port of the target, same fitted RoPE):
      per selected neuron the post-GELU activation of hidden unit i, stored
      sparsely where a > SPARSE_FRAC * max_i (positions int32 + value f16)
      -> /data/nf_neuron_acts_45.npz
      keys: "neurons" (N,2) int32 [layer, id], "amax" (N,), "n_store" (N,),
            "pos" concatenated int32, "val" concatenated float16, "T"

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run ci-clusters/hide/neuron_interp_modal.py
Then: modal volume get vpd-4layer /nf_comp_fires_F.npz /nf_neuron_acts_45.npz ci-clusters/hide/cache/
"""
from pathlib import Path

import modal

app = modal.App("ci-clusters-neuron-interp")
vol = modal.Volume.from_name("vpd-4layer")

COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"
jax_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "zstd")
    .pip_install(
        f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{COMMIT}"
    )
)
HERE_LOCAL = Path(__file__).resolve().parent if modal.is_local() else None
torch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "safetensors", "pyyaml", "numpy")
    .add_local_file(str(HERE_LOCAL.parents[1] / "prev_paper" / "model_def.py")
                    if HERE_LOCAL else __file__, "/root/model_def.py")   # inert in-container
)

RUN, STEP = "p-c45e0001", 100000
TARGET = "spd-t-87f91319"
FIRE_THRESH = 0.1
SPARSE_FRAC = 0.1
N_PER = 20           # neurons per group per layer
KINDS = ["mlp.c_fc", "mlp.down_proj"]


@app.function(image=jax_image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def comp_fires(inv_freq: list, units: list) -> None:
    """units: list of [layer, kind, id]."""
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
    placed, ci_fn = loaded.placed, loaded.ci_fn
    keys = ci_fn.fn.capture_keys
    rows = np.load("/data/pile_rows.npy")

    with jax.set_mesh(loaded.mesh):
        logits = np.asarray(placed.clean_forward(jnp.asarray(rows[:8]), keys).output, np.float32)
    lg = logits[:, :-1]
    lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
    nll = float((lse - np.take_along_axis(lg, rows[:8, 1:][..., None], -1)[..., 0]).mean())
    print(f"F target NLL (fitted RoPE): {nll:.3f}", flush=True)
    assert nll < 4.0

    units = np.asarray(units, np.int64)
    sites = [f"h.{l}.{KINDS[k]}" for l in range(4) for k in range(2)]
    by_site = {s: np.nonzero([f"h.{u[0]}.{KINDS[u[1]]}" == s for u in units])[0]
               for s in sites}
    order = np.concatenate([by_site[s] for s in sites])       # unit order of output columns
    idx = {s: jnp.asarray(units[by_site[s], 2].astype(np.int32)) for s in sites}
    K = len(units)

    @eqx.filter_jit
    def step_fn(placed, ci_fn, tokens):
        caps = placed.clean_forward(tokens, keys).captures
        pre = ci_preactivations(ci_fn, select_captures(caps, keys), remat=False)
        cols = [jnp.clip(pre[s], 0.0, 1.0).reshape(-1, pre[s].shape[-1])[:, idx[s]]
                for s in sites]
        c = jax.sharding.reshard(jnp.concatenate(cols, axis=1), P(None, None))
        return (c > FIRE_THRESH), c.sum(0)

    B = 16
    T = rows.size
    fires = np.zeros((K, T // 8), np.uint8)
    ci_sum = np.zeros(K, np.float64)
    t0 = time.time()
    with jax.set_mesh(loaded.mesh):
        for bi, i in enumerate(range(0, len(rows), B)):
            m, s = step_fn(placed, ci_fn, jnp.asarray(rows[i:i + B]))
            m = np.asarray(m).T                                   # (K_ordered, B*512)
            packed = np.packbits(m, axis=1)                       # (K, B*512/8)
            fires[order, i * 512 // 8:(i + B) * 512 // 8] = packed
            ci_sum[order] += np.asarray(s, np.float64)
            if bi % 50 == 0:
                print(f"comp batch {bi + 1}/250 {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed("/data/nf_comp_fires_F.npz", units=units.astype(np.int32),
                        fires=fires, ci_sum=ci_sum, T=np.array(T))
    vol.commit()
    print(f"saved /data/nf_comp_fires_F.npz ({time.time() - t0:.0f}s)", flush=True)


@app.function(image=torch_image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def neuron_acts(inv_freq: list, neurons: list) -> None:
    """neurons: list of [layer, id]."""
    import sys
    import time

    import numpy as np
    import torch
    import yaml
    from safetensors.torch import load_file

    sys.path.insert(0, "/root")
    from model_def import LlamaSimpleMLP, LlamaSimpleMLPConfig

    tdir = Path("/data/sink-models/pretrain_cache") / TARGET
    cfg = yaml.safe_load(open(tdir / "model_config.yaml"))
    cfg.setdefault("model_type", "LlamaSimpleMLP")
    cfg.setdefault("flash_attention", False)
    model = LlamaSimpleMLP(LlamaSimpleMLPConfig(**cfg))
    missing, unexpected = model.load_state_dict(load_file(tdir / "model_step_100000.safetensors"),
                                                strict=False)
    assert set(missing) <= {"lm_head.weight"} and not unexpected
    model.eval().requires_grad_(False)
    inv = torch.tensor(np.asarray(inv_freq, np.float32))
    pos = torch.arange(model.config.n_ctx, dtype=torch.float32)
    emb = torch.cat([pos[:, None] * inv[None, :]] * 2, dim=-1)
    for block in model.h:
        block.attn.rotary_sin.copy_(emb.sin())
        block.attn.rotary_cos.copy_(emb.cos())
    model.cuda()

    rows = torch.from_numpy(np.load("/data/pile_rows.npy")).long()
    with torch.no_grad():
        lg = model(rows[:8].cuda())[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                                rows[:8, 1:].reshape(-1).cuda()).item()
    print(f"sink45 target NLL (fitted RoPE): {nll:.3f}", flush=True)
    assert nll < 4.0

    neurons = np.asarray(neurons, np.int64)
    N = len(neurons)
    per_layer = {l: torch.tensor(neurons[neurons[:, 0] == l, 1]).cuda() for l in range(4)}
    slot = {l: np.nonzero(neurons[:, 0] == l)[0] for l in range(4)}
    grabbed = {}

    def hook(l):
        def f(mod, inp, out):
            grabbed[l] = out[..., per_layer[l]].reshape(-1, len(per_layer[l]))
        return f
    for l in range(4):
        model.h[l].mlp.gelu.register_forward_hook(hook(l))

    B = 16
    T = rows.numel()
    t0 = time.time()
    # pass 1: per-neuron max
    amax = np.zeros(N, np.float32)
    with torch.no_grad():
        for i in range(0, len(rows), B):
            model(rows[i:i + B].cuda())
            for l in range(4):
                amax[slot[l]] = np.maximum(amax[slot[l]], grabbed[l].max(0).values.cpu().numpy())
    print(f"pass 1 done {time.time() - t0:.0f}s; max act range {amax.min():.2f}-{amax.max():.2f}",
          flush=True)
    # pass 2: sparse store above SPARSE_FRAC * max
    thr = torch.tensor(SPARSE_FRAC * amax).cuda()
    pos_l, val_l = [[] for _ in range(N)], [[] for _ in range(N)]
    with torch.no_grad():
        for i in range(0, len(rows), B):
            model(rows[i:i + B].cuda())
            for l in range(4):
                a = grabbed[l]
                m = a > thr[slot[l]][None, :]
                nz = m.nonzero()
                if len(nz) == 0:
                    continue
                t_idx, u_idx = nz[:, 0].cpu().numpy() + i * 512, nz[:, 1].cpu().numpy()
                vals = a[m].half().cpu().numpy()
                for u in np.unique(u_idx):
                    sel = u_idx == u
                    pos_l[slot[l][u]].append(t_idx[sel])
                    val_l[slot[l][u]].append(vals[sel])
    n_store = np.array([sum(len(p) for p in pl) for pl in pos_l])
    np.savez_compressed("/data/nf_neuron_acts_45.npz", neurons=neurons.astype(np.int32),
                        amax=amax, n_store=n_store,
                        pos=np.concatenate([p for pl in pos_l for p in pl]).astype(np.int32),
                        val=np.concatenate([v for vl in val_l for v in vl]).astype(np.float16),
                        T=np.array(T))
    vol.commit()
    print(f"saved /data/nf_neuron_acts_45.npz ({time.time() - t0:.0f}s), "
          f"stored {n_store.sum():,} entries", flush=True)


@app.local_entrypoint()
def main() -> None:
    import concurrent.futures as cf
    import json

    import numpy as np

    here = HERE_LOCAL
    root = here.parents[1]
    lif = np.exp(np.load(root / "sink-models" / "hide" / "cache"
                         / "fitted_freqs_avg.npz")["log_inv_freq"]).tolist()

    z = np.load(here / "cache" / "cross_ci_F.npz")
    site, ids, mean = z["site"].astype(int), z["ids"].astype(int), z["mean"]
    sites = [str(s) for s in z["sites"]]
    clusters = np.load(here / "cache" / "clusters_F.npz", allow_pickle=True)["members"]
    layer = np.array([int(sites[s].split(".")[1]) for s in site])
    kind = np.array([sites[s].split(".", 2)[2] for s in site])

    paired = set()
    for c in clusters:
        have = {(layer[x], ids[x], kind[x]) for x in c}
        paired |= {(l, i) for l, i, k in have if k == "mlp.c_fc" and (l, i, "mlp.down_proj") in have}
    alive = {(l, i, k): m for l, i, k, m in zip(layer, ids, kind, mean)}
    rng = np.random.default_rng(0)
    selection = {}
    for l in range(4):
        both = [i for i in range(3072)
                if (l, i, "mlp.c_fc") in alive and (l, i, "mlp.down_proj") in alive]
        pr = sorted(i for i in both if (l, i) in paired)
        un = [i for i in both if (l, i) not in paired]
        pick = rng.choice(pr, N_PER, replace=False)
        lc = {i: np.log10(alive[(l, i, "mlp.c_fc")]) for i in both}
        free = set(un)
        matched = []
        for i in pick:
            j = min(free, key=lambda j: abs(lc[j] - lc[i]))
            free.remove(j)
            matched.append(j)
        selection[l] = {"paired": [int(i) for i in pick], "unpaired": [int(j) for j in matched],
                        "n_paired_total": len(pr), "n_unpaired_total": len(un)}
        print(f"layer {l}: {len(pr)} paired / {len(un)} unpaired neurons with both comps alive; "
              f"picked {N_PER}+{N_PER}, median log10 CI(c_fc) "
              f"{np.median([lc[i] for i in pick]):.2f} vs {np.median([lc[j] for j in matched]):.2f}")
    (here / "cache" / "neuron_interp_selection.json").write_text(json.dumps(selection, indent=1))

    neurons = [[l, i] for l in range(4) for g in ("paired", "unpaired") for i in selection[l][g]]
    units = [[l, k, i] for l, i in neurons for k in range(2)]
    with cf.ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(comp_fires.remote, lif, units)
        f2 = ex.submit(neuron_acts.remote, lif, neurons)
        f1.result()
        f2.result()
