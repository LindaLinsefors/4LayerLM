"""Modal GPU jobs: add decompositions H, I, J, Jcont to the compare-decomps
widget (2026-10-15).

  H     = p-2e0f7537  pile_4l t-9d2b8f02, co-authors' task-1928 bundle,
                      public commit 7b1197d, textbook RoPE
  I     = p-9d2b0001  pile_4l t-9d2b8f02, G's recipe, sink-PR commit,
                      textbook RoPE
  J     = p-47de0002  freqtest47, H's recipe, 7b1197d + our sink/untied
                      port, freqtest47's raw learned RoPE
  Jcont = p-47de0003  J continued 100k steps (same loading as J)

Stage `stats` (one container per decomposition, ONE pass over the 4,000
cached Pile rows in 16-row batches) writes the same five per-decomposition
caches sink_stats_modal.py writes for C-G, all in its formats:
  /coci_<n>.npz  /top_tokens_<n>.npz  /act_signs_<n>.npz  /uv_<n>.npz
  /pos_fires_sink_<n>.npz

Cross co-CI (user decision 2026-10-15: skip every pair between a new
decomposition and old/newA/newB/C/D/E): stage `dumps` dumps the alive-CI
series of F, G, H, I, J, Jcont (alive sets passed in from the LOCAL
compare-decomps caches, so they match what build.py uses), stage `grams`
streams the six dumps once and writes the 14 pairs among them that involve
a new decomposition -> /cross_r_new4.npz (keys "<a>|<b>|<mod>|r", a before b
in old..G,H,I,J,Jcont order). F|G already exists in cross_r_G.npz.

Run (PYTHONUTF8=1 PYTHONIOENCODING=utf-8):
  modal run compare-decomps/hide/new_stats_modal.py --stage stats
  modal volume get vpd-4layer /<file> compare-decomps/hide/cache/   (x20)
  modal run compare-decomps/hide/new_stats_modal.py --stage dumps
  modal run compare-decomps/hide/new_stats_modal.py --stage grams
  modal volume get vpd-4layer /cross_r_new4.npz compare-decomps/hide/cache/
  modal run compare-decomps/hide/new_stats_modal.py --stage cleanup
"""
from pathlib import Path

import modal

app = modal.App("compare-decomps-new4")
vol = modal.Volume.from_name("vpd-4layer")

SINK_COMMIT = "82a67f71c21d9cc9832f2dfced69c4f03d68e992"
C7B = "7b1197d091c381f06861e09404da7b91d9b78246"
HERE = Path(__file__).resolve().parent if modal.is_local() else Path("/")
PORT = HERE.parents[1] / "sink-models/redo-decomps/hide/port_7b1197d/llama_simple_mlp.py" \
    if modal.is_local() else Path("/root/port/llama_simple_mlp.py")

image_sink = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
              .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{SINK_COMMIT}"))
image_7b = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
            .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{C7B}")
            .add_local_file(PORT, "/root/port/llama_simple_mlp.py"))
gram_image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "numpy")

SINK_ROOT = "/data/sink-models"
# name -> (data root, run id, loader family)
RUNS = {"F": (SINK_ROOT, "p-c45e0001", "sink"),
        "G": (SINK_ROOT, "p-47de0001", "sink"),
        "I": (SINK_ROOT, "p-9d2b0001", "sink"),
        "H": ("/data/new-decomps/p-2e0f7537/param-decomp-run", "p-2e0f7537", "7b"),
        "J": (SINK_ROOT, "p-47de0002", "7b"),
        "Jcont": (SINK_ROOT, "p-47de0003", "7b")}
NEW = ["H", "I", "J", "Jcont"]
ORDER = ["F", "G"] + NEW            # canonical pair order (continues build.py DEC)
STEP = 100000
FIRE = 0.1
VOCAB = 50277
K = 20
B = 16
NB = 250
DUMP = "/data/cross_ci_new4"
MODS = [f"h.{l}.{m}" for l in range(4)
        for m in ("attn.q_proj", "attn.k_proj", "attn.v_proj",
                  "attn.o_proj", "mlp.c_fc", "mlp.down_proj")]
GPU = ["H100", "A100-80GB", "L40S"]


def _rope(name):
    """Raw per-plane inv_freq the decomposition was trained against (None =
    the loader's configured textbook spectrum)."""
    import numpy as np
    if name == "F":
        return np.exp(np.asarray(np.load("/data/fitted_freqs_avg.npz")["log_inv_freq"], np.float64))
    if name in ("G", "J", "Jcont"):  # freqtest47 learned spectrum, raw (6 planes < 0)
        d = np.load(f"{SINK_ROOT}/runs/t-freqtest47/inv_freq_trajectory.npz")
        return np.asarray(d["inv_freq"][int(np.argmax(d["steps"]))], np.float64)
    return None


def _nll(logits, rows):
    import numpy as np
    lg = np.asarray(logits, np.float32)[:, :-1]
    mx = lg.max(-1, keepdims=True)
    lse = np.log(np.exp(lg - mx).sum(-1)) + mx[..., 0]
    return float((lse - np.take_along_axis(lg, rows[:, 1:, None], -1)[..., 0]).mean())


def _open(name):
    """Returns (sites, mesh, fwd, uv) with fwd(tokens np int32 (B,T)) ->
    (logits, ci dict, acts dict), ci/acts (B,T,C) fp32 replicated, inside the
    run's mesh. Handles both loader families + the RoPE patches."""
    import glob
    import importlib.util
    import os
    import shutil

    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    jax.config.update("jax_default_matmul_precision", "highest")
    root, run_id, fam = RUNS[name]
    rep = lambda x: jax.sharding.reshard(x.astype(jnp.float32), P(None, None, None))

    if name in ("J", "Jcont"):  # sink/untied port over the 7b1197d target module
        dst = importlib.util.find_spec("param_decomp").submodule_search_locations[0] \
            + "/targets/llama_simple_mlp.py"
        shutil.copyfile("/root/port/llama_simple_mlp.py", dst)
        for pyc in glob.glob(os.path.dirname(dst) + "/__pycache__/llama_simple_mlp*.pyc"):
            os.remove(pyc)
    from param_decomp.targets import llama_simple_mlp as lsm
    if name in ("J", "Jcont"):
        assert hasattr(lsm, "AttentionSinkFrozenAttn"), "port not installed"
    spec = _rope(name)
    if spec is not None:  # built at call time (placement wants host arrays)
        lsm.plain_rope_inv_freq = lambda cfg: jnp.asarray(spec, jnp.float32)

    if fam == "sink":
        import equinox as eqx
        from param_decomp.core.ci_fn import ci_preactivations
        from param_decomp.core.model import select_captures
        from param_decomp.experiments.lm.load_run import open_jax_run

        L = open_jax_run(Path(root) / "runs" / run_id, step=STEP, data_root=Path(root))
        placed, ci_fn, pw = L.placed, L.ci_fn, L.prepared_weights
        keys = ci_fn.fn.capture_keys
        sites = list(ci_fn.fn.output_names)

        @eqx.filter_jit
        def _f(placed, pw, ci_fn, tokens):
            fwd, acts = placed.component_activation_forward(pw, tokens, capture_keys=keys)
            pre = ci_preactivations(ci_fn, select_captures(fwd.captures, keys), remat=False)
            return (fwd.output, {s: rep(jnp.clip(pre[s], 0.0, 1.0)) for s in sites},
                    {s: rep(acts[s]) for s in sites})

        fwd = lambda tok: _f(placed, pw, ci_fn, jnp.asarray(tok))
        uv = {}
        for s in sites:
            _, l, mod = s.split(".", 2)
            kind = mod.split(".")[-1]
            uv[f"{s}|V"] = np.asarray(pw[kind]["V"][int(l)], np.float32).T.astype(np.float16)
            uv[f"{s}|U"] = np.asarray(pw[kind]["U"][int(l)], np.float32).astype(np.float16)
        return sites, L.mesh, fwd, uv

    from param_decomp.core.ci_fn.runtime import evaluate_ci_from_captures
    from param_decomp.core.configs import HsdpMeshShape
    from param_decomp.core.sharding import batch_axes
    from param_decomp.experiments.lm.load_run import ConsumerLayout, open_run
    from param_decomp.lm.batch import LMBatchWithDocuments
    from param_decomp.targets.transformer import unreduce

    run = open_run(Path(root) / "runs" / run_id, STEP, data_root=Path(root),
                   layout=ConsumerLayout(mesh=HsdpMeshShape(replicate=1, fsdp=1, tp=1),
                                         sharding="owner"))
    sites = list(run.placed.model.site_names)

    @jax.jit
    def _f(tokens):
        batch = LMBatchWithDocuments.from_unsegmented_sequences(tokens)
        clean, raw = run.placed.component_activation_forward(
            run.prepared_weights, batch, sites=sites, capture_keys=run.prepared_ci_fn.capture_keys)
        ci = evaluate_ci_from_captures(run.prepared_ci_fn, clean.captures, clean.conditioning,
                                       run.prepared_weights, sequence=clean.sequence, remat=False)
        return (clean.output, {s: rep(ci.lower[s]) for s in sites},
                {s: rep(raw[s]) for s in sites})

    sh = NamedSharding(run.mesh, P(batch_axes(run.mesh), None))
    fwd = lambda tok: _f(jax.device_put(jnp.asarray(tok, jnp.int32), sh))
    uv = {}
    with jax.set_mesh(run.mesh):
        pw = run.prepared_weights
        for s in sites:
            layer, kind = pw.anatomy.family.parse(s)
            V = np.asarray(unreduce(pw.per_kind[kind]["V"])[layer], np.float32)  # (d_in, C)
            U = np.asarray(unreduce(pw.per_kind[kind]["U"])[layer], np.float32)  # (C, d_out)
            assert V.shape[1] == U.shape[0], (s, V.shape, U.shape)
            uv[f"{s}|V"], uv[f"{s}|U"] = V.T.astype(np.float16), U.astype(np.float16)
    return sites, run.mesh, fwd, uv


def _stats(name: str) -> str:
    import time

    import numpy as np
    import jax
    import jax.numpy as jnp

    sites, mesh, fwd, uv = _open(name)
    assert set(sites) == set(MODS), sites
    rows = np.load("/data/pile_rows.npy").astype(np.int32)

    @jax.jit
    def reduce(ci, acts):
        out = {}
        for s in sites:
            c, a = ci[s], acts[s]
            fire = c > FIRE
            c2 = c.reshape(-1, c.shape[-1])
            out[s] = (c2.sum(0), fire.sum((0, 1)), c2.T @ c2,
                      (a * fire).sum((0, 1)), (fire & (a > 0)).sum((0, 1)), a.sum((0, 1)),
                      fire.sum(0), c.sum(0))
        return out

    scatter = jax.jit(lambda acc, c, t: acc.at[t].add(c), donate_argnums=(0,))
    acc = None   # (VOCAB, C) fp32 per site, outside the mesh
    tot = None
    t0 = time.time()
    for i in range(NB):
        tok = rows[i * B:(i + 1) * B]
        with jax.set_mesh(mesh):
            logits, ci, acts = fwd(tok)
            if i == 0:
                nll = _nll(logits, tok)
                print(f"{name} target NLL {nll:.3f}", flush=True)
                assert nll < 3.5, f"{name}: bad target forward (NLL {nll:.2f})"
            red = reduce(ci, acts)
            ci16 = {s: np.asarray(ci[s].reshape(-1, ci[s].shape[-1]).astype(jnp.float16))
                    for s in sites}
        red = {s: [np.asarray(v, np.float64) for v in r] for s, r in red.items()}
        if tot is None:
            tot = red
            acc = {s: jnp.zeros((VOCAB, ci16[s].shape[1]), jnp.float32) for s in sites}
        else:
            for s in sites:
                for k in range(8):
                    tot[s][k] += red[s][k]
        t = jnp.asarray(tok.reshape(-1))
        for s in sites:
            acc[s] = scatter(acc[s], jnp.asarray(ci16[s], jnp.float32), t)
        if i % 25 == 0:
            print(f"{name} batch {i + 1}/{NB}, {time.time() - t0:.0f}s", flush=True)

    T = rows[:NB * B].size
    coci, toks, signs, posf = {"T": np.array(T)}, {}, {}, {}
    alive = 0
    for s in sites:
        S1, F, G, Ssum, Npos, Sall, Fp, Sp = tot[s]
        mean = S1 / T
        cov = G / T - np.outer(mean, mean)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = cov / np.outer(sd, sd)
        r[~np.isfinite(r)] = np.nan
        coci[f"{s}|mean"], coci[f"{s}|F"], coci[f"{s}|r"] = mean, F, r.astype(np.float16)
        alive += int((mean > 1e-6).sum())
        signs[f"{s}|Ssum"], signs[f"{s}|Npos"] = Ssum, Npos.astype(np.int64)
        signs[f"{s}|F"], signs[f"{s}|Sall"] = F.astype(np.int64), Sall
        posf[f"{s}|Fp"], posf[f"{s}|Sp"] = Fp.T.astype(np.int32), Sp.T.astype(np.float32)
        A = np.asarray(acc.pop(s))
        top = np.argpartition(-A, K, axis=0)[:K].T
        vals = np.take_along_axis(A.T, top, axis=1)
        o = np.argsort(-vals, axis=1)
        toks[f"{s}|top_ids"] = np.take_along_axis(top, o, axis=1).astype(np.int32)
        toks[f"{s}|top_ci"] = np.take_along_axis(vals, o, axis=1).astype(np.float32)
        toks[f"{s}|total"] = A.sum(0, dtype=np.float64)
    np.savez(f"/data/coci_{name}.npz", **coci)
    np.savez_compressed(f"/data/top_tokens_{name}.npz", **toks)
    np.savez_compressed(f"/data/act_signs_{name}.npz", **signs)
    np.savez_compressed(f"/data/pos_fires_sink_{name}.npz", **posf)
    np.savez(f"/data/uv_{name}.npz", **uv)
    vol.commit()
    return f"{name}: alive {alive}, T={T}, {time.time() - t0:.0f}s"


def _dump(name: str, alive: dict) -> str:
    import time

    import numpy as np
    import jax
    import jax.numpy as jnp

    sites, mesh, fwd, _ = _open(name)
    Path(DUMP).mkdir(exist_ok=True)
    idx = {m: jnp.asarray(np.asarray(alive[m], np.int32)) for m in MODS}
    rows = np.load("/data/pile_rows.npy").astype(np.int32)
    t0 = time.time()
    for i in range(NB):
        tok = rows[i * B:(i + 1) * B]
        with jax.set_mesh(mesh):
            logits, ci, _ = fwd(tok)
            if i == 0:
                nll = _nll(logits, tok)
                print(f"{name} target NLL {nll:.3f}", flush=True)
                assert nll < 3.5, nll
            parts = [np.asarray(ci[m].reshape(-1, ci[m].shape[-1])[:, idx[m]].astype(jnp.float16))
                     for m in MODS]
        np.save(f"{DUMP}/{name}_b{i:03d}.npy", np.concatenate(parts, axis=1))
        if i % 25 == 0:
            print(f"{name} dump {i + 1}/{NB}, {time.time() - t0:.0f}s", flush=True)
            vol.commit()
    vol.commit()
    return f"{name}: dumped {sum(len(alive[m]) for m in MODS)} alive comps"


@app.function(image=image_sink, gpu=GPU, volumes={"/data": vol}, timeout=7200)
def stats_sink(name: str) -> str:
    return _stats(name)


@app.function(image=image_7b, gpu=GPU, volumes={"/data": vol}, timeout=7200)
def stats_7b(name: str) -> str:
    return _stats(name)


@app.function(image=image_sink, gpu=GPU, volumes={"/data": vol}, timeout=7200)
def dump_sink(name: str, alive: dict) -> str:
    return _dump(name, alive)


@app.function(image=image_7b, gpu=GPU, volumes={"/data": vol}, timeout=7200)
def dump_7b(name: str, alive: dict) -> str:
    return _dump(name, alive)


@app.function(image=gram_image, gpu=GPU, volumes={"/data": vol}, timeout=7200, memory=65536)
def grams(n_of: dict) -> str:
    """Stream the six dumps batch-aligned once; float64 S1/S2 + pair Grams on
    GPU; write finished Pearson r (f16) for every pair involving a NEW dec."""
    import time

    import numpy as np
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    pairs = [(a, b) for i, a in enumerate(ORDER) for b in ORDER[i + 1:]
             if a in NEW or b in NEW]
    off = {n: np.concatenate([[0], np.cumsum([n_of[n][m] for m in MODS])]) for n in ORDER}
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device="cuda")
    S1 = {n: {m: z(n_of[n][m]) for m in MODS} for n in ORDER}
    S2 = {n: {m: z(n_of[n][m]) for m in MODS} for n in ORDER}
    G = {p: {m: z(n_of[p[0]][m], n_of[p[1]][m]) for m in MODS} for p in pairs}
    T = 0
    t0 = time.time()
    for b in range(NB):
        ser = {}
        for n in ORDER:
            x = torch.from_numpy(np.load(f"{DUMP}/{n}_b{b:03d}.npy")).cuda().float()
            assert x.shape[1] == off[n][-1], (n, x.shape)
            ser[n] = {m: x[:, off[n][i]:off[n][i + 1]] for i, m in enumerate(MODS)}
        T += x.shape[0]
        for n in ORDER:
            for m in MODS:
                c = ser[n][m]
                S1[n][m] += c.sum(0).double()
                S2[n][m] += (c * c).sum(0).double()
        for a, bb in pairs:
            for m in MODS:
                G[(a, bb)][m] += (ser[a][m].T @ ser[bb][m]).double()
        if b % 25 == 0:
            print(f"batch {b + 1}/{NB}, {time.time() - t0:.0f}s", flush=True)
    data = {"T": np.array(T)}
    for a, bb in pairs:
        for m in MODS:
            mu_a, mu_b = S1[a][m] / T, S1[bb][m] / T
            sd_a = torch.sqrt(torch.clamp(S2[a][m] / T - mu_a**2, min=0))
            sd_b = torch.sqrt(torch.clamp(S2[bb][m] / T - mu_b**2, min=0))
            r = (G[(a, bb)][m] / T - torch.outer(mu_a, mu_b)) / torch.outer(sd_a, sd_b)
            r[~torch.isfinite(r)] = torch.nan
            data[f"{a}|{bb}|{m}|r"] = r.cpu().numpy().astype(np.float16)
    np.savez("/data/cross_r_new4.npz", **data)
    vol.commit()
    return f"saved /data/cross_r_new4.npz ({len(pairs)} pairs, {time.time() - t0:.0f}s)"


@app.function(image=gram_image, volumes={"/data": vol}, timeout=3600)
def cleanup() -> None:
    import shutil
    shutil.rmtree(DUMP, ignore_errors=True)
    vol.commit()
    print("removed", DUMP)


def _local_alive(names=ORDER):
    import numpy as np
    cache = HERE / "cache"
    out = {}
    for n in names:
        z = np.load(cache / f"coci_{n}.npz")
        out[n] = {m: np.flatnonzero(z[f"{m}|mean"] > 1e-6).tolist() for m in MODS}
    return out


@app.local_entrypoint()
def main(stage: str, names: str = "H,I,J,Jcont") -> None:
    todo = names.split(",")
    fam = lambda n: RUNS[n][2]
    if stage == "stats":
        calls = [(stats_sink if fam(n) == "sink" else stats_7b).spawn(n) for n in todo]
    elif stage == "dumps":
        todo = ORDER if names == "H,I,J,Jcont" else todo
        al = _local_alive(todo)
        calls = [(dump_sink if fam(n) == "sink" else dump_7b).spawn(n, al[n]) for n in todo]
    elif stage == "grams":
        al = _local_alive()
        calls = [grams.spawn({n: {m: len(al[n][m]) for m in MODS} for n in ORDER})]
    elif stage == "cleanup":
        calls = [cleanup.spawn()]
    else:
        raise SystemExit(f"unknown stage {stage}")
    for c in calls:
        print(c.get())
