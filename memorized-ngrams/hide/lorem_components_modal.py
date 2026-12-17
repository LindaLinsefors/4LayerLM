"""Which decomposition-J components does freqtest47 use to predict the Lorem ipsum sentence?

J = p-47de0002 (H's recipe on freqtest47; commit 7b1197d + our sink/untied port, freqtest47's
raw learned RoPE installed exactly as in train_J_modal.py / ij_stats_modal.py).

Input: [<|endoftext|>] + tokens("Lorem ipsum dolor sit amet, ... aliqua."); position j predicts
token j+1. One A10G container:
  1. clean forward + CI (lower) + component activations x@V at every site/position
  2. masked forwards: all comps on (mask 1), CI mask, binarized CI > {0.01, 0.1, 0.5}
  3. attribution: for every predicted position j, g = d log p(token_{j+1}) / d mask at the
     CI mask; attr = CI * g (first-order effect of switching a component off)
  4. ablations: top-K components by summed attribution over the continuation, each zeroed
     at all positions (starting from the CI mask) -> exact change of every log p
  5. Pile scan of those K comps over the 4,000 cached rows: fire counts (CI > 0.1) + top
     CI positions, to tell Lorem-specific from general components

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run memorized-ngrams/hide/lorem_components_modal.py
-> memorized-ngrams/hide/cache/lorem_J.npz (also /lorem_J.npz on volume vpd-4layer)
"""
from pathlib import Path

import modal

app = modal.App("lorem-components-J")
vol = modal.Volume.from_name("vpd-4layer")

J_COMMIT = "7b1197d091c381f06861e09404da7b91d9b78246"
PORT = (Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")) / "sink-models/redo-decomps/hide/port_7b1197d/llama_simple_mlp.py"
image_J = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
           .pip_install(f"param-decomp[cuda] @ git+https://github.com/goodfire-ai/param-decomp.git@{J_COMMIT}")
           .add_local_file(PORT, "/root/port/llama_simple_mlp.py"))

ROOT = "/data/sink-models"
STEP = 100000
B = 16           # Pile-scan batch rows
N_TOP_PILE = 12  # top-CI Pile positions kept per scanned component


def _setup():
    """Install the port + freqtest47 RoPE, open J, and build the jitted forwards."""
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
    from param_decomp.core.model import MaterializedMasking
    from param_decomp.core.sharding import batch_axes
    from param_decomp.experiments.lm.load_run import ConsumerLayout, open_run
    from param_decomp.lm.batch import LMBatchWithDocuments

    run = open_run(Path(ROOT) / "runs/p-47de0002", STEP, data_root=Path(ROOT),
                   layout=ConsumerLayout(mesh=HsdpMeshShape(replicate=1, fsdp=1, tp=1), sharding="owner"))
    sites = tuple(run.placed.model.site_names)
    pw = run.prepared_weights
    sh = NamedSharding(run.mesh, P(batch_axes(run.mesh), None))

    @jax.jit
    def clean_ci(tokens):
        batch = LMBatchWithDocuments.from_unsegmented_sequences(tokens)
        clean, acts = run.placed.component_activation_forward(
            pw, batch, sites=sites, capture_keys=run.prepared_ci_fn.capture_keys)
        ci = evaluate_ci_from_captures(run.prepared_ci_fn, clean.captures, clean.conditioning,
                                       pw, sequence=clean.sequence, remat=False)
        return clean.output, {s: ci.lower[s] for s in sites}, {s: acts[s] for s in sites}

    def masked_logits(tokens, masks):
        batch = LMBatchWithDocuments.from_unsegmented_sequences(tokens)
        out = run.placed.masked_forward(
            pw, batch, masking=run.placed.model.prepare_masking(MaterializedMasking(component_masks=masks)),
            routes=None, remat=False)
        return jax.sharding.reshard(out.output, P(None, None, None))  # unshard batch before row indexing

    def logp_targets(tokens, masks):  # (L,) log p(token_{j+1}) for row 0
        lp = jax.nn.log_softmax(masked_logits(tokens, masks)[0].astype(jnp.float32), -1)
        return jnp.take_along_axis(lp[:-1], tokens[0, 1:, None], -1)[:, 0]

    masked_lp = jax.jit(logp_targets)
    grad_lp = jax.jit(jax.grad(lambda m, tok, j: logp_targets(tok, m)[j]))
    return run, sites, sh, clean_ci, masked_lp, grad_lp



@app.function(image=image_J, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def analyze(ids: list[int], n_cue: int, k_top: int = 60) -> dict:
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    run, sites, sh, clean_ci, masked_lp, grad_lp = _setup()
    seq = np.array([[0] + list(ids)] * 2, np.int32)  # batch of 2: layout loses batch sharding at B=1
    L = seq.shape[1] - 1
    with jax.set_mesh(run.mesh):
        tok = jax.device_put(jnp.asarray(seq), sh)
        logits, ci, acts = clean_ci(tok)
        lp_clean = jax.nn.log_softmax(np.asarray(logits, np.float32)[0], -1)
        lp_clean = np.asarray(lp_clean)[np.arange(L), seq[0, 1:]]
        print("clean p(target):", np.round(np.exp(lp_clean), 3).tolist(), flush=True)

        def like(a, s):  # host array -> device array matching the CI's dtype + sharding
            return jax.device_put(jnp.asarray(a, ci[s].dtype), ci[s].sharding)

        ci_np = {s: np.asarray(ci[s], np.float32) for s in sites}
        variants = {"ones": {s: np.ones_like(ci_np[s]) for s in sites}, "ci": ci_np}
        for thr in (0.01, 0.1, 0.5):
            variants[f"bin{thr}"] = {s: (ci_np[s] > thr).astype(np.float32) for s in sites}
        lp_var = {}
        for name, m in variants.items():
            lp_var[name] = np.asarray(masked_lp(tok, {s: like(m[s], s) for s in sites}))
            print(f"mask {name}: sum log p over continuation {lp_var[name][n_cue:].sum():.3f} "
                  f"(clean {lp_clean[n_cue:].sum():.3f})", flush=True)

        # attribution per predicted position j: attr[j, t, c] = CI * dlogp_j/dmask
        mci = {s: like(ci_np[s], s) for s in sites}
        attr = {s: np.zeros((L, L + 1, ci_np[s].shape[-1]), np.float32) for s in sites}
        for j in range(L):
            g = grad_lp(mci, tok, j)
            for s in sites:
                attr[s][j] = np.asarray(g[s], np.float32)[0] * ci_np[s][0]

        # top-K components by summed attribution over continuation targets, all positions
        tot = np.concatenate([attr[s][n_cue:].sum((0, 1)) for s in sites])
        offs = np.cumsum([0] + [ci_np[s].shape[-1] for s in sites])
        top = np.argsort(-np.abs(tot))[:k_top]
        top_site = np.searchsorted(offs, top, side="right") - 1
        top_idx = top - offs[top_site]
        abl = np.zeros((k_top, L), np.float32)
        for r, (si, c) in enumerate(zip(top_site, top_idx)):
            m = dict(ci_np)
            m[sites[si]] = ci_np[sites[si]].copy()
            m[sites[si]][..., c] = 0.0
            abl[r] = np.asarray(masked_lp(tok, {s: like(m[s], s) for s in sites})) - lp_var["ci"]
        print("ablations done", flush=True)

        # Pile scan of the top-K comps
        rows = np.load("/data/pile_rows.npy").astype(np.int32)
        sel = {s: np.array([c for si, c in zip(top_site, top_idx) if sites[si] == s]) for s in sites}
        sel = {s: v for s, v in sel.items() if len(v)}
        order = [(s, c) for s in sel for c in sel[s]]

        @jax.jit
        def scan(tokens):
            _, ci_b, _ = clean_ci(tokens)
            return jnp.concatenate([jax.sharding.reshard(ci_b[s], P(None, None, None))[..., sel[s]].astype(jnp.float32)
                                    for s in sel], -1)

        K = len(order)
        fires = np.zeros(K, np.int64)
        ci_sum = np.zeros(K)
        best_v = np.full((K, N_TOP_PILE), -1.0)
        best_rp = np.zeros((K, N_TOP_PILE, 2), np.int32)
        for i in range(0, len(rows), B):
            x = np.asarray(scan(jax.device_put(jnp.asarray(rows[i:i + B]), sh)), np.float32)  # (B,512,K)
            fires += (x > 0.1).sum((0, 1))
            ci_sum += x.sum((0, 1))
            flat = x.reshape(-1, K)
            cand = np.argpartition(-flat, N_TOP_PILE, axis=0)[:N_TOP_PILE]  # (N,K)
            for k in range(K):
                v = np.concatenate([best_v[k], flat[cand[:, k], k]])
                rp = np.concatenate([best_rp[k], np.stack([i + cand[:, k] // 512, cand[:, k] % 512], 1)])
                o = np.argsort(-v)[:N_TOP_PILE]
                best_v[k], best_rp[k] = v[o], rp[o]
            if i % 800 == 0:
                print(f"pile batch {i // B}", flush=True)
        # map scan order back to top order
        pos = {sc: n for n, sc in enumerate(order)}
        perm = np.array([pos[(sites[si], c)] for si, c in zip(top_site, top_idx)])

    out = dict(sites=np.array(sites), seq=seq[0], n_cue=np.array(n_cue), lp_clean=lp_clean,
               top_site=top_site, top_idx=top_idx, top_attr=tot[top], abl=abl,
               pile_fires=fires[perm], pile_ci_sum=ci_sum[perm], pile_T=np.array(rows.size),
               pile_best_v=best_v[perm], pile_best_rp=best_rp[perm])
    out.update({f"lp|{k}": v for k, v in lp_var.items()})
    for s in sites:
        out[f"ci|{s}"] = ci_np[s][0]
        out[f"act|{s}"] = np.asarray(acts[s], np.float32)[0]
        out[f"attr_tgt|{s}"] = attr[s].sum(1)  # (L, C): per predicted position, summed over source positions
        out[f"attr_src|{s}"] = attr[s][n_cue:].sum(0)  # (L+1, C): per source position, summed over continuation
        # sparse full tensor: keep entries with |attr| > 1e-3
        j, t, c = np.nonzero(np.abs(attr[s]) > 1e-3)
        out[f"attr_sp|{s}"] = np.stack([j, t, c], 1).astype(np.int32)
        out[f"attr_spv|{s}"] = attr[s][j, t, c]
    np.savez_compressed("/data/lorem_J.npz", **out)
    vol.commit()
    return out


@app.function(image=image_J, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def ablate_groups(seqs: list[list[int]], groups: dict) -> dict:
    """For each equal-length token sequence (seqs[0] = the Lorem passage, the rest = Pile
    controls): start from that sequence's own CI mask; per group {site: [comp ids]} zero
    those comps at every position -> log p(token_{j+1}) and top-1 token at every position."""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from param_decomp.core.model import MaterializedMasking
    from param_decomp.lm.batch import LMBatchWithDocuments

    run, sites, sh, clean_ci, masked_lp, _ = _setup()

    @jax.jit
    def top1(tok, masks):  # argmax token per position, row 0
        batch = LMBatchWithDocuments.from_unsegmented_sequences(tok)
        o = run.placed.masked_forward(run.prepared_weights, batch, routes=None, remat=False,
            masking=run.placed.model.prepare_masking(MaterializedMasking(component_masks=masks)))
        return jax.sharding.reshard(o.output, P(None, None, None))[0].argmax(-1)

    out = {}
    with jax.set_mesh(run.mesh):
        for k, ids in enumerate(seqs):
            tok = jax.device_put(jnp.asarray(np.array([ids] * 2, np.int32)), sh)
            _, ci, _ = clean_ci(tok)
            ci_np = {s: np.asarray(ci[s], np.float32) for s in sites}
            for name, g in {"none": {}, **groups}.items():
                m = {s: ci_np[s].copy() for s in sites}
                for s, idx in g.items():
                    m[s][..., np.asarray(idx, int)] = 0.0
                dm = {s: jax.device_put(jnp.asarray(m[s], ci[s].dtype), ci[s].sharding) for s in sites}
                out[f"lp|{name}|{k}"] = np.asarray(masked_lp(tok, dm))
                out[f"top1|{name}|{k}"] = np.asarray(top1(tok, dm))
            print(f"seq {k} done", flush=True)
    return out


@app.function(image=image_J, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def scan_comps(comps: list) -> dict:
    """Pile scan (4,000 cached rows) of the given [(site, comp)]: CI > 0.1 fire counts +
    the top CI positions (distinct rows preferred: one best position per row)."""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    run, sites, sh, clean_ci, _, _ = _setup()
    rows = np.load("/data/pile_rows.npy").astype(np.int32)
    K = len(comps)

    @jax.jit
    def scan(tokens):
        _, ci_b, _ = clean_ci(tokens)
        return jnp.stack([jax.sharding.reshard(ci_b[s], P(None, None, None))[..., c].astype(jnp.float32)
                          for s, c in comps], -1)

    fires = np.zeros(K, np.int64)
    best = np.zeros((len(rows), K), np.float32)  # per row max CI
    arg = np.zeros((len(rows), K), np.int32)
    with jax.set_mesh(run.mesh):
        for i in range(0, len(rows), B):
            x = np.asarray(scan(jax.device_put(jnp.asarray(rows[i:i + B]), sh)), np.float32)
            fires += (x > 0.1).sum((0, 1))
            best[i:i + B], arg[i:i + B] = x.max(1), x.argmax(1)
    top_rows = np.argsort(-best, 0)[:N_TOP_PILE].T  # (K, N)
    return dict(fires=fires, rows=top_rows, pos=np.take_along_axis(arg.T, top_rows, 1),
                v=np.take_along_axis(best.T, top_rows, 1))


@app.local_entrypoint()
def main(groups: str = "", scan: str = ""):
    import sys

    import numpy as np

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1]))
    sys.path.insert(0, str(here))
    from compute import split_tokens
    from load import load_tokenizer
    from snippets import SNIPPETS

    text = next(t for _c, t in SNIPPETS if t.startswith("Lorem"))
    ids, n_cue = split_tokens(load_tokenizer("pile_4l"), text)
    # n_cue tokens of cue -> first continuation token is predicted at position n_cue
    if scan:  # "site:c,site:c,..." -> hide/cache/lorem_J_scan.npz
        comps = [(x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in scan.split(",")]
        out = scan_comps.remote(comps)
        np.savez_compressed(here / "cache/lorem_J_scan.npz", comps=np.array([f"{a}:{b}" for a, b in comps]), **out)
        print("saved", here / "cache/lorem_J_scan.npz")
        return
    if groups:  # json {name: {site: [ids]}} written by lorem_groups.py
        import json
        import torch
        rows = torch.load(here.parents[1] / "context-loss/hide/cache/pile_rows.pt")
        L = len(ids) + 1  # controls: the first L tokens of 8 cached Pile rows (seq 0 = Lorem)
        seqs = [[0] + list(ids)] + [[int(t) for t in rows[i][:L]] for i in range(0, 800, 100)]
        out = ablate_groups.remote(seqs, json.loads(Path(groups).read_text()))
        np.savez_compressed(here / "cache/lorem_J_groups.npz", **out)
        print("saved", here / "cache/lorem_J_groups.npz")
        return
    out = analyze.remote(ids, n_cue)
    (here / "cache").mkdir(exist_ok=True)
    np.savez_compressed(here / "cache/lorem_J.npz", **out)
    print("saved", here / "cache/lorem_J.npz")
