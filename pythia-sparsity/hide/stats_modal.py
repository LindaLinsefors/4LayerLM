"""Per-neuron MLP pre-activation statistics for the Pythia suite (Modal, one H100 per model).

For every MLP neuron n of every layer: pre-activation x = (dense_h_to_4h(h))_n, the
quantity that goes into GELU. Over the token sample (hide/cache/tokens.npy, Pythia's own
training sequences, first 2048 tokens of each) we store
  - counts[l, n, b]  histogram of x, 256 bins, asinh-spaced edges (fine near 0, log tails;
                     outermost bins also catch everything beyond +-X_MAX)
  - npos             exact #(x > 0)
  - sum, sumsq       of x;  gsum, gsumsq of GELU(x);  min, max of x
so any activation cutoff can be chosen afterwards.

Run:  modal run stats_modal.py                       # all 10 models in parallel
      modal run stats_modal.py --models pythia-70m   # subset (comma separated)
Output: hide/cache/stats_<model>.npz  (also on volume pythia-sparsity as /results/)
"""
from pathlib import Path

import modal

MODELS = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m",
          "pythia-1b", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b", "pythia-12b"]
N_BINS, X_MAX, X_SCALE = 256, 64.0, 0.02
BATCH = 4  # sequences per forward

app = modal.App("pythia-sparsity")
vol = modal.Volume.from_name("pythia-sparsity", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.46.3", "safetensors", "accelerate",
                      "numpy", "huggingface_hub[hf_transfer]")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf"}))


def bin_edges():
    import numpy as np
    u = np.linspace(-np.arcsinh(X_MAX / X_SCALE), np.arcsinh(X_MAX / X_SCALE), N_BINS + 1)
    return X_SCALE * np.sinh(u)  # symmetric, N_BINS even => 0 is an edge


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=3 * 3600)
def run(model_name: str, tokens_bytes: bytes, revision: str = "main") -> bytes:
    import io
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import GPTNeoXForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False  # full fp32 so near-zero signs are exact
    t0 = time.time()
    tokens = np.load(io.BytesIO(tokens_bytes))[:, :2048].astype(np.int64)
    model = GPTNeoXForCausalLM.from_pretrained(f"EleutherAI/{model_name}", revision=revision,
                                               torch_dtype=torch.float32).cuda().eval()
    vol.commit()  # keep the HF download cache
    cfg = model.config
    assert cfg.hidden_act == "gelu", cfg.hidden_act  # exact-erf GELU
    L, n = cfg.num_hidden_layers, cfg.intermediate_size
    print(f"{model_name}: {L} layers x {n} neurons, loaded in {time.time() - t0:.0f}s")

    edges = torch.tensor(bin_edges(), dtype=torch.float32, device="cuda")
    inner = edges[1:-1].contiguous()
    offs = torch.arange(n, device="cuda") * N_BINS
    counts = torch.zeros(L, n * N_BINS, dtype=torch.int64, device="cuda")
    z = lambda: torch.zeros(L, n, dtype=torch.float64, device="cuda")
    npos = torch.zeros(L, n, dtype=torch.int64, device="cuda")
    s1, s2, g1, g2 = z(), z(), z(), z()
    xmin = torch.full((L, n), torch.inf, device="cuda")
    xmax = torch.full((L, n), -torch.inf, device="cuda")

    def hook(l):
        def f(_mod, _inp, out):
            for x in out.reshape(-1, 2048, n):  # one sequence at a time (memory)
                b = torch.bucketize(x, inner) + offs  # bin index 0..N_BINS-1, per neuron
                counts[l] += torch.bincount(b.view(-1), minlength=n * N_BINS)
                g = F.gelu(x)
                npos[l] += (x > 0).sum(0)
                s1[l] += x.sum(0, dtype=torch.float64); s2[l] += (x * x).sum(0, dtype=torch.float64)
                g1[l] += g.sum(0, dtype=torch.float64); g2[l] += (g * g).sum(0, dtype=torch.float64)
                torch.minimum(xmin[l], x.min(0).values, out=xmin[l])
                torch.maximum(xmax[l], x.max(0).values, out=xmax[l])
        return f

    for l, layer in enumerate(model.gpt_neox.layers):
        layer.mlp.dense_h_to_4h.register_forward_hook(hook(l))

    nll, ntok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(tokens), BATCH):
            ids = torch.from_numpy(tokens[i:i + BATCH]).cuda()
            logits = model(ids).logits
            nll += F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten(), reduction="sum").item()
            ntok += ids[:, 1:].numel()
    T = tokens.size
    assert int(counts[0].sum()) == T * n
    print(f"{model_name}: NLL {nll / ntok:.3f} on {T} tokens, total {time.time() - t0:.0f}s")

    buf = io.BytesIO()
    np.savez_compressed(
        buf, edges=bin_edges(), counts=counts.view(L, n, N_BINS).cpu().numpy().astype(np.int32),
        npos=npos.cpu().numpy(), sum=s1.cpu().numpy(), sumsq=s2.cpu().numpy(),
        gsum=g1.cpu().numpy(), gsumsq=g2.cpu().numpy(), min=xmin.cpu().numpy(),
        max=xmax.cpu().numpy(), n_tokens=T, nll=nll / ntok, revision=revision)
    out = Path(f"/vol/results/stats_{model_name}_{revision}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf.getvalue())
    vol.commit()
    return buf.getvalue()


@app.local_entrypoint()
def main(models: str = ",".join(MODELS), revision: str = "main"):
    here = Path(__file__).parent
    tokens_bytes = (here / "cache" / "tokens.npy").read_bytes()
    names = models.split(",")
    results = list(run.starmap([(m, tokens_bytes, revision) for m in names]))
    for name, data in zip(names, results):
        tag = "" if revision == "main" else f"_{revision}"
        (here / "cache" / f"stats_{name}{tag}.npz").write_bytes(data)
        print("saved", name, len(data) / 1e6, "MB")
