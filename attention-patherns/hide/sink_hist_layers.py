"""Per-query sink-mass histograms for ALL layers of a sink model.

`python sink_hist_layers.py <seed>` with seed 45 (t-87f91319), 46 (t-75f6c439),
47 (t-freqtest47) or 48 (t-simplesink48, the 2-layer SimpleStories sink model);
loaded via load.load_sink(seed) = corrected/learned RoPE.

Unlike compute.py (layer 0 only, no forward needed), this runs the full forward
and captures each block's attention input rms_1(x) with pre-hooks, then
recomputes the per-head attention incl. the GPT-OSS sink slot per layer
(GQA-aware: keys/values repeated to the query-head count, as in the model).
Data: the first 1,000 cached Pile rows for the Pile models; for seed 48 the
cached SimpleStories (context-loss/hide/cache/simple_stories.pt) are packed
training-style — story + [EOS] concatenated, chunked to 512 — into 1,000 rows.
Accumulates, per layer l and head h = 0..5, over queries at positions >= 64:
  sink_hist[l, h, b]   histogram (100 bins on [0,1]) of per-query sink mass
  sink_sum[l, h]       summed sink mass (-> mean)
Writes hide/cache/sink_hist_layers_<name>.npz (+ per-layer sink logits).
~2 min on local GPU.
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import load  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 45
NAME = {45: "sink45", 46: "sink46", 47: "freqtest47", 48: "simplesink48"}[SEED]
N_ROWS = 1000
BATCH = 8
T = 512
QPOS_MIN = 64
N_BINS = 100
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    model, _ = load.load_sink(SEED)
    model.to(DEV).eval()
    nl = model.config.n_layer
    nh = model.config.n_head

    if SEED == 48:  # pack cached stories training-style: story + [EOS], chunk to T
        stories = torch.load(ROOT / "context-loss" / "hide" / "cache" / "simple_stories.pt")
        eos = torch.tensor([1])
        flat = torch.cat([t for s in stories for t in (s, eos)])
        rows = flat[: (len(flat) // T) * T].view(-1, T)[:N_ROWS]
        assert len(rows) == N_ROWS, len(rows)
    else:
        rows = torch.load(ROOT / "context-loss" / "hide" / "cache" / "pile_rows.pt")
        rows = torch.stack([r[:T] for r in rows[:N_ROWS]])

    # forward pre-hooks: each block's attn receives rms_1(x)
    captured = {}
    hooks = [model.h[l].attn.register_forward_pre_hook(
        lambda mod, args, l=l: captured.__setitem__(l, args[0]))
        for l in range(nl)]

    sink_hist = torch.zeros(nl, nh, N_BINS, dtype=torch.float64, device=DEV)
    sink_sum = torch.zeros(nl, nh, dtype=torch.float64, device=DEV)
    n_q = 0

    causal = torch.tril(torch.ones(T, T, device=DEV, dtype=torch.bool))

    for start in range(0, N_ROWS, BATCH):
        toks = rows[start : start + BATCH].to(DEV)
        B = toks.shape[0]
        with torch.no_grad():
            model(toks)  # fills `captured` via the hooks
            for l in range(nl):
                attn = model.h[l].attn
                x = captured[l]
                cos = attn.rotary_cos[:T]
                sin = attn.rotary_sin[:T]
                nkv = attn.n_key_value_heads
                q = attn.q_proj(x).view(B, T, nh, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(x).view(B, T, nkv, attn.head_dim).transpose(1, 2)
                q = q * cos + attn._rotate_every_two(q) * sin
                k = k * cos + attn._rotate_every_two(k) * sin
                if nkv != nh:  # GQA: repeat keys to the query-head count
                    k = k.repeat_interleave(nh // nkv, dim=1)
                logits = (q @ k.transpose(-2, -1)) / attn.head_dim**0.5
                logits = logits.masked_fill(~causal, float("-inf"))
                snk = attn.sinks.view(1, nh, 1, 1).expand(B, nh, T, 1)
                att = torch.softmax(torch.cat([logits, snk], dim=-1), dim=-1)
                s = att[:, :, QPOS_MIN:, -1]          # (B, nh, T-64) sink mass
                for h in range(nh):
                    sink_hist[l, h] += torch.histc(s[:, h], bins=N_BINS, min=0.0, max=1.0)
                sink_sum[l] += s.sum((0, 2)).double()
        n_q += B * (T - QPOS_MIN)
        print(f"{start + B}/{N_ROWS}", end="\r")

    for hk in hooks:
        hk.remove()

    out = HERE / "cache"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"sink_hist_layers_{NAME}.npz",
        sink_hist=sink_hist.cpu().numpy(),
        sink_mean=(sink_sum / n_q).cpu().numpy(),
        sink_logits=np.stack([model.h[l].attn.sinks.detach().cpu().numpy()
                              for l in range(nl)]),
        n_rows=N_ROWS, qpos_min=QPOS_MIN,
    )
    print(f"\nsaved {out / f'sink_hist_layers_{NAME}.npz'}")
    print("mean sink mass per layer x head:")
    print((sink_sum / n_q).cpu().numpy().round(3))


if __name__ == "__main__":
    main()
