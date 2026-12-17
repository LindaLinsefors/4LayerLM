"""Is the unit basis (neurons / head channels) privileged in the TARGET models?

Per site, unit-side activations (q/k/v/c_fc: module output; o_proj/down_proj: module input)
on 8 cached Pile rows (positions 0-1 dropped), median over coordinates of the kurtosis
over tokens — along unit coordinates vs along a random orthogonal rotation (block-diagonal
per head for attention, so head structure is kept). Also weight scale (RMS entry) per matrix.
Sink models loaded with their corrected/learned RoPE (load.load_sink).

Local CPU, ~2 min. -> hide/cache/privileged.json + printed table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import load  # noqa: E402

MATS = ["q_proj", "k_proj", "v_proj", "o_proj", "c_fc", "down_proj"]
rows = torch.load(ROOT / "context-loss/hide/cache/pile_rows.pt")[:8]
toks = torch.stack([r[:512] for r in rows]).long()


def rotation(n, block, seed=1):
    g = np.random.default_rng(seed)
    Q = np.zeros((n, n))
    for s in range(0, n, block):
        Q[s:s + block, s:s + block] = np.linalg.qr(g.standard_normal((block, block)))[0]
    return torch.tensor(Q, dtype=torch.float32)


def kurt(x):
    x = x - x.mean(0)
    return float(((x**4).mean(0) / (x**2).mean(0) ** 2).median())


def run(model):
    acts, hooks = {}, []
    for l, blk in enumerate(model.h):
        for m in MATS:
            mod = getattr(blk.mlp if m in ("c_fc", "down_proj") else blk.attn, m)

            def hook(mod, inp, out, key=f"h.{l}.{m}", unit_in=m in ("o_proj", "down_proj")):
                a = inp[0] if unit_in else out
                acts[key] = a[:, 2:].reshape(-1, a.shape[-1]).float()
            hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        model(toks)
    for h in hooks:
        h.remove()
    out = {}
    for key, a in acts.items():
        l, m = int(key[2]), key.split(".")[-1]
        W = getattr(getattr(model.h[l], "mlp" if m in ("c_fc", "down_proj") else "attn"), m).weight
        Q = rotation(a.shape[1], 128 if a.shape[1] == 768 else a.shape[1])
        out[key] = dict(kurt_unit=kurt(a), kurt_rot=kurt(a @ Q), w_rms=float(W.float().pow(2).mean().sqrt()))
    return out


if __name__ == "__main__":
    models = {"pile_4l": load._load_target_model(load.PILE_4L / "target_model_t-9d2b8f02",
                                                 "model_step_99999.safetensors")}
    for s in (45, 46, 47):
        models[f"sink{s}"] = load.load_sink(s)[0]
    res = {n: run(m) for n, m in models.items()}
    (HERE / "cache").mkdir(exist_ok=True)
    json.dump(res, open(HERE / "cache" / "privileged.json", "w"), indent=1)
    for m in MATS:
        print(f"\n### {m}: activation kurtosis unit/rotated, L0..L3 | weight RMS x100")
        for n, r in res.items():
            k = [r[f"h.{l}.{m}"] for l in range(4)]
            print(f"{n:8s} " + "  ".join(f"{x['kurt_unit']:5.1f}/{x['kurt_rot']:4.1f}" for x in k)
                  + " | " + " ".join(f"{100 * x['w_rms']:.2f}" for x in k))
