"""Pre- vs post-training factors of one q/k component pair (same index c).

Neuron-aligned init: U_c = e_c (one-hot on output channel c), V_c = W[c, :] (row c of
the target weight, nn.Linear orientation (d_out, d_in)).  Trained factors from the
compare-decomps uv dumps (V rows = read-in, U rows = write).

usage: python init_vs_trained_qk.py <dec> <layer> <c>      e.g.  F 0 161
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGET = {"C": "spd-t-87f91319", "D": "spd-t-87f91319", "E": "spd-t-75f6c439",
          "F": "spd-t-87f91319", "G": "spd-t-freqtest47"}
dec, layer, c = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
W = load_file(ROOT / "sink-models/pretrain_cache" / TARGET[dec] / "model_step_100000.safetensors")
uv = np.load(ROOT / "compare-decomps/hide/cache" / f"uv_{dec}.npz")
coci = np.load(ROOT / "coci-heatmaps/hide/cache" / f"coci_{dec}.npz")

def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

vecs = {}
for mat in ("q_proj", "k_proj"):
    key = f"h.{layer}.attn.{mat}"
    w = W[f"{key}.weight"].astype(np.float64)          # (d_out, d_in)
    V0 = w[c]; U0 = np.zeros(w.shape[0]); U0[c] = 1.0
    V1 = uv[f"{key}|V"][c].astype(np.float64); U1 = uv[f"{key}|U"][c].astype(np.float64)
    vecs[mat] = dict(V0=V0, U0=U0, V1=V1, U1=U1)
    print(f"{key}:{c}  mean CI {coci[f'{key}|mean'][c]:.3g}")
    print(f"  |V| init {np.linalg.norm(V0):.3f} -> trained {np.linalg.norm(V1):.3f};  "
          f"|U| init 1 -> {np.linalg.norm(U1):.3f};  rank-one norm |V||U| {np.linalg.norm(V0):.3f} -> "
          f"{np.linalg.norm(V1)*np.linalg.norm(U1):.3f}")
    print(f"  cos(V_init, V_trained) = {cos(V0, V1):+.3f}   cos(U_init, U_trained) = {cos(U0, U1):+.3f}")
    E = (U1**2).reshape(6, 128).sum(1) / (U1**2).sum()
    print(f"  trained U energy per head: {np.round(E, 3)}   (init: all in head {c // 128})")
q, k = vecs["q_proj"], vecs["k_proj"]
print(f"cross: cos(V_q, V_k) init {cos(q['V0'], k['V0']):+.3f} -> trained {cos(q['V1'], k['V1']):+.3f};  "
      f"cos(U_q, U_k) init +1.000 -> trained {cos(q['U1'], k['U1']):+.3f}")

fig, axes = plt.subplots(4, 2, figsize=(16, 11), sharex="col")
for i, mat in enumerate(("q_proj", "k_proj")):
    v = vecs[mat]
    for j, (side, lab) in enumerate((("V", "input (read-in) vector V, index = residual dim"),
                                     ("U", "output (write) vector U, index = channel (head*128+dim)"))):
        ax = axes[2 * i + j, 0]; ax.plot(v[f"{side}0"], lw=0.6, color="tab:gray")
        ax.set_title(f"h.{layer}.attn.{mat}:{c}  INIT  {lab}", fontsize=9)
        ax = axes[2 * i + j, 1]; ax.plot(v[f"{side}1"], lw=0.6, color="tab:blue")
        ax.set_title(f"h.{layer}.attn.{mat}:{c}  TRAINED ({dec})  {lab}", fontsize=9)
        if side == "U":
            for a in axes[2 * i + j]:
                for h in range(1, 6): a.axvline(128 * h, color="k", lw=0.4, alpha=0.4)
for a in axes.flat: a.axhline(0, color="k", lw=0.3)
fig.tight_layout()
out = ROOT / "components" / dec / "init_vs_trained" / f"h.{layer}.attn.qk-{c}.png"
out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=110); print("wrote", out)
