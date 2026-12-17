"""Neuron alignment of decompositions A-J (+ Jcont) (all neuron-aligned init: component c starts on
unit c, since C = unit count at every site).

Metric per component: f_c = x_c[c]^2 / |x_c|^2, x = the unit-side factor
(U_c for q/k/v/c_fc, V_c for o_proj/down_proj). Also: argmax == init, mass in the init
head (attention), mass in the init RoPE plane (q/k: coords c and its rotate-half partner).
Alive = mean CI > 1e-6 (sample mean from coci caches; harvest mean for H). A/B U/V dumps
are alive-only, so dead components are only available for C-J.
I/J (recipe swaps G<->H) and Jcont (J continued): U/V + sample mean CI from ij_stats_modal.py.

Local CPU, ~1 min. -> hide/cache/align.pkl + printed tables.
"""
import csv
import pickle
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
MATS = ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "mlp.c_fc", "mlp.down_proj"]
SITES = [f"h.{l}.{m}" for l in range(4) for m in MATS]
INPUT_SIDE = ("o_proj", "down_proj")
DECS = list("ABCDEFGHIJ") + ["Jcont", "Jf100", "Jf10"]  # Jcont = J continued 100k more steps (p-47de0003);
# Jf100/Jf10 = J with faithfulness coeff 100/10 (p-47de0004/5)


def load(name):
    """-> {site: (ids, alive mask, V rows (n, d_in), U rows (n, d_out))}."""
    out = {}
    if name in tuple("CDEFG"):
        uv = np.load(ROOT / f"compare-decomps/hide/cache/uv_{name}.npz")
        co = np.load(ROOT / f"coci-heatmaps/hide/cache/coci_{name}.npz")
        for s in SITES:
            V, U = uv[f"{s}|V"].astype(np.float32), uv[f"{s}|U"].astype(np.float32)
            out[s] = np.arange(len(U)), co[f"{s}|mean"] > 1e-6, V, U
    elif name in ("I", "J", "Jcont", "Jf100", "Jf10"):  # recipe swaps (+ J continued); mean CI from neuron-alignment/hide/ij_stats_modal.py
        uv = np.load(ROOT / f"compare-decomps/hide/cache/uv_{name}.npz")
        mc = np.load(HERE / "cache" / f"meanci_{name}.npz")
        for s in SITES:
            V, U = uv[f"{s}|V"].astype(np.float32), uv[f"{s}|U"].astype(np.float32)
            out[s] = np.arange(len(U)), mc[f"{s}|mean"] > 1e-6, V, U
    elif name in ("A", "B"):
        n = {"A": "newA", "B": "newB"}[name]
        uv = np.load(ROOT / f"coci-heatmaps/hide/cache/uv_{n}.npz")  # alive rows only
        ids = np.load(ROOT / "coci-heatmaps/hide/cache/cross_alive.npz")
        for s in SITES:
            i = ids[f"{n}|{s}"]
            out[s] = i, np.ones(len(i), bool), uv[f"{s}|V"].astype(np.float32), uv[f"{s}|U"].astype(np.float32)
    else:  # H: plain safetensors, V stored (d_in, C)
        d = ROOT / "new-decomps/p-2e0f7537-share"
        uv = load_file(d / "decomposition.safetensors")
        mci = {}
        with open(d / "components.csv") as f:
            for r in csv.DictReader(f):
                mci[(r["site"], int(r["component"]))] = float(r["mean_causal_importance"])
        for s in SITES:
            U = uv[f"{s}.U"].astype(np.float32)
            alive = np.array([mci.get((s, c), 0.0) > 1e-6 for c in range(len(U))])
            out[s] = np.arange(len(U)), alive, uv[f"{s}.V"].T.astype(np.float32), U
    return out


def metrics(site, ids, alive, V, U):
    x = V if site.endswith(INPUT_SIDE) else U
    p = x**2 / (x**2).sum(1, keepdims=True)
    k = np.arange(len(ids))
    res = dict(alive=alive, diag=p[k, ids], argmax_is_init=p.argmax(1) == ids)
    if "attn" in site:
        head = p.reshape(len(ids), 6, 128)[k, ids // 128].sum(1)
        res["head"] = head
    if site.endswith(("q_proj", "k_proj")):
        partner = 128 * (ids // 128) + (ids % 128 + 64) % 128
        res["plane"] = res["diag"] + p[k, partner]
    return res


def table(rows, key, sel, title, fmt="{:.2f}", fn=np.median):
    print(f"\n### {title}")
    for m in MATS:
        line = []
        for n in DECS:
            v = []
            for l in range(4):
                r = rows[n][f"h.{l}.{m}"]
                mask = r["alive"] if sel == "alive" else ~r["alive"]
                v.append(fmt.format(fn(r[key][mask])) if key in r and mask.any() else "  - ")
            line.append(f"{n}: " + " ".join(v))
        print(f"{m:14s} " + " | ".join(line))


if __name__ == "__main__":
    rows = {n: {s: metrics(s, *d[s]) for s in SITES} for n in DECS for d in [load(n)]}
    (HERE / "cache").mkdir(exist_ok=True)
    pickle.dump(rows, open(HERE / "cache" / "align.pkl", "wb"))
    table(rows, "diag", "alive", "median f_c, alive (L0..L3)")
    table(rows, "argmax_is_init", "alive", "frac argmax == init, alive", fn=np.mean)
    table(rows, "head", "alive", "median mass in init head, alive (chance 1/6)")
    table(rows, "plane", "alive", "median mass in init RoPE plane, alive")
    table(rows, "diag", "dead", "median f_c, DEAD (C-J only)")
