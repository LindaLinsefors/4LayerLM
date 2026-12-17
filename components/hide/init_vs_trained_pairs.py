"""Init vs trained factors for same-index component PAIRS (q/k, v/o, c_fc/down_proj):
per layer and pair type, the union of each matrix's top-20 sample-mean-CI components with their
partners (20-40 figures per pairing).

Neuron-aligned init (glu_transformer._neuron_aligned_site_factors), nn.Linear W (d_out, d_in):
  q/k/v/c_fc (units on OUTPUT):  U_c = e_c (d_out),  V_c = W[c, :] (d_in)
  o/down     (units on INPUT):   V_c = e_c (d_in),   U_c = W[:, c] (d_out)
Trained factors from compare-decomps uv dumps (V rows = read-in, U rows = write).
Figures: components/<dec>/init_vs_trained/h.<l>.<pair>/<max mean CI>-CI-<c>-cos<trained link cosine>.png ; summary.md.

usage: python init_vs_trained_pairs.py [dec=F]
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
dec = sys.argv[1] if len(sys.argv) > 1 else "F"
TOP = 20
ALIVE = 1e-6   # sample mean CI above this = alive; dead components get gray trained panels + red cross
W = load_file(ROOT / "sink-models/pretrain_cache" / TARGET[dec] / "model_step_100000.safetensors")
uv = np.load(ROOT / "compare-decomps/hide/cache" / f"uv_{dec}.npz")
coci = np.load(ROOT / "coci-heatmaps/hide/cache" / f"coci_{dec}.npz")
OUT = ROOT / "components" / dec / "init_vs_trained"
PAIRS = [("qk", "attn.q_proj", "attn.k_proj"), ("vo", "attn.v_proj", "attn.o_proj"),
         ("mlp", "mlp.c_fc", "mlp.down_proj")]
UNITS_ON_INPUT = {"attn.o_proj", "mlp.down_proj"}

def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def factors(key, kind, c):
    w = W[f"{key}.weight"].astype(np.float64)
    if kind in UNITS_ON_INPUT:
        V0 = np.zeros(w.shape[1]); V0[c] = 1.0; U0 = w[:, c]
    else:
        V0 = w[c]; U0 = np.zeros(w.shape[0]); U0[c] = 1.0
    return dict(V0=V0, U0=U0, V1=uv[f"{key}|V"][c].astype(np.float64), U1=uv[f"{key}|U"][c].astype(np.float64))

rows = []
for layer in range(4):
    for pname, ka, kb in PAIRS:
        keya, keyb = f"h.{layer}.{ka}", f"h.{layer}.{kb}"
        ma, mb = coci[f"{keya}|mean"], coci[f"{keyb}|mean"]
        pair_ci = np.maximum(ma, mb)   # file-name tag: the CI that got the pair selected
        sel = np.union1d(np.argsort(-ma)[:TOP], np.argsort(-mb)[:TOP])
        folder = OUT / f"h.{layer}.{pname}"; folder.mkdir(parents=True, exist_ok=True)
        for c in sel[np.argsort(-pair_ci[sel])]:
            A, B = factors(keya, ka, c), factors(keyb, kb, c)
            # the shared channel: A's write vs B's read (both one-hot at init)
            rows.append(dict(layer=layer, pair=pname, c=int(c), ci_a=ma[c], ci_b=mb[c],
                             cV_a=cos(A["V0"], A["V1"]), cU_a=cos(A["U0"], A["U1"]),
                             cV_b=cos(B["V0"], B["V1"]), cU_b=cos(B["U0"], B["U1"]),
                             link=cos(A["U1"], B["U1"]) if pname == "qk" else cos(A["U1"], B["V1"]),
                             norm_a=np.linalg.norm(A["V1"]) * np.linalg.norm(A["U1"]) / np.linalg.norm(A["V0"]) / np.linalg.norm(A["U0"]),
                             norm_b=np.linalg.norm(B["V1"]) * np.linalg.norm(B["U1"]) / np.linalg.norm(B["V0"]) / np.linalg.norm(B["U0"])))
            fig, axes = plt.subplots(4, 2, figsize=(16, 11))
            for i, (key, kind, v) in enumerate(((keya, ka, A), (keyb, kb, B))):
                for j, (side, lab) in enumerate((("V", "input (read-in) vector V"), ("U", "output (write) vector U"))):
                    dead = coci[f"{key}|mean"][c] <= ALIVE
                    for col, (tag, color) in enumerate((("INIT", "tab:gray"), (f"TRAINED ({dec})", "tab:blue"))):
                        ax = axes[2 * i + j, col]; vec = v[f"{side}{col}"]
                        if col == 1 and dead:
                            color, tag = "silver", f"TRAINED ({dec}) -- DEAD (mean CI <= 1e-6)"
                        ax.plot(vec, lw=0.6, color=color); ax.axhline(0, color="k", lw=0.3)
                        ax.set_title(f"{key}:{c}  {tag}  {lab}  (dim {len(vec)}, |.|={np.linalg.norm(vec):.2f})", fontsize=9,
                                     color="red" if (col == 1 and dead) else "black")
                        if col == 1 and dead:
                            ax.plot([0, 1], [0, 1], transform=ax.transAxes, color="red", lw=3, alpha=0.6)
                            ax.plot([0, 1], [1, 0], transform=ax.transAxes, color="red", lw=3, alpha=0.6)
                        if "attn" in key and len(vec) == 768 and ((side == "U") != (kind in UNITS_ON_INPUT)):
                            for h in range(1, 6): ax.axvline(128 * h, color="k", lw=0.4, alpha=0.4)
            link = rows[-1]["link"]
            link_lab = "cos(U_q, U_k)" if pname == "qk" else f"cos(U_{ka.split('.')[1]}, V_{kb.split('.')[1]})"
            fig.suptitle(f"{dec}  {keya}:{c} (mean CI {ma[c]:.3g})  +  {keyb}:{c} (mean CI {mb[c]:.3g})      "
                         f"{link_lab} after training = " + r"$\bf{" + f"{link:+.2f}" + "}$", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            fig.savefig(folder / f"{pair_ci[c]:.2f}-CI-{c}-cos{link:+.2f}.png", dpi=100); plt.close(fig)
        print("done", keya, keyb)

lines = [f"# {dec}: init vs trained, top-{TOP} same-index component pairs per layer and pair type\n",
         f"Pairs (q:c,k:c), (v:c,o:c), (c_fc:c,down:c): union of each matrix's top-{TOP} sample-mean-CI components with their partners, sorted by max(CI a, CI b).",
         "cos(init,trained) per factor; *link* = cos(U_a, U_b) for q/k (shared write channel), cos(U_a, V_b) for v/o and c_fc/down",
         "(A's write vs B's read, = 1 at init); *norm ratio* = ‖V‖‖U‖ trained / init.\n",
         "| layer | pair | c | CI a | CI b | cosV a | cosU a | cosV b | cosU b | link | norm a | norm b |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['layer']} | {r['pair']} | {r['c']} | {r['ci_a']:.3g} | {r['ci_b']:.3g} | {r['cV_a']:+.2f} | {r['cU_a']:+.2f} | "
                 f"{r['cV_b']:+.2f} | {r['cU_b']:+.2f} | {r['link']:+.2f} | {r['norm_a']:.2f} | {r['norm_b']:.2f} |")
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote", OUT / "summary.md")
