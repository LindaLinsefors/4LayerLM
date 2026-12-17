"""Build intruder-detection trials (paper protocol, prev_paper appendix +
param-decomp-vpd/param_decomp/harvest/intruder.py) for the neuron-interp
comparison: for every selected neuron (cache/neuron_interp_selection.json)
three "units" are scored --

  neuron : the target model's hidden unit i (post-GELU activation a);
           firing = a > NEURON_FRAC * max_i(a) over the 2.05M-token sample
  c_fc   : F component h.<l>.mlp.c_fc:i,     firing = CI > 0.1 (paper's tau_ci)
  down   : F component h.<l>.mlp.down_proj:i, firing = CI > 0.1

Per unit: up to N_EXAMPLES random activating windows (20 tokens each side of
a firing position, truncated at row boundaries; firing tokens = the unit's own
firing mask inside the window).  Each trial shows N_REAL real windows plus one
intruder window from a different unit of the SAME measure with similar firing
density (|log10 density difference| <= DENS_TOL, else nearest), at a random
position; the judge must name the intruder.  N_TRIALS trials per unit.

Outputs (cache/trials/): batch_<k>.md (BATCH trials each, the prompt text the
judge sees), truth.json (trial id -> correct answer + unit metadata), and
units.json (per-unit density/example counts).

Usage: PYTHONUTF8=1 python ci-clusters/hide/build_trials.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from load import load_tokenizer  # noqa: E402

CACHE = HERE / "cache"
OUT = CACHE / "trials"
ROW_LEN = 512
CTX = 20
N_EXAMPLES = 30
N_REAL = 4
N_TRIALS = 5
DENS_TOL = 0.3          # log10 units (factor 2)
NEURON_FRAC = 0.3
BATCH = 30
MEASURES = ["neuron", "c_fc", "down"]


def unpack_rows(bits, T):
    return np.unpackbits(bits)[:T].astype(bool)


def main():
    rng = np.random.default_rng(0)
    tok = load_tokenizer("pile_4l")
    rows = torch.load(ROOT / "context-loss" / "hide" / "cache" / "pile_rows.pt")
    rows = np.stack([r[:ROW_LEN].numpy() for r in rows]).astype(np.int64)   # (4000, 512)
    flat = rows.reshape(-1)
    T = flat.size
    sel = json.loads((CACHE / "neuron_interp_selection.json").read_text())
    cf = np.load(CACHE / "nf_comp_fires_F.npz")
    na = np.load(CACHE / "nf_neuron_acts_45.npz")
    assert int(cf["T"]) == T == int(na["T"])

    # ---- firing masks per unit --------------------------------------------
    units = []      # dicts: layer, neuron, group, measure, mask(bool T)
    cunit = {tuple(u): k for k, u in enumerate(cf["units"].tolist())}
    nunit = {tuple(u): k for k, u in enumerate(na["neurons"].tolist())}
    offsets = np.concatenate([[0], np.cumsum(na["n_store"])])
    for l in range(4):
        for group in ("paired", "unpaired"):
            for i in sel[str(l)][group]:
                k = nunit[(l, i)]
                pos, val = na["pos"][offsets[k]:offsets[k + 1]], na["val"][offsets[k]:offsets[k + 1]]
                m = np.zeros(T, bool)
                m[pos[val.astype(np.float32) > NEURON_FRAC * na["amax"][k]]] = True
                units.append(dict(layer=l, neuron=i, group=group, measure="neuron", mask=m))
                for kind, name in ((0, "c_fc"), (1, "down")):
                    m = unpack_rows(cf["fires"][cunit[(l, kind, i)]], T)
                    units.append(dict(layer=l, neuron=i, group=group, measure=name, mask=m))
    for u in units:
        u["density"] = float(u["mask"].mean())
        u["n_fires"] = int(u["mask"].sum())

    # ---- example windows ----------------------------------------------------
    def window(u, p):
        r, c = divmod(int(p), ROW_LEN)
        lo, hi = max(c - CTX, 0), min(c + CTX + 1, ROW_LEN)
        ids = rows[r, lo:hi]
        fir = u["mask"][r * ROW_LEN + lo:r * ROW_LEN + hi]
        return ids, fir

    for u in units:
        fires = np.nonzero(u["mask"])[0]
        if len(fires) > N_EXAMPLES:
            fires = rng.choice(fires, N_EXAMPLES, replace=False)
        u["examples"] = [window(u, p) for p in fires]

    eligible = [u for u in units if len(u["examples"]) >= N_REAL + 1]
    print(f"{len(units)} units, {len(eligible)} eligible (>= {N_REAL + 1} examples)")
    for meas in MEASURES:
        for g in ("paired", "unpaired"):
            n = sum(1 for u in units if u["measure"] == meas and u["group"] == g)
            e = sum(1 for u in eligible if u["measure"] == meas and u["group"] == g)
            print(f"  {meas:7s} {g:9s}: {e}/{n} eligible")

    # ---- render helpers -----------------------------------------------------
    def fmt(ids, fir):
        spans = [tok.decode([int(t)]) for t in ids]
        raw = "".join(spans)
        ann = "".join(f"[[[{s}]]]" if f else s for s, f in zip(spans, fir))
        return f"<raw>{raw}</raw>\n<annotated>{ann}</annotated>"

    # ---- trials -------------------------------------------------------------
    truth, prompts = {}, []
    for ui, u in enumerate(eligible):
        pool = [v for v in eligible if v["measure"] == u["measure"] and v["neuron"] != u["neuron"]
                or (v["measure"] == u["measure"] and v["layer"] != u["layer"])]
        ld = np.log10(u["density"])
        near = [v for v in pool if abs(np.log10(v["density"]) - ld) <= DENS_TOL]
        if not near:
            near = [min(pool, key=lambda v: abs(np.log10(v["density"]) - ld))]
        for t in range(N_TRIALS):
            real_idx = rng.choice(len(u["examples"]), N_REAL, replace=False)
            donor = near[rng.integers(len(near))]
            intr = donor["examples"][rng.integers(len(donor["examples"]))]
            k = int(rng.integers(N_REAL + 1))
            exs = [u["examples"][j] for j in real_idx]
            exs.insert(k, intr)
            tid = f"t{len(prompts):04d}"
            body = "".join(f"<example_{j + 1}>\n{fmt(*e)}\n</example_{j + 1}>\n\n"
                           for j, e in enumerate(exs))
            prompts.append((tid, body))
            truth[tid] = dict(answer=k + 1, unit=ui, layer=u["layer"], neuron=u["neuron"],
                              group=u["group"], measure=u["measure"],
                              donor=dict(layer=donor["layer"], neuron=donor["neuron"],
                                         group=donor["group"]))
    order = rng.permutation(len(prompts))
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("batch_*.md"):
        f.unlink()
    n_total = N_REAL + 1
    header = (
        f"Each trial below shows {n_total} text snippets from a neural network's training data. "
        f"{N_REAL} come from contexts where the SAME component fires strongly. One is an INTRUDER "
        "from a DIFFERENT component.\n\nEach example is shown in two views: <raw> is the literal "
        "text, and <annotated> is the same text with firing tokens wrapped in [[[brackets]]]. "
        "Compare the two to see which tokens are highlighted.\n\nFor each trial: identify what "
        "pattern the majority share, then pick the example that does not fit. Trials are "
        "independent.\n\n")
    for b in range(0, len(order), BATCH):
        parts = [header]
        for j in order[b:b + BATCH]:
            tid, body = prompts[j]
            parts.append(f"## TRIAL {tid}\n\n{body}")
        (OUT / f"batch_{b // BATCH:03d}.md").write_text("".join(parts), encoding="utf-8")
    (OUT / "truth.json").write_text(json.dumps(truth, indent=0))
    (OUT / "units.json").write_text(json.dumps(
        [{k: v for k, v in u.items() if k not in ("mask", "examples")}
         | {"n_examples": len(u["examples"])} for u in units], indent=0))
    print(f"{len(prompts)} trials in {(len(order) + BATCH - 1) // BATCH} batches -> {OUT}")


if __name__ == "__main__":
    main()
