"""Component groups for the Lorem-ipsum group ablations (local, seconds).

Active = mean CI > 0.05 over the passage positions from 'orem' on. Groups split the active
components by how often they fire on generic Pile text (sample mean CI over the 4,000 cached
rows, neuron-alignment/hide/cache/meanci_J.npz):
  dense      Pile mean CI >= 0.3   (always-on infrastructure)
  mid        0.03 .. 0.3
  selective  < 0.03                (and per layer / attention vs MLP)
  enriched20 the 20 comps with the largest passage-CI / Pile-mean-CI ratio
-> hide/cache/lorem_groups.json, consumed by
   modal run memorized-ngrams/hide/lorem_components_modal.py --groups <that json>
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

d = np.load(HERE / "cache/lorem_J.npz")
mc = np.load(ROOT / "neuron-alignment/hide/cache/meanci_J.npz")
sites = [str(s) for s in d["sites"]]

recs = []  # (site, comp, passage mean CI, pile mean CI)
for s in sites:
    m = d[f"ci|{s}"][2:].mean(0)
    for c in np.nonzero(m > 0.05)[0]:
        recs.append((s, int(c), float(m[c]), float(mc[f"{s}|mean"][c])))


def group(pred):
    g = {}
    for s, c, m, pm in recs:
        if pred(s, m, pm):
            g.setdefault(s, []).append(c)
    return g


groups = {
    "dense": group(lambda s, m, pm: pm >= 0.3),
    "mid": group(lambda s, m, pm: 0.03 <= pm < 0.3),
    "selective": group(lambda s, m, pm: pm < 0.03),
    "selective_attn": group(lambda s, m, pm: pm < 0.03 and ".attn." in s),
    "selective_mlp": group(lambda s, m, pm: pm < 0.03 and ".mlp." in s),
    **{f"selective_L{l}": group(lambda s, m, pm, l=l: pm < 0.03 and s.startswith(f"h.{l}."))
       for l in range(4)},
}
top = sorted(recs, key=lambda r: -r[2] / max(r[3], 1e-7))[:20]
groups["enriched20"] = {}
for s, c, _m, _pm in top:
    groups["enriched20"].setdefault(s, []).append(c)

(HERE / "cache/lorem_groups.json").write_text(json.dumps(groups))
for k, g in groups.items():
    print(f"{k:15s} {sum(len(v) for v in g.values()):5d} comps")
