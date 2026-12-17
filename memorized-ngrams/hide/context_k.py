"""How much snippet context does each model need? (local CPU, ~1 min)

For every continuation token x_i of the boilerplate snippets the model sees
    [unrelated Pile text (48 tokens)] + x_{i-k} ... x_{i-1}
and we record p(x_i) and whether x_i is top-1, for k = 1, 2, 3, 4, 6 and "all"
(the whole snippet up to i). Averaged over N_PREFIX different unrelated prefixes
(first 48 tokens of cached Pile rows), so position 0 / the EOS sink is never the
k-gram's immediate neighbour.

-> hide/cache/context_k.json
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from load import PILE_4L, _load_target_model, load_sink  # noqa: E402

KS = [1, 2, 3, 4, 6, 0]  # 0 = all
N_PREFIX, L_PREFIX = 8, 48
CATS = {"boilerplate"}


@torch.no_grad()
def main():
    rows = torch.load(ROOT / "context-loss/hide/cache/pile_rows.pt")
    prefixes = [rows[j][:L_PREFIX].tolist() for j in range(N_PREFIX)]
    R = json.loads((HERE / "cache" / "results.json").read_text())
    snips = [r for r in R if r["category"] in CATS]
    models = {
        "pile_4l": _load_target_model(PILE_4L / "target_model_t-9d2b8f02",
                                      "model_step_99999.safetensors"),
        "freqtest47": load_sink(47)[0],
    }
    out = []
    for r in snips:
        ids, n_cue = r["cue_ids"] + r["cont_ids"], len(r["cue_ids"])
        res = {m: {str(k): {"p": [], "top1": []} for k in KS} for m in models}
        for k in KS:
            seqs, tgts = [], []
            for i in range(n_cue, len(ids)):
                ctx = ids[:i] if k == 0 else ids[max(0, i - k):i]
                for pre in prefixes:
                    seqs.append(pre + ctx)
                    tgts.append(ids[i])
            L = max(map(len, seqs))
            x = torch.zeros(len(seqs), L, dtype=torch.long)
            last = torch.tensor([len(s) - 1 for s in seqs])
            for j, s in enumerate(seqs):
                x[j, :len(s)] = torch.tensor(s)  # right-pad; causal model ignores the pad
            tg = torch.tensor(tgts)
            for m, model in models.items():
                logp = model(x)[torch.arange(len(seqs)), last].log_softmax(-1)
                p = logp[torch.arange(len(seqs)), tg].exp().view(-1, N_PREFIX)
                top = (logp.argmax(-1) == tg).float().view(-1, N_PREFIX)
                res[m][str(k)]["p"] = p.mean(1).tolist()
                res[m][str(k)]["top1"] = top.mean(1).tolist()
        out.append(dict(text=r["text"], cont_ids=r["cont_ids"], res=res))
    (HERE / "cache" / "context_k.json").write_text(json.dumps(out))
    print(f"done: {len(out)} snippets")


if __name__ == "__main__":
    main()
