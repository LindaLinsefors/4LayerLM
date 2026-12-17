"""Score memorized-text continuations for pile_4l and freqtest47 (local CPU, ~1 min).

Each snippet is fed as [<|endoftext|>] + tokens(cue + continuation). Per continuation
token t_i we record, for each model:
  p_full  = p(t_i | EOS, t_<i)          teacher-forced, full context
  rank    = rank of t_i in that distribution (0 = top-1); top1 = argmax token
  p_local = p(t_i | EOS, t_{i-1})       control: previous token only
plus greedy decoding from the cue: how many continuation tokens are reproduced
exactly before the first mismatch.

-> hide/cache/results.json
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from load import PILE_4L, _load_target_model, load_sink, load_tokenizer  # noqa: E402
from snippets import SNIPPETS  # noqa: E402

EOS = 0


def split_tokens(tok, text):
    """Tokenize cue|continuation jointly; cue = tokens ending at or before the '|'."""
    cut = text.index("|")
    full = text.replace("|", "", 1)
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    n_cue = sum(1 for _s, e in offs if e <= cut)
    return ids, n_cue


@torch.no_grad()
def score(model, ids, n_cue):
    seq = torch.tensor([[EOS] + ids])
    logp = model(seq)[0].log_softmax(-1)  # position j predicts seq[j+1]
    cont = range(n_cue, len(ids))
    tgt = torch.tensor([ids[i] for i in cont])
    lp_full = logp[[i for i in cont], tgt]  # seq index i predicts ids[i]
    rank = (logp[[i for i in cont]] > lp_full[:, None]).sum(-1)
    top1 = logp[[i for i in cont]].argmax(-1)

    prev = [EOS if i == 0 else ids[i - 1] for i in cont]
    local = torch.tensor([[EOS, p] for p in prev])
    lp_local = model(local)[:, 1].log_softmax(-1)[torch.arange(len(tgt)), tgt]

    # greedy from the cue
    gen = [EOS] + ids[:n_cue]
    match = 0
    for i in cont:
        nxt = int(model(torch.tensor([gen]))[0, -1].argmax())
        if nxt != ids[i]:
            break
        gen.append(nxt)
        match += 1
    return dict(p_full=lp_full.exp().tolist(), rank=rank.tolist(), top1=top1.tolist(),
                p_local=lp_local.exp().tolist(), greedy_match=match)


def main():
    tok = load_tokenizer("pile_4l")
    models = {
        "pile_4l": _load_target_model(PILE_4L / "target_model_t-9d2b8f02",
                                      "model_step_99999.safetensors"),
        "freqtest47": load_sink(47)[0],
    }
    out = []
    for cat, text in SNIPPETS:
        ids, n_cue = split_tokens(tok, text)
        assert 0 < n_cue < len(ids), text
        row = dict(category=cat, text=text, cue_ids=ids[:n_cue], cont_ids=ids[n_cue:],
                   cont_tokens=tok.convert_ids_to_tokens(ids[n_cue:]))
        for name, m in models.items():
            row[name] = score(m, ids, n_cue)
        out.append(row)
    (HERE / "cache").mkdir(exist_ok=True)
    (HERE / "cache" / "results.json").write_text(json.dumps(out, indent=1))
    print(f"scored {len(out)} snippets")


if __name__ == "__main__":
    main()
