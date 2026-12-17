"""Layer-0 attention of sink seed 45 (t-87f91319) computed through decomposition
F's q/k COMPONENT activations instead of q/k vectors, then thresholded on the
component-pair interaction strength; KL from the original model vs threshold.

Math.  With F's rank-one factors (V_c read-in, U_c write, W = sum_c U_c V_c^T,
so q = sum_c a_c U_c with a_c = x.V_c), the per-head layer-0 attention logit
between query position i and key position j is EXACTLY the bilinear form

    score_h(i, j) = sum_{c, c'} a^q_c(i) a^k_{c'}(j) (R_i U^q_{c,h}).(R_j U^k_{c',h}) / sqrt(128)
                  = sum_{c, c'} a^q_c(i) a^k_{c'}(j) S_h(c, c', i - j)

where S_h(c, c', D) = (R_D U^q_{c,h}).U^k_{c',h}/sqrt(128) is the per-pair,
per-head, per-distance map drawn in components/F/q_dot_k (R = RoPE rotation,
relative-position identity).  So: compute the two component-activation
vectors a^q(i) (768) and a^k(j) (768) per position and contract them against
the pair map.  This reproduces the ORIGINAL model up to F's parameter
faithfulness error (||W - U^T V|| / ||W|| = 0.28%).

Thresholding.  Pair strength = the q_dot_k figures' typical-activation-
weighted map: m(c, c') = max_D |t_c t_{c'} sum_h S_h(c, c', D)| ("total", the
all-heads-sum panel) or max_{D,h} |t_c t_{c'} S_h| ("head").  Pairs with
m < threshold get keep(c, c') = 0, i.e. their term is dropped from the
bilinear form; everything else in the network (v/o, layers 1-3) is untouched.
--alive-only (user request 2026-09-21, after the dead-component finding):
every variant restricted to alive x alive pairs (sample mean CI > 1e-6 both
sides) BEFORE thresholding; results in cache/asweep*.npz (plot.py alive).
"perhead" (the user's intended variant, added 2026-09-21): the decision is
made PER HEAD, keep_h(c, c') = [max_D |t_c t_c' S_h(c, c', D)| >= threshold],
so a pair can stay in one head and be removed from another.  "head<h>"
(h = 0..5): sweep the threshold of ONE head only, the other five heads keep
every pair (one curve per head; user request 2026-09-21).
KL(P_orig || P_thr) of next-token distributions, mean over tokens.

Implementation (Torch, one A10G container per (strength, threshold)):
    Q_c(i) = a^q_c(i) R_i U^q_c          (B, T, Cq, 768)   -- chunked over c
    K~_c(j) = sum_{c'} keep(c,c') a^k_{c'}(j) R_j U^k_{c'}    (B, T, Cq, 768)
    score_h(i, j) = sum_c Q_c(i)_h . K~_c(j)_h / sqrt(128)
then the model's own sink softmax (GPT-OSS slot with h.0.attn.sinks) and v/o.

Modes:
    modal run comp_attn_modal.py --mode verify   # keep = all ones, fp64 check
    modal run comp_attn_modal.py --mode sweep    # parallel starmap, both strengths
    modal run comp_attn_modal.py --mode ci-masked  # CI-masked reference (needs
                                                   # ci_dump_modal.py first)
    modal run comp_attn_modal.py --mode ci-masked-heads  # one head CI-masked
Outputs -> qk-comp-threshold/hide/cache/{verify.npz, sweep.npz, strength.npz}.
Inputs from volume vpd-4layer: /uv_F.npz, /fitted_freqs_avg.npz (F's
training-time RoPE), /pile_rows.npy, /sink-models/pretrain_cache/spd-t-87f91319.
"""
import math
import sys
from pathlib import Path

import modal

app = modal.App("qk-comp-threshold")
vol = modal.Volume.from_name("vpd-4layer")

if modal.is_local():
    HERE = Path(__file__).resolve().parent
    ROOT = HERE.parents[1]
    _files = {str(ROOT / "prev_paper/model_def.py"): "/model_def.py",
              str(ROOT / "components/hide/cache/typical_act_F.npz"):
              "/typical_act_F.npz"}
else:
    HERE = ROOT = None
    _files = {}

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch", "numpy", "safetensors", "pyyaml")
for src, dst in _files.items():
    image = image.add_local_file(src, dst)

N_HEAD, HEAD_DIM, T = 6, 128, 512
C_CHUNK = 64          # query-component chunk in the masked contraction
SQ = 1.0 / math.sqrt(HEAD_DIM)

THRESHOLDS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0,
              3.0, 5.0, 8.0, 12.0, 20.0]
STRENGTHS = ["total", "head"]
N_ROWS = 400          # rows of the shared 4,000-row Pile cache scored per job


# ----------------------------------------------------------------- setup ----
def setup(dtype):
    """Model (fitted RoPE), F's L0 q/k factors, rotated factor tables."""
    import numpy as np
    import torch
    import yaml
    from safetensors.torch import load_file
    sys.path.insert(0, "/")
    from model_def import LlamaSimpleMLP, LlamaSimpleMLPConfig

    dev = "cuda"
    tdir = Path("/data/sink-models/pretrain_cache/spd-t-87f91319")
    cfg = yaml.safe_load(open(tdir / "model_config.yaml"))
    cfg.setdefault("flash_attention", False)
    model = LlamaSimpleMLP(LlamaSimpleMLPConfig(**cfg))
    missing, unexpected = model.load_state_dict(
        load_file(tdir / "model_step_100000.safetensors"), strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    inv_freq = torch.tensor(np.exp(np.load("/data/fitted_freqs_avg.npz")
                                   ["log_inv_freq"]), dtype=torch.float32)
    ang = torch.arange(T, dtype=torch.float32)[:, None] * inv_freq[None]
    emb = torch.cat([ang, ang], -1)
    for blk in model.h:
        blk.attn.rotary_sin.copy_(emb.sin())
        blk.attn.rotary_cos.copy_(emb.cos())
    model = model.to(dev, dtype).eval()

    uv = np.load("/data/uv_F.npz")
    fac = {k: torch.tensor(uv[f"h.0.attn.{k}"], dtype=dtype, device=dev)
           for k in ["q_proj|V", "q_proj|U", "k_proj|V", "k_proj|U"]}
    cos = model.h[0].attn.rotary_cos.to(dtype)   # (T, 128)
    sin = model.h[0].attn.rotary_sin.to(dtype)

    def rot(t):
        return torch.cat([-t[..., HEAD_DIM // 2:], t[..., :HEAD_DIM // 2]], -1)

    def rotated(U):  # (C, 768) -> (T, C, 6, 128): R_i U_{c,h}
        Uh = U.view(-1, N_HEAD, HEAD_DIM)
        return (Uh[None] * cos[:, None, None] + rot(Uh)[None] * sin[:, None, None])
    Qrot = rotated(fac["q_proj|U"])
    Krot = rotated(fac["k_proj|U"])
    return model, fac, Qrot, Krot


def strength_matrices(fac, Qrot, typ_q, typ_k):
    """(Cq, Ck) max_D |t t' sum_h S_h| and max_{D,h} |t t' S_h| in logits."""
    import torch
    Uk = fac["k_proj|U"].view(-1, N_HEAD, HEAD_DIM)
    Cq = Qrot.shape[1]
    tot = torch.empty(Cq, Uk.shape[0], device=Qrot.device)
    ph = torch.empty(N_HEAD, Cq, Uk.shape[0], device=Qrot.device)  # per head
    for c0 in range(0, Cq, C_CHUNK):
        # Qrot[D, c] = R_D U^q_c  ->  S_h(c, c', D) = (R_D U^q_c,h).U^k_c',h / sqrt(128)
        S = torch.einsum("dchp,khp->ckhd", Qrot[:, c0:c0 + C_CHUNK], Uk) * SQ
        S = S * typ_q[c0:c0 + C_CHUNK, None, None, None] * typ_k[None, :, None, None]
        tot[c0:c0 + C_CHUNK] = S.sum(2).abs().amax(-1)
        ph[:, c0:c0 + C_CHUNK] = S.abs().amax(-1).permute(2, 0, 1)
    return tot, ph.amax(0), ph


def comp_scores(x, fac, Qrot, Krot, keep, ci=None):
    """Layer-0 attention logits (B, 6, T, T) from component activations.
    ci = optional (ci_q, ci_k) per-token multipliers (B, T, C): the CI-masked
    forward a_c -> a_c * CI_c(token)."""
    import torch
    B = x.shape[0]
    aq = x @ fac["q_proj|V"].T        # (B, T, Cq)   a^q_c(i) = x_i . V^q_c
    ak = x @ fac["k_proj|V"].T        # (B, T, Ck)
    if ci is not None:
        aq, ak = aq * ci[0], ak * ci[1]
    Cq = aq.shape[-1]
    out = torch.zeros(B, N_HEAD, T, T, dtype=x.dtype, device=x.device)
    for b in range(B):
        # per-component key vectors, activation-scaled: a^k_c'(j) R_j U^k_c'
        Kw = (ak[b][:, :, None, None] * Krot).reshape(T, -1, N_HEAD * HEAD_DIM)
        for c0 in range(0, Cq, C_CHUNK):
            if keep.dim() == 2:                               # one mask, all heads
                kc = keep[c0:c0 + C_CHUNK]                    # (cc, Ck)
                Kt = torch.matmul(kc, Kw).view(T, -1, N_HEAD, HEAD_DIM)
            else:                                             # per-head masks
                Kwh = Kw.view(T, -1, N_HEAD, HEAD_DIM)
                Kt = torch.stack([torch.matmul(keep[h, c0:c0 + C_CHUNK], Kwh[:, :, h])
                                  for h in range(N_HEAD)], dim=2)  # (T, cc, 6, 128)
            Qw = (aq[b][:, c0:c0 + C_CHUNK, None, None]
                  * Qrot[:, c0:c0 + C_CHUNK]).reshape(T, -1, N_HEAD, HEAD_DIM)
            # score_h(i, j) += sum_{c, d} Qw[i, c, h, d] Kt[j, c, h, d]
            out[b] += torch.einsum("ichd,jchd->hij", Qw, Kt)
    return out * SQ


def patched_attn(attn, scores):
    """Replace h.0.attn's q.k logits by `scores` (B, 6, T, T); rest unchanged."""
    import torch
    import torch.nn.functional as F

    def fwd(x):
        B, Tt, C = x.shape
        v = attn.v_proj(x).view(B, Tt, N_HEAD, HEAD_DIM).transpose(1, 2)
        att = scores.masked_fill(attn.bias[:, :, :Tt, :Tt] == 0, float("-inf"))
        sink = attn.sinks.view(1, -1, 1, 1).expand(B, -1, Tt, 1)
        att = F.softmax(torch.cat([att, sink.to(att.dtype)], -1), -1)
        y = att[..., :-1] @ v
        return attn.o_proj(y.transpose(1, 2).contiguous().view(B, Tt, C))
    return fwd


def run_rows(model, fac, Qrot, Krot, keep, rows, batch, ci=None, ci_head=None):
    """Per-token KL(orig || comp), NLLs and top-1 agreement over `rows`.
    ci = optional (N, T, C) float16 numpy pair (ci_q, ci_k) aligned with rows;
    ci_head = apply the CI mask to that ONE head only (other heads exact)."""
    import torch
    import torch.nn.functional as F
    attn = model.h[0].attn
    orig_fwd = attn.forward
    kl, nll_o, nll_c, agree = [], [], [], []
    with torch.no_grad():
        for r0 in range(0, len(rows), batch):
            ids = torch.tensor(rows[r0:r0 + batch, :T], device="cuda")
            tgt = torch.tensor(rows[r0:r0 + batch, 1:T + 1], device="cuda")
            attn.forward = orig_fwd
            lo = model(ids).float()
            # layer-0 attention input = rms_1(wte[ids]) (no positional embedding)
            x = model.h[0].rms_1(model.wte(ids))
            cib = None if ci is None else tuple(
                torch.tensor(c[r0:r0 + batch], device="cuda").to(x.dtype) for c in ci)
            sc = comp_scores(x, fac, Qrot, Krot, keep, cib)
            if ci_head is not None:      # splice: only head ci_head is CI-masked
                full = comp_scores(x, fac, Qrot, Krot, keep, None)
                full[:, ci_head] = sc[:, ci_head]
                sc = full
            attn.forward = patched_attn(attn, sc)
            lc = model(ids).float()
            attn.forward = orig_fwd
            lp_o, lp_c = F.log_softmax(lo, -1), F.log_softmax(lc, -1)
            kl.append((lp_o.exp() * (lp_o - lp_c)).sum(-1).cpu())
            nll_o.append(-lp_o.gather(-1, tgt[..., None])[..., 0].cpu())
            nll_c.append(-lp_c.gather(-1, tgt[..., None])[..., 0].cpu())
            agree.append((lo.argmax(-1) == lc.argmax(-1)).cpu())
    cat = lambda l: torch.cat(l).reshape(-1).numpy()
    return dict(kl=cat(kl), nll_orig=cat(nll_o), nll_comp=cat(nll_c),
                agree=cat(agree))


# ------------------------------------------------------------- Modal fns ----
@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def verify(n_rows: int = 8):
    """keep = 1: component scores vs original and vs (U^T V)-reconstructed
    weights, fp64; plus KL/logit differences at the output."""
    import numpy as np
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    dt = torch.float64
    model, fac, Qrot, Krot = setup(dt)
    rows = np.load("/data/pile_rows.npy")[:n_rows]
    keep = torch.ones(768, 768, dtype=dt, device="cuda")
    attn = model.h[0].attn
    res = {}
    with torch.no_grad():
        ids = torch.tensor(rows[:, :T], device="cuda")
        x = model.h[0].rms_1(model.wte(ids))
        # original scores, exactly as the model computes them
        q = attn.q_proj(x).view(n_rows, T, N_HEAD, HEAD_DIM).transpose(1, 2)
        k = attn.k_proj(x).view(n_rows, T, N_HEAD, HEAD_DIM).transpose(1, 2)
        cos, sin = attn.rotary_cos[None, :T], attn.rotary_sin[None, :T]
        q, k = attn._apply_rotary_pos_emb(q, k, cos, sin)
        s_orig = (q @ k.transpose(-2, -1)) * SQ
        # reconstructed-weight scores: W -> U^T V (the components' sum)
        Wq, Wk = attn.q_proj.weight.clone(), attn.k_proj.weight.clone()
        attn.q_proj.weight.copy_(fac["q_proj|U"].T @ fac["q_proj|V"])
        attn.k_proj.weight.copy_(fac["k_proj|U"].T @ fac["k_proj|V"])
        q = attn.q_proj(x).view(n_rows, T, N_HEAD, HEAD_DIM).transpose(1, 2)
        k = attn.k_proj(x).view(n_rows, T, N_HEAD, HEAD_DIM).transpose(1, 2)
        q, k = attn._apply_rotary_pos_emb(q, k, cos, sin)
        s_recon = (q @ k.transpose(-2, -1)) * SQ
        lo_recon = model(ids).float()
        attn.q_proj.weight.copy_(Wq)
        attn.k_proj.weight.copy_(Wk)
        s_comp = comp_scores(x, fac, Qrot, Krot, keep)
        causal = attn.bias[0, 0, :T, :T].bool()
        for name, s in [("recon", s_recon), ("orig", s_orig)]:
            d = (s_comp - s)[..., causal]
            res[f"score_maxabs_diff_vs_{name}"] = d.abs().max().item()
            res[f"score_rms_diff_vs_{name}"] = d.pow(2).mean().sqrt().item()
        res["score_rms"] = s_orig[..., causal].pow(2).mean().sqrt().item()
        res["score_maxabs"] = s_orig[..., causal].abs().max().item()
        # full-model outputs
        lo = model(ids).float()
        attn.forward = patched_attn(attn, s_comp)
        lc = model(ids).float()
        for name, l2 in [("recon", lo_recon), ("comp", lc)]:
            lp_o, lp_2 = lo.log_softmax(-1), l2.log_softmax(-1)
            res[f"kl_orig_vs_{name}"] = (lp_o.exp() * (lp_o - lp_2)).sum(-1).mean().item()
            res[f"logit_maxabs_diff_vs_{name}"] = (lo - l2).abs().max().item()
        lp_r, lp_c = lo_recon.log_softmax(-1), lc.log_softmax(-1)
        res["kl_recon_vs_comp"] = (lp_r.exp() * (lp_r - lp_c)).sum(-1).mean().item()
        tgt = torch.tensor(rows[:, 1:T + 1], device="cuda")
        res["nll_orig"] = -lo.log_softmax(-1).gather(-1, tgt[..., None]).mean().item()
        res["nll_comp"] = -lc.log_softmax(-1).gather(-1, tgt[..., None]).mean().item()
    res["n_rows"] = n_rows
    for k_, v_ in res.items():
        print(f"{k_:32s} {v_:.6g}")
    return res


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def strengths():
    """The two (768, 768) pair-strength matrices (logits at typical activation)."""
    import numpy as np
    import torch
    model, fac, Qrot, Krot = setup(torch.float32)
    typ = np.load("/typical_act_F.npz")
    tq = torch.tensor(typ["h.0.attn.q_proj|typical"], dtype=torch.float32, device="cuda")
    tk = torch.tensor(typ["h.0.attn.k_proj|typical"], dtype=torch.float32, device="cuda")
    tot, hd, ph = strength_matrices(fac, Qrot, tq, tk)
    return {"total": tot.cpu().numpy(), "head": hd.cpu().numpy(),
            "perhead": ph.cpu().numpy()}


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def sweep_one(strength: str, thr: float, alive_only: bool = False,
              n_rows: int = N_ROWS, batch: int = 4):
    """alive_only: restrict EVERY variant to alive x alive pairs first (all
    pairs touching a dead component dropped regardless of threshold; kept
    counts are then out of the alive pairs / slots)."""
    import numpy as np
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    model, fac, Qrot, Krot = setup(torch.float32)
    typ = np.load("/typical_act_F.npz")
    tq = torch.tensor(typ["h.0.attn.q_proj|typical"], dtype=torch.float32, device="cuda")
    tk = torch.tensor(typ["h.0.attn.k_proj|typical"], dtype=torch.float32, device="cuda")
    tot, hd, ph = strength_matrices(fac, Qrot, tq, tk)
    # alive = sample mean CI > 1e-6 (coci_F.npz); alive_pair = both comps alive
    cc = np.load("/data/coci_F.npz")
    aq_ = torch.tensor(cc["h.0.attn.q_proj|mean"] > 1e-6, device="cuda")
    ak_ = torch.tensor(cc["h.0.attn.k_proj|mean"] > 1e-6, device="cuda")
    alive_pair = aq_[:, None] & ak_[None, :]
    if strength in ("total", "head"):
        m = tot if strength == "total" else hd
        keep = (m >= thr).float()      # thr = 0 keeps everything
    elif strength == "perhead":        # per-head decision: (6, Cq, Ck) mask
        keep = (ph >= thr).float()
    elif strength.startswith("head") and strength[4:].isdigit():
        # single-head sweep: threshold ONLY head h, all other heads untouched
        h = int(strength[4:])
        keep = torch.ones_like(ph)
        keep[h] = (ph[h] >= thr).float()
    elif strength == "alive":          # control: alive x alive pairs only
        keep = alive_pair.float()
    elif strength == "total_keepdead": # control: threshold alive pairs only,
        keep = (~alive_pair | (tot >= thr)).float()  # every dead pair kept
    else:
        raise ValueError(strength)
    if alive_only and strength.startswith("head") and strength[4:].isdigit():
        # single-head sweep: alive restriction applies to the swept head ONLY,
        # the other five heads stay exact (fixed 2026-09-21; the first alive-only
        # single-head run restricted all six heads -- superseded)
        keep[int(strength[4:])] *= alive_pair.float()
        n_slots = int(alive_pair.sum().item())
    elif alive_only:
        keep = keep * alive_pair.float()
        n_slots = int(alive_pair.sum().item())
    else:
        n_slots = keep[0].numel() if keep.dim() == 3 else keep.numel()
    rows = np.load("/data/pile_rows.npy")[:n_rows]
    res = run_rows(model, fac, Qrot, Krot, keep, rows, batch)
    # n_kept / n_pairs count (pair, head) slots for the per-head variant, and
    # only the swept head's pairs for the single-head sweeps
    if strength.startswith("head") and strength[4:].isdigit():
        n_kept, n_pairs = int(keep[int(strength[4:])].sum().item()), n_slots
    elif keep.dim() == 3:
        n_kept, n_pairs = int(keep.sum().item()), N_HEAD * n_slots
    else:
        n_kept, n_pairs = int(keep.sum().item()), n_slots
    res.update(strength=strength, thr=thr, n_kept=n_kept, n_pairs=n_pairs,
               alive_only=alive_only)
    print(f"{strength} thr {thr:g}: kept {res['n_kept']}/{res['n_pairs']} "
          f"KL {res['kl'].mean():.5f} nll {res['nll_orig'].mean():.4f} -> "
          f"{res['nll_comp'].mean():.4f} agree {res['agree'].mean():.4f}")
    return res


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def ci_masked(n_rows: int = N_ROWS, batch: int = 4):
    """CI-masked reference: a_c -> a_c * CI_c(token) at the two L0 q/k sites
    (F's own per-token CI from ci_dump_modal.py, /data/qk_ci_L0_F.npz), all
    pairs kept, nothing else in the model changed.  Two variants: continuous
    CI (the library's masked forward) and binarized CI > 0.1."""
    import numpy as np
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    model, fac, Qrot, Krot = setup(torch.float32)
    z = np.load("/data/qk_ci_L0_F.npz")
    ci_q, ci_k = z["q"][:n_rows], z["k"][:n_rows]
    rows = np.load("/data/pile_rows.npy")[:n_rows]
    keep = torch.ones(768, 768, device="cuda")
    out = {}
    for name, cq, ck in [("ci", ci_q, ci_k),
                         ("ci_bin", (ci_q > 0.1).astype(np.float16),
                          (ci_k > 0.1).astype(np.float16))]:
        res = run_rows(model, fac, Qrot, Krot, keep, rows, batch, ci=(cq, ck))
        print(f"{name}: KL {res['kl'].mean():.5f} nll {res['nll_orig'].mean():.4f}"
              f" -> {res['nll_comp'].mean():.4f} agree {res['agree'].mean():.4f}")
        out.update({f"{name}|{k}": v for k, v in res.items()})
    out["mean_ci_q"] = float(ci_q.astype(np.float32).mean())
    out["mean_ci_k"] = float(ci_k.astype(np.float32).mean())
    out["l0_q"] = float((ci_q > 0.1).sum(-1).mean())
    out["l0_k"] = float((ci_k > 0.1).sum(-1).mean())
    return out


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600)
def ci_masked_head(h: int, n_rows: int = N_ROWS, batch: int = 4):
    """CI-masked reference for ONE head: head h's scores use a_c * CI_c, the
    other five heads the exact component scores (user request 2026-09-21)."""
    import numpy as np
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    model, fac, Qrot, Krot = setup(torch.float32)
    z = np.load("/data/qk_ci_L0_F.npz")
    ci = (z["q"][:n_rows], z["k"][:n_rows])
    rows = np.load("/data/pile_rows.npy")[:n_rows]
    keep = torch.ones(768, 768, device="cuda")
    res = run_rows(model, fac, Qrot, Krot, keep, rows, batch, ci=ci, ci_head=h)
    print(f"head {h} CI-masked: KL {res['kl'].mean():.5f} "
          f"agree {res['agree'].mean():.4f}")
    return {f"head{h}|{k}": v for k, v in res.items()}


@app.local_entrypoint()
def main(mode: str = "verify", thresholds: str = "", out_name: str = "sweep",
         strengths_list: str = ",".join(STRENGTHS), alive_only: bool = False):
    """thresholds: optional comma list overriding THRESHOLDS; out_name: npz stem
    (a supplementary run writes e.g. cache/sweep_fine.npz; plot.py merges all
    cache/sweep*.npz); strengths_list: comma list of strength variants (total,
    head, perhead, head0..head5 [single-head sweeps], alive [control, thr
    ignored], total_keepdead [control])."""
    import numpy as np
    out = HERE / "cache"
    thr_list = ([float(t) for t in thresholds.split(",")] if thresholds
                else THRESHOLDS)
    if mode == "verify":
        res = verify.remote()
        np.savez(out / "verify.npz", **res)
        print("saved", out / "verify.npz")
    elif mode == "ci-masked":
        res = ci_masked.remote()
        np.savez_compressed(out / "ci_masked.npz", **res)
        print("saved", out / "ci_masked.npz",
              {k: v for k, v in res.items() if not hasattr(v, "shape")})
    elif mode == "ci-masked-heads":
        pack = {}
        for r in ci_masked_head.map(range(N_HEAD)):
            pack.update(r)
        np.savez_compressed(out / "ci_masked_heads.npz", **pack)
        print("saved", out / "ci_masked_heads.npz")
    elif mode == "sweep":
        jobs = [(s, t, alive_only) for s in strengths_list.split(",")
                for t in thr_list]
        st_call = strengths.spawn()
        results = list(sweep_one.starmap(jobs))
        st = st_call.get()
        np.savez(out / "strength.npz", **st)
        pack = {}
        for r in results:
            key = f"{r['strength']}|{r['thr']:g}"
            for k in ["kl", "nll_orig", "nll_comp", "agree"]:
                pack[f"{key}|{k}"] = r[k]
            pack[f"{key}|n_kept"] = np.array(r["n_kept"])
        pack["thresholds"] = np.array(thr_list)
        pack["n_pairs"] = np.array(results[0]["n_pairs"])
        pack["alive_only"] = np.array(alive_only)
        np.savez_compressed(out / f"{out_name}.npz", **pack)
        print("saved", out / f"{out_name}.npz", "and strength.npz")
    else:
        raise SystemExit(f"unknown mode {mode}")
