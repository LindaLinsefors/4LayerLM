"""Score the intruder-detection trials: cache/trials/answers_*.json (judge
output, {trial id: predicted intruder number}) against truth.json.

Per unit: intruder score = fraction of its trials answered correctly (paper
definition; chance = 1/5).  Reports mean score by measure x group (+ per
layer), bootstrap 95% CIs over units, and a paired vs unpaired difference
with a permutation p-value.  Writes cache/neuron_interp_scores.json and the
figure ci-clusters/neuron_interp_scores.png.

Usage: PYTHONUTF8=1 python ci-clusters/hide/score_trials.py
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TR = HERE / "cache" / "trials"
OUT_FIG = HERE.parent / "neuron_interp_scores.png"
MEASURES = ["neuron", "c_fc", "down"]
GROUPS = ["paired", "unpaired"]
COLORS = {"paired": "#0072B2", "unpaired": "#E69F00"}


def boot_ci(x, rng, n=4000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    m = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(n)]
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def perm_p(a, b, rng, n=10000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    allv = np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        rng.shuffle(allv)
        if abs(allv[:len(a)].mean() - allv[len(a):].mean()) >= abs(obs):
            cnt += 1
    return float(obs), (cnt + 1) / (n + 1)


def main():
    truth = json.loads((TR / "truth.json").read_text())
    answers = {}
    for f in sorted(TR.glob("answers_*.json")):
        answers.update(json.loads(f.read_text(encoding="utf-8")))
    print(f"{len(answers)} answers for {len(truth)} trials")
    per_unit = defaultdict(list)
    meta = {}
    for tid, t in truth.items():
        if tid not in answers:
            continue
        try:
            pred = int(answers[tid])
        except (TypeError, ValueError):
            continue
        per_unit[t["unit"]].append(pred == t["answer"])
        meta[t["unit"]] = t
    scores = {u: float(np.mean(v)) for u, v in per_unit.items()}
    rng = np.random.default_rng(0)
    res = {}
    lines = ["| measure | layer | paired: mean score (n) | unpaired: mean score (n) | diff | perm p |",
             "|---|---|---|---|---|---|"]
    for meas in MEASURES:
        for lay in ["all", 0, 1, 2, 3]:
            grp = {}
            for g in GROUPS:
                grp[g] = [s for u, s in scores.items() if meta[u]["measure"] == meas
                          and meta[u]["group"] == g and (lay == "all" or meta[u]["layer"] == lay)]
            if not grp["paired"] or not grp["unpaired"]:
                continue
            ci_p, ci_u = boot_ci(grp["paired"], rng), boot_ci(grp["unpaired"], rng)
            d, p = perm_p(grp["paired"], grp["unpaired"], rng)
            res[f"{meas}|{lay}"] = dict(paired=float(np.mean(grp["paired"])), paired_ci=ci_p,
                                        n_paired=len(grp["paired"]),
                                        unpaired=float(np.mean(grp["unpaired"])), unpaired_ci=ci_u,
                                        n_unpaired=len(grp["unpaired"]), diff=d, p=p)
            lines.append(f"| {meas} | {lay} | {np.mean(grp['paired']):.3f} [{ci_p[0]:.2f}, {ci_p[1]:.2f}] "
                         f"({len(grp['paired'])}) | {np.mean(grp['unpaired']):.3f} [{ci_u[0]:.2f}, "
                         f"{ci_u[1]:.2f}] ({len(grp['unpaired'])}) | {d:+.3f} | {p:.3f} |")
    print("\n".join(lines))
    (HERE / "cache" / "neuron_interp_scores.json").write_text(json.dumps(
        dict(table=lines, results=res, unit_scores={str(u): s for u, s in scores.items()},
             n_answers=len(answers), n_trials=len(truth)), indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, meas in zip(axes, MEASURES):
        for gi, g in enumerate(GROUPS):
            xs, ys, lo, hi = [], [], [], []
            for lay in [0, 1, 2, 3, "all"]:
                r = res.get(f"{meas}|{lay}")
                if r is None:
                    continue
                x = 4.4 if lay == "all" else lay
                xs.append(x + (gi - 0.5) * 0.22)
                ys.append(r[g])
                lo.append(r[g] - r[f"{g}_ci"][0])
                hi.append(r[f"{g}_ci"][1] - r[g])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=COLORS[g], capsize=3, label=g)
        ax.axhline(0.2, color="gray", ls="--", lw=0.8)
        ax.set_xticks([0, 1, 2, 3, 4.4], ["L0", "L1", "L2", "L3", "all"])
        ax.set_title({"neuron": "target neuron (activation)", "c_fc": "F c_fc component (CI)",
                      "down": "F down_proj component (CI)"}[meas], fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("intruder score (chance 0.2)")
    axes[0].legend(frameon=False)
    fig.suptitle("Intruder detection: neurons kept as F neuron-aligned pairs vs CI-matched unpaired neurons")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    print("wrote", OUT_FIG)


if __name__ == "__main__":
    main()
