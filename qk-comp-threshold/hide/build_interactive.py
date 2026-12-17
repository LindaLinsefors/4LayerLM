"""Interactive version of kl_per_head.png -> qk-comp-threshold/kl_per_head_interactive.html

One plotly figure (plotly.js inlined, self-contained): KL(original || one head
thresholded) for each layer-0 head, the other five heads exact.  Controls
(button rows at the top):
  x quantity : threshold θ  |  fraction of that head's pairs kept
  x scale    : linear | log        y scale : linear | log
  dataset    : alive x alive pairs only  |  all 768x768 pairs
Default view (user request): x log, y log, alive only.
All data points are included (the θ = 0 / no-pairs points fall off a log axis
by construction).  Horizontal lines: per-head CI-masked KL (head h uses
a_c * CI_c, other heads exact; head colors) and the all-heads CI-masked KL
(magenta).  Dashed gray: all six heads thresholded at once (perhead).
Heads are switched on/off by clicking their legend entries (each entry toggles
that head's curve AND its CI-masked line; double-click isolates one head).
Zoom/pan are plotly's own.  Local, seconds; run with PYTHONUTF8=1.
"""
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
HCOL = ["#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#bddf26"]


def load(glob):
    data, n_pairs = {}, {}
    for f in sorted((HERE / "cache").glob(glob)):
        z = np.load(f)
        data.update({k: z[k] for k in z.files if "|" in k})
        for k in z.files:
            if "|" in k:
                n_pairs[k.split("|")[0]] = int(z["n_pairs"])
    if n_pairs.get("perhead") == n_pairs.get("total"):
        n_pairs["perhead"] *= 6
    return data, n_pairs


def series(data, n_pairs, s, thr0=None):
    thr = np.array(sorted({float(k.split("|")[1]) for k in data
                           if k.split("|")[0] == s}))
    kl = np.array([data[f"{s}|{t:g}|kl"].mean() for t in thr])
    kept = np.array([int(data[f"{s}|{t:g}|n_kept"]) for t in thr]) / n_pairs[s]
    agree = np.array([data[f"{s}|{t:g}|agree"].mean() for t in thr])
    if thr0 is not None and thr[0] > 0:   # prepend the untouched θ = 0 point
        thr, kl = np.r_[0.0, thr], np.r_[thr0, kl]
        kept, agree = np.r_[1.0, kept], np.r_[data["total|0|agree"].mean(), agree]
    return thr, kl, kept, agree


sets = {"all": load("sweep*.npz"), "alive": load("asweep*.npz")}
ci_all = float(np.load(HERE / "cache/ci_masked.npz")["ci|kl"].mean())
zh = np.load(HERE / "cache/ci_masked_heads.npz")
ci_head = [float(zh[f"head{h}|kl"].mean()) for h in range(6)]

traces, xthr, xkept = [], [], []
for ds, (data, n_pairs) in sets.items():
    vis = ds == "alive"          # default view: alive only, log/log
    thr0 = data["total|0|kl"].mean()
    for h in range(6):
        thr, kl, kept, agree = series(data, n_pairs, f"head{h}", thr0)
        traces.append(go.Scatter(
            x=thr, y=kl, mode="lines+markers", name=f"head {h}",
            line=dict(color=HCOL[h]), marker=dict(size=7), visible=vis,
            legendgroup=f"head{h}", showlegend=False,   # legend entry = CI line
            customdata=np.c_[thr, kept, agree],
            hovertemplate=(f"head {h}<br>θ = %{{customdata[0]:g}}<br>kept "
                           "%{customdata[1]:.3%}<br>KL %{y:.4f}<br>top-1 agree "
                           "%{customdata[2]:.3f}<extra></extra>")))
        xthr.append(thr); xkept.append(kept)
    thr, kl, kept, agree = series(data, n_pairs, "perhead")
    traces.append(go.Scatter(
        x=thr, y=kl, mode="lines", name="all six heads at once (perhead)",
        line=dict(color="gray", dash="dash"), legendgroup="perhead",
        visible="legendonly" if vis else False,   # off by default; legend turns it on
        customdata=np.c_[thr, kept, agree],
        hovertemplate=("all heads (perhead)<br>θ = %{customdata[0]:g}<br>kept "
                       "%{customdata[1]:.3%}<br>KL %{y:.4f}<extra></extra>")))
    xthr.append(thr); xkept.append(kept)

n_per = 7
# CI-masked reference lines as 2-point traces (so the legend can toggle them
# together with the head's curve); x spans generously for both x quantities
LX = {"thr": np.array([6e-5, 21.0]), "kept": np.array([1e-6, 1.02])}  # ~data range
for h in range(6):
    traces.append(go.Scatter(
        x=LX["thr"], y=[ci_head[h]] * 2, mode="lines", name=f"head {h}",
        line=dict(color=HCOL[h], dash="dashdot", width=1.3), legendgroup=f"head{h}",
        hovertemplate=(f"head {h} CI-masked (a_c·CI_c in this head only, others "
                       f"exact): KL {ci_head[h]:.4f}<extra></extra>")))
    xthr.append(LX["thr"]); xkept.append(LX["kept"])
traces.append(go.Scatter(
    x=LX["thr"], y=[ci_all] * 2, mode="lines",
    name=f"all heads CI-masked: {ci_all:.3f}",
    line=dict(color="#c21fa0", dash="dashdot", width=1.5), legendgroup="ciall",
    visible="legendonly",                          # off by default; legend turns it on
    hovertemplate=(f"all six heads CI-masked (a_c·CI_c at L0 q/k, all pairs): "
                   f"KL {ci_all:.4f}<extra></extra>")))
xthr.append(LX["thr"]); xkept.append(LX["kept"])
# (no annotations: plotly wants log10 values for annotation y on a log axis,
#  which would break the y-scale toggle; the legend + hover carry the labels)

XL = {"thr": "threshold θ on this head's pair strength [logits]",
      "kept": "fraction of this head's pairs kept"}
btn = lambda label, method, args: dict(label=label, method=method, args=args)
menus = [
    dict(type="buttons", direction="right", x=0.0, y=1.155, xanchor="left",
         yanchor="top", showactive=True, buttons=[
             btn("x: threshold", "update", [{"x": xthr}, {"xaxis.title.text": XL["thr"]}]),
             btn("x: kept fraction", "update", [{"x": xkept}, {"xaxis.title.text": XL["kept"]}])]),
    dict(type="buttons", direction="right", x=0.5, y=1.155, xanchor="left",
         yanchor="top", showactive=True, buttons=[
             btn("x log", "relayout", [{"xaxis.type": "log", "xaxis.autorange": True}]),
             btn("x linear", "relayout", [{"xaxis.type": "linear", "xaxis.autorange": True}])]),
    dict(type="buttons", direction="right", x=0.0, y=1.085, xanchor="left",
         yanchor="top", showactive=True, buttons=[
             btn("y log", "relayout", [{"yaxis.type": "log", "yaxis.autorange": True}]),
             btn("y linear", "relayout", [{"yaxis.type": "linear", "yaxis.autorange": True}])]),
    dict(type="buttons", direction="right", x=0.5, y=1.085, xanchor="left",
         yanchor="top", showactive=True, buttons=[
             btn("alive only", "restyle",
                 [{"visible": [False] * n_per + [True] * 6 + ["legendonly"]},
                  list(range(2 * n_per))]),
             btn("all components", "restyle",
                 [{"visible": [True] * 6 + ["legendonly"] + [False] * n_per},
                  list(range(2 * n_per))])]),
]

fig = go.Figure(traces)
fig.update_layout(
    title=dict(text="Thresholding ONE layer-0 head's component-pair interactions, "
               "other five heads exact — decomposition F, sink seed 45, 204,800 Pile "
               "tokens<br><sup>hover for θ / kept fraction / KL / top-1 agreement; "
               "dash-dot lines = CI-masked references; legend click toggles a head (the all-heads lines start hidden); "
               "θ = 0 and no-pairs points vanish on a log axis; the dataset buttons "
               "re-show all heads</sup>", x=0.0, y=0.985, yanchor="top"),
    xaxis=dict(title=XL["thr"], type="log", showgrid=True),
    yaxis=dict(title="KL(original || modified)  [nats / token]", type="log",
               showgrid=True),
    updatemenus=menus,
    legend=dict(x=1.01, y=1.0, groupclick="togglegroup",
                title=dict(text="click to hide/show a head<br>(curve + its CI line)")),
    template="plotly_white",
    margin=dict(t=230, r=260), height=800, hovermode="closest")
out = OUT / "kl_per_head_interactive.html"
fig.write_html(out, include_plotlyjs=True, full_html=True)
print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")
