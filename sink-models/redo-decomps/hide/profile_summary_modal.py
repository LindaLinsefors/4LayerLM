"""Summarize a jax.profiler trace written by `train_J_modal.py --profile N` (CPU container).

Finds <run_dir>/profile/**/*.xplane.pb on the volume, converts it with xprof to per-HLO-op
statistics, and prints the ops with the most total device time -- to locate fixed per-step
overheads. Also saves the raw tool outputs next to the trace for local inspection.

  modal run sink-models/redo-decomps/hide/profile_summary_modal.py --run-id p-47de000e
"""

import modal

app = modal.App("profile-summary")
vol = modal.Volume.from_name("vpd-4layer")
image = modal.Image.debian_slim(python_version="3.12").pip_install("xprof", "pandas")


@app.function(image=image, volumes={"/data": vol}, cpu=8, memory=65536, timeout=3600)
def summarize(run_id: str, top: int = 40) -> str:
    import glob
    import io
    import json

    import pandas as pd
    from xprof.convert import raw_to_tool_data as rtd

    paths = sorted(glob.glob(f"/data/sink-models/runs/{run_id}/profile/**/*.xplane.pb", recursive=True))
    assert paths, f"no xplane.pb under runs/{run_id}/profile"
    out = [f"traces: {paths}"]
    for tool in ["hlo_stats", "framework_op_stats"]:
        try:
            data, _ = rtd.xspace_to_tool_data(paths, tool, {})
        except Exception as e:  # noqa: BLE001
            out.append(f"{tool}: failed {type(e).__name__}: {e}")
            continue
        raw = data if isinstance(data, str) else data.decode()
        with open(f"/data/sink-models/runs/{run_id}/profile/{tool}.json", "w") as f:
            f.write(raw)
        try:
            j = json.loads(raw)
            # Google DataTable JSON: {"cols":[{"id","label"}...], "rows":[{"c":[{"v":..}]}]}
            tables = j if isinstance(j, list) else [j]
            for t in tables:
                if "cols" not in t:
                    continue
                cols = [c.get("label") or c.get("id") for c in t["cols"]]
                rows = [[cell.get("v") if cell else None for cell in r["c"]] for r in t["rows"]]
                df = pd.DataFrame(rows, columns=cols)
                tcol = next((c for c in cols if c and "total" in c.lower() and "time" in c.lower()
                             and "self" in c.lower()), None) or next(
                    (c for c in cols if c and "total" in c.lower() and "time" in c.lower()), None)
                out.append(f"\n== {tool}: {len(df)} rows; columns {cols}")
                if tcol:
                    df[tcol] = pd.to_numeric(df[tcol], errors="coerce")
                    out.append(f"sum {tcol} = {df[tcol].sum():.0f}")
                    df = df.sort_values(tcol, ascending=False)
                buf = io.StringIO()
                df.head(top).to_string(buf, max_colwidth=90)
                out.append(buf.getvalue())
        except Exception as e:  # noqa: BLE001
            out.append(f"{tool}: parse failed {type(e).__name__}: {e}; first 500 chars: {raw[:500]}")
    vol.commit()
    return "\n".join(out)


@app.function(image=image, volumes={"/data": vol}, cpu=8, memory=65536, timeout=3600)
def timeline(run_id: str, top: int = 40, pattern: str = "") -> str:
    """Aggregate the trace-viewer events (incl. memcpy / NCCL / host callbacks, which the
    op tables omit) by lane and event name: what fills the idle gaps between kernels."""
    import collections
    import glob
    import json

    from xprof.convert import raw_to_tool_data as rtd

    paths = sorted(glob.glob(f"/data/sink-models/runs/{run_id}/profile/**/*.xplane.pb", recursive=True))
    data, _ = rtd.xspace_to_tool_data(paths, "trace_viewer", {})
    raw = data if isinstance(data, (str, bytes)) else json.dumps(data)
    j = json.loads(raw)
    events = j["traceEvents"] if isinstance(j, dict) else j
    names = {}  # (pid, tid) -> lane name
    for e in events:
        if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
            key = (e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)
            names[key] = e["args"]["name"]
    per = collections.defaultdict(lambda: [0.0, 0])
    span = collections.defaultdict(lambda: [float("inf"), 0.0])
    for e in events:
        if e.get("ph") != "X":
            continue
        pid, tid = e.get("pid"), e.get("tid")
        lane = f"{names.get((pid, None), pid)} | {names.get((pid, tid), tid)}"
        nm = e.get("name", "")
        nm = nm if len(nm) < 70 else nm[:67] + "..."
        per[(lane, nm)][0] += e.get("dur", 0)
        per[(lane, nm)][1] += 1
        s0, s1 = span[lane]
        span[lane] = [min(s0, e["ts"]), max(s1, e["ts"] + e.get("dur", 0))]
    out = [f"{len(events)} events; lanes (span us):"]
    busy = collections.defaultdict(float)
    for (lane, nm), (d, n) in per.items():
        busy[lane] += d
    for lane in sorted(span):
        out.append(f"  {lane[:90]:90s} span {span[lane][1] - span[lane][0]:12.0f}  sum-dur {busy[lane]:12.0f}")
    if pattern:  # only events whose name matches, on GPU:0 and host lanes, by count
        import re

        rx = re.compile(pattern, re.I)
        hits = [(k, v) for k, v in per.items()
                if rx.search(k[1]) and ("GPU:0" in k[0] or "host" in k[0])]
        out = [f"events matching {pattern!r} (GPU:0 + host lanes):"]
        for (lane, nm), (d, n) in sorted(hits, key=lambda kv: -kv[1][1])[:top]:
            out.append(f"n={n:7d}  {d:12.0f} us  {lane[:55]:55s}  {nm}")
        return "\n".join(out)
    out.append("\ntop (lane, event) by total duration:")
    for (lane, nm), (d, n) in sorted(per.items(), key=lambda kv: -kv[1][0])[:top]:
        out.append(f"{d:12.0f} us  n={n:6d}  {lane[:60]:60s}  {nm}")
    return "\n".join(out)


@app.local_entrypoint()
def main(run_id: str = "p-47de000e", top: int = 40, what: str = "summary", pattern: str = "") -> None:
    if what == "timeline":
        print(timeline.remote(run_id, top, pattern))
    else:
        print(summarize.remote(run_id, top))
