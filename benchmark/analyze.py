"""Aggregate benchmark runs into tables and figures.

Reads  results/benchmark/raw/*.json|csv  (written by run_benchmark.py)
Writes results/benchmark/summary_table.csv, summary.json, agreement.csv
       results/figures/bench_*.png|pdf and results/figures/figures.json

    python -m benchmark.analyze
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "benchmark" / "raw"
OUT = ROOT / "results" / "benchmark"
FIG = ROOT / "results" / "figures"
PROFILES = ["none", "lan", "broadband", "lte", "constrained"]
MODES = ["edge", "cloud-features", "cloud-frames"]
FPS_CAMERA = 15.0


NUMERIC = ["frames", "wall_s", "fps", "lat_mean", "lat_p50", "lat_p95", "lat_p99", "lat_std",
           "cpu_pct_of_quota", "cpu_cores_used", "rss_mb_mean", "rss_mb_max", "bytes_up_per_frame",
           "bytes_down_per_frame", "cloud_cpu_pct", "cpu_quota_cores", "frame_read_ms_mean"]


def load_runs() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(RAW.glob("*.json"))]
    if not rows:
        raise SystemExit(f"no runs in {RAW}")
    d = pd.DataFrame(rows)
    d["run_device"] = d["device"]
    d["rep"] = d.device.str.extract(r"-r(\d+)$")[0].fillna(0).astype(int)
    d["device"] = d.device.str.replace(r"-r\d+$", "", regex=True)
    return d


def load() -> pd.DataFrame:
    """One row per (device, mode, profile): medians over repetitions (+ range of p50)."""
    d = load_runs()
    out = []
    for (dev, mode, prof), g in d.groupby(["device", "mode", "profile"]):
        row = {"device": dev, "mode": mode, "profile": prof, "reps": len(g),
               "machine": g.machine.iloc[0],
               "lat_p50_min": g.lat_p50.min(), "lat_p50_max": g.lat_p50.max()}
        for c in NUMERIC:
            if c in g:
                row[c] = float(pd.to_numeric(g[c], errors="coerce").median())
        keys = set().union(*[set(b) for b in g.breakdown])
        row["breakdown"] = {k: float(np.mean([b.get(k, 0.0) for b in g.breakdown])) for k in keys}
        out.append(row)
    return pd.DataFrame(out)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({
        "Device": df.device, "Path": df["mode"].map(ps.MODE_LABEL),
        "Network": df.profile.map(ps.PROFILE_LABEL),
        "p50 latency (ms)": df.lat_p50, "p95 latency (ms)": df.lat_p95, "FPS": df.fps,
        "Device CPU (cores)": df.cpu_cores_used, "Device RAM (MB)": df.rss_mb_mean,
        "Uplink (KB/frame)": df.bytes_up_per_frame / 1024,
        "Uplink (MB/h @15fps)": df.bytes_up_per_frame * FPS_CAMERA * 3600 / 2**20,
    })
    order = {m: i for i, m in enumerate(MODES)}
    porder = {p: i for i, p in enumerate(PROFILES)}
    t["_o"] = df["mode"].map(order) * 10 + df.profile.map(porder)
    return t.sort_values(["Device", "_o"]).drop(columns="_o").reset_index(drop=True)


def agreement(device: str) -> pd.DataFrame:
    """Per-frame agreement of predicted state / fatigue between edge and each cloud run
    (compared within the same repetition), averaged over repetitions."""
    rows = []
    for ref in sorted(RAW.glob(f"{device}*__edge__none.csv")):
        run_dev = ref.name.split("__")[0]
        if run_dev != device and not re.fullmatch(rf"{re.escape(device)}-r\d+", run_dev):
            continue
        e = pd.read_csv(ref)
        for p in sorted(RAW.glob(f"{run_dev}__cloud-*__*.csv")):
            if p.name.endswith("__resources.csv"):
                continue
            c = pd.read_csv(p)
            n = min(len(c), len(e))
            f_e, f_c = e.fatigue[:n], c.fatigue[:n]
            m = f_e.notna() & f_c.notna()
            _, mode, prof = p.stem.split("__")
            rows.append({"mode": mode, "profile": prof,
                         "state_agreement": float((e.state[:n] == c.state[:n]).mean()),
                         "fatigue_mae": float((f_e[m] - f_c[m]).abs().mean()) if m.any() else np.nan})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby(["mode", "profile"], as_index=False).mean(numeric_only=True)


def arch_parity(ref_dev: str = "pi4sim", arm_dev: str = "pi4-arm64") -> dict:
    """Compare aarch64 (QEMU) and x86 edge runs frame by frame on the same frames."""
    a = next(iter(sorted(RAW.glob(f"{ref_dev}-r*__edge__none.csv"))), RAW / f"{ref_dev}__edge__none.csv")
    b = RAW / f"{arm_dev}__edge__none.csv"
    if not (a.exists() and b.exists()):
        return {}
    x, y = pd.read_csv(a), pd.read_csv(b)
    n = min(len(x), len(y))
    m = x.fatigue[:n].notna() & y.fatigue[:n].notna()
    return {"frames": int(n), "state_agreement": float((x.state[:n] == y.state[:n]).mean()),
            "fatigue_mae": float((x.fatigue[:n][m] - y.fatigue[:n][m]).abs().mean()) if m.any() else None,
            "fatigue_max_abs_diff": float((x.fatigue[:n][m] - y.fatigue[:n][m]).abs().max()) if m.any() else None}


def fig_latency(df, device, path):
    import matplotlib.pyplot as plt

    d = df[df.device == device]
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    x = np.arange(len(PROFILES))
    w = 0.36
    for k, mode in enumerate(["cloud-features", "cloud-frames"]):
        s = d[d["mode"] == mode].set_index("profile").reindex(PROFILES)
        pos = x + (k - 0.5) * w
        ax.bar(pos, s.lat_p50, w * 0.92, color=ps.MODE_COLOR[mode], label=ps.MODE_LABEL[mode])
        ax.errorbar(pos, s.lat_p50, yerr=[np.zeros(len(s)), s.lat_p95 - s.lat_p50], fmt="none",
                    ecolor=ps.MUTED, elinewidth=0.8, capsize=2)
    e = d[d["mode"] == "edge"]
    if len(e):
        ax.axhline(e.lat_p50.iloc[0], color=ps.MODE_COLOR["edge"], lw=2, ls="--",
                   label=f"Edge, on-device ({e.lat_p50.iloc[0]:.0f} ms, any link)")
    ax.set_xticks(x, [ps.PROFILE_LABEL[p] for p in PROFILES], rotation=15)
    ax.set_ylabel("End-to-end latency per frame (ms)\nbar = median, whisker = p95")
    ax.legend(loc="upper left")
    ps.save(fig, path)


def fig_breakdown(df, device, path):
    import matplotlib.pyplot as plt

    parts = [("face_ms", "Face landmarks"), ("pose_ms", "Pose landmarks"),
             ("features_ms", "Features"), ("encode_ms", "JPEG encode"),
             ("network_ms", "Network"), ("server_ms", "Cloud server"),
             ("classify_ms", "Classifier"), ("decide_ms", "Window + rules")]
    cases = [("edge", "none"), ("cloud-features", "lte"), ("cloud-frames", "lte"),
             ("cloud-frames", "lan")]
    d = df[df.device == device].set_index(["mode", "profile"])
    cases = [c for c in cases if c in d.index]
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    colors = ps.SERIES
    for i, case in enumerate(cases):
        bd = d.loc[case, "breakdown"]
        left = 0.0
        for j, (k, name) in enumerate(parts):
            v = bd.get(k, 0.0) or 0.0
            if v <= 0.05:
                continue
            ax.barh(i, v, left=left, color=colors[j % len(colors)], edgecolor="white",
                    linewidth=1, label=name)
            left += v
    ax.set_yticks(range(len(cases)),
                  [f"{ps.MODE_LABEL[m]}\n({ps.PROFILE_LABEL[p]})" for m, p in cases])
    ax.invert_yaxis()
    ax.set_xlabel("Mean time per frame (ms)")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), ncol=3, loc="upper center",
              bbox_to_anchor=(0.45, -0.32), fontsize=6.5)
    ax.grid(axis="y", visible=False)
    ps.save(fig, path)


def fig_bandwidth(df, device, path):
    import matplotlib.pyplot as plt

    d = df[(df.device == device)]
    vals = []
    for mode in MODES:
        s = d[d["mode"] == mode]
        vals.append(float(s.bytes_up_per_frame.mean()) * FPS_CAMERA * 3600 / 2**20 if len(s) else 0)
    fig, ax = plt.subplots(figsize=(3.45, 1.4))
    y = np.arange(len(MODES))
    ax.barh(y, vals, color=[ps.MODE_COLOR[m] for m in MODES], height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.01, yi, "0 MB/h (nothing leaves the device)" if v == 0
                else f"{v:,.1f} MB/h", va="center", fontsize=7, color=ps.TEXT)
    ax.set_yticks(y, [ps.MODE_LABEL[m] for m in MODES])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.35 if max(vals) else 1)
    ax.set_xlabel("Uplink data volume at 15 fps (MB per hour)")
    ax.grid(axis="y", visible=False)
    ps.save(fig, path)


def fig_resources(df, device, path):
    import matplotlib.pyplot as plt

    d = df[(df.device == device) & (df.profile.isin(["none", "lte"]))]
    d = d[~((d["mode"] != "edge") & (d.profile == "none"))]
    d = d.set_index("mode").reindex(MODES)
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.6))
    for ax, col, lab in [(axes[0], "cpu_cores_used", "Device CPU (cores)"),
                         (axes[1], "rss_mb_mean", "Device RAM (MB)")]:
        ax.bar(range(len(MODES)), d[col], color=[ps.MODE_COLOR[m] for m in MODES], width=0.65)
        ax.set_xticks(range(len(MODES)), ["Edge", "Cloud·\nfeat.", "Cloud·\nframes"])
        ax.set_title(lab, fontsize=8)
        ax.grid(axis="x", visible=False)
    ps.save(fig, path)


SENS_LABEL = {"pi4sim-low": "0.27 core (slow Pi est.)", "pi4sim-mid": "0.29 core (Pi 4 est.)",
              "pi4sim-high": "0.31 core (fast Pi est.)", "host-1core": "1.00 core (host, unscaled)"}


def sensitivity() -> pd.DataFrame:
    """Repeated, interleaved edge runs at different CPU quotas -> median and range."""
    files = sorted((OUT / "sensitivity").glob("*.json"))
    if not files:
        return pd.DataFrame()
    d = pd.DataFrame([json.loads(p.read_text()) for p in files])
    d["config"] = d.device.str.replace(r"-r\d+$", "", regex=True)
    g = d.groupby("config").agg(quota=("cpu_quota_cores", "first"), reps=("lat_p50", "size"),
                                p50_median=("lat_p50", "median"), p50_min=("lat_p50", "min"),
                                p50_max=("lat_p50", "max"), fps_median=("fps", "median"),
                                cores_used=("cpu_cores_used", "median"))
    return g.sort_values("quota")


def fig_sensitivity(sens: pd.DataFrame, path) -> bool:
    import matplotlib.pyplot as plt

    if sens.empty:
        return False
    fig, ax = plt.subplots(figsize=(3.45, 1.55))
    y = np.arange(len(sens))
    ax.barh(y, sens.p50_median, color=ps.MODE_COLOR["edge"], height=0.6)
    ax.errorbar(sens.p50_median, y, xerr=[sens.p50_median - sens.p50_min, sens.p50_max - sens.p50_median],
                fmt="none", ecolor=ps.MUTED, elinewidth=0.8, capsize=2)
    for yi, (v, f) in enumerate(zip(sens.p50_median, sens.fps_median)):
        ax.text(sens.p50_max.iloc[yi] + sens.p50_max.max() * 0.04, yi, f"{v:.0f} ms · {f:.1f} fps",
                va="center", fontsize=6.8)
    ax.set_yticks(y, [SENS_LABEL.get(c, c) for c in sens.index])
    ax.set_xlim(0, sens.p50_max.max() * 1.55)
    ax.set_xlabel("Edge median latency per frame (ms); bar = median of runs, whisker = range")
    ax.grid(axis="y", visible=False)
    ps.save(fig, path)
    return True


def main() -> None:
    ps.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    runs.drop(columns=["breakdown"]).round(3).to_csv(OUT / "all_runs.csv", index=False)
    df = load()
    st = summary_table(df)
    st.round(2).to_csv(OUT / "summary_table.csv", index=False)
    df.to_json(OUT / "summary.json", orient="records", indent=1)
    main_dev = "pi4sim" if "pi4sim" in set(df.device) else df.device.iloc[0]
    ag = agreement(main_dev)
    if len(ag):
        ag.to_csv(OUT / "agreement.csv", index=False)
    par = arch_parity()
    if par:
        (OUT / "arm64_parity.json").write_text(json.dumps(par, indent=1))
        print("arm64 vs x86 parity:", par)
    figs = []
    fig_latency(df, main_dev, FIG / "bench_latency.png")
    figs.append({"file": "bench_latency.png", "caption": "End-to-end latency per frame vs network profile"})
    fig_breakdown(df, main_dev, FIG / "bench_breakdown.png")
    figs.append({"file": "bench_breakdown.png", "caption": "Where the time goes in each path"})
    fig_bandwidth(df, main_dev, FIG / "bench_bandwidth.png")
    figs.append({"file": "bench_bandwidth.png", "caption": "Uplink data volume per hour"})
    fig_resources(df, main_dev, FIG / "bench_resources.png")
    figs.append({"file": "bench_resources.png", "caption": "Device CPU and memory per path"})
    sens = sensitivity()
    if not sens.empty:
        sens.round(3).to_csv(OUT / "sensitivity.csv")
        print(sens.round(1).to_string())
    if fig_sensitivity(sens, FIG / "bench_sensitivity.png"):
        figs.append({"file": "bench_sensitivity.png", "caption": "Edge latency vs CPU quota (repeated runs)"})
    old = json.loads((FIG / "figures.json").read_text()) if (FIG / "figures.json").exists() else []
    keep = [f for f in old if not f["file"].startswith("bench_")]
    (FIG / "figures.json").write_text(json.dumps(figs + keep, indent=1))
    print(st.round(1).to_string(index=False))
    if len(ag):
        print(ag.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
