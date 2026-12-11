"""Edge-vs-cloud benchmark (proposal Sec. 6, step 8). Runs *inside* the device container.

The same pre-cut frame sequence is replayed, frame by frame in a closed loop
(each frame is fully processed before the next is read, as on a single-camera
device), through the shared ``Inferencer`` in each mode. For cloud modes the
edge->cloud link is shaped with netem. Per-frame latency breakdowns, bytes on
the wire, predicted state, and sampled CPU/RAM of the device process are logged.

    docker compose exec edge python -m benchmark.run_benchmark \
        --modes edge,cloud-features,cloud-frames --profiles none,lan,broadband,lte,constrained
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil
import requests

from edgefocus.config import load_config
from edgefocus.engine import FocusEngine
from edgefocus.metrics import cpu_quota
from edgefocus.offload import Inferencer


class Sampler(threading.Thread):
    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.p = psutil.Process(os.getpid())
        self.interval, self.rows = interval, []
        self.stop_ev = threading.Event()
        self.p.cpu_percent(None)

    def run(self):
        t0 = time.monotonic()
        while not self.stop_ev.wait(self.interval):
            self.rows.append({"t": time.monotonic() - t0, "cpu_pct_host": self.p.cpu_percent(None),
                              "rss_mb": self.p.memory_info().rss / 2**20})


def apply_profile(profile: str, cloud_host: str) -> None:
    r = subprocess.run(["netem", profile, cloud_host], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip())
    if r.returncode != 0:
        raise SystemExit(f"netem failed for {profile}")


def cloud_health(url: str) -> dict:
    try:
        return requests.get(f"{url}/health", timeout=3).json()
    except requests.RequestException:
        return {}


def run_one(frames: list[Path], cfg: dict, mode: str, profile: str, device: str,
            fps: float, warmup: int, out_dir: Path) -> dict:
    """``frames`` are file paths: each frame is read just before it is processed
    (outside the timed region), so the replay buffer does not inflate the
    device's measured memory or approach the 4 GB limit."""
    eng = FocusEngine(cfg, with_vision=True)
    inf = Inferencer(cfg, engine=eng, mode=mode)
    for i in range(warmup):                      # warm caches/connections, not recorded
        inf.infer(cv2.imread(str(frames[i % len(frames)])), i / fps)
    inf.set_mode("edge" if mode != "edge" else "cloud-features")  # reset temporal state
    inf.set_mode(mode)
    eng.sm.recalibrate()
    samp = Sampler()
    samp.start()
    rows = []
    t_start = time.perf_counter()
    cloud_cpu = []
    read_s = 0.0
    for i, path in enumerate(frames):
        t = i / fps                               # sequence time (15 fps camera clock)
        r0 = time.perf_counter()
        fr = cv2.imread(str(path))                # stands in for the camera; not timed
        read_s += time.perf_counter() - r0
        res, tm, up, down = inf.infer(fr, t)
        rows.append({"i": i, "state": res["state"], "fatigue": res.get("fatigue_score"),
                     "up": up, "down": down, **{k: round(v, 3) for k, v in tm.items()}})
        if mode != "edge" and i % 150 == 0:
            cloud_cpu.append(cloud_health(cfg["cloud"]["url"]).get("cpu_pct"))
    wall = time.perf_counter() - t_start - read_s   # processing time only
    samp.stop_ev.set()
    samp.join()
    eng.close()
    df = pd.DataFrame(rows)
    tag = f"{device}__{mode}__{profile}"
    df.to_csv(out_dir / f"{tag}.csv", index=False)
    res_df = pd.DataFrame(samp.rows)
    res_df.to_csv(out_dir / f"{tag}__resources.csv", index=False)
    cores = cpu_quota()
    summary = {
        "device": device, "mode": mode, "profile": profile, "frames": len(df), "wall_s": wall,
        "fps": len(df) / wall, "lat_mean": df.total_ms.mean(), "lat_p50": df.total_ms.median(),
        "lat_p95": df.total_ms.quantile(.95), "lat_p99": df.total_ms.quantile(.99),
        "lat_std": df.total_ms.std(),
        "cpu_pct_of_quota": float(res_df.cpu_pct_host.mean() / cores) if len(res_df) else None,
        "cpu_cores_used": float(res_df.cpu_pct_host.mean() / 100) if len(res_df) else None,
        "rss_mb_mean": float(res_df.rss_mb.mean()) if len(res_df) else None,
        "rss_mb_max": float(res_df.rss_mb.max()) if len(res_df) else None,
        "bytes_up_per_frame": df.up.mean(), "bytes_down_per_frame": df.down.mean(),
        "cloud_cpu_pct": float(np.nanmean([c for c in cloud_cpu if c is not None])) if any(
            c is not None for c in cloud_cpu) else None,
        "cpu_quota_cores": cores, "machine": platform.machine(),
        "frame_read_ms_mean": 1000 * read_s / max(len(df), 1),   # JPEG decode standing in for the camera
        "breakdown": {c: float(df[c].mean()) for c in df.columns
                      if c.endswith("_ms") and c != "total_ms"},
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"{tag:55s} fps={summary['fps']:.2f} p50={summary['lat_p50']:.1f}ms "
          f"p95={summary['lat_p95']:.1f}ms up={summary['bytes_up_per_frame']:.0f}B/frame")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/bench/seq")
    ap.add_argument("--modes", default="edge,cloud-features,cloud-frames")
    ap.add_argument("--profiles", default="none,lan,broadband,lte,constrained")
    ap.add_argument("--device", default=os.environ.get("BENCH_DEVICE", "pi4sim"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--out", default="results/benchmark/raw")
    ap.add_argument("--reps", type=int, default=1,
                    help="repetitions; every repetition runs all (mode, link) pairs in a rotated "
                         "order so slow drifts of the host affect all paths alike")
    a = ap.parse_args()
    cfg = load_config()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.frames).glob("*.jpg"))
    if a.limit:
        files = files[:a.limit]
    if not files:
        raise SystemExit(f"no frames in {a.frames}; see docs/BENCHMARK.md")
    frames = files
    print(f"{len(frames)} frames, device={a.device}, machine={platform.machine()}, "
          f"cpu quota={cpu_quota():.2f} cores")
    cloud_host = cfg["cloud"]["url"].split("//")[1].split(":")[0]
    plan = []
    for mode in a.modes.split(","):
        for prof in (["none"] if mode == "edge" else a.profiles.split(",")):
            plan.append((mode, prof))
    for rep in range(a.reps):
        k = (rep * len(plan)) // max(a.reps, 1)
        order = plan[k:] + plan[:k]                 # rotate the start point every repetition
        if rep % 2:
            order = order[::-1]
        dev = a.device if a.reps == 1 else f"{a.device}-r{rep}"
        for mode, prof in order:
            if mode != "edge":
                apply_profile(prof, cloud_host)
            run_one(frames, cfg, mode, prof, dev, a.fps, a.warmup, out)
    if any(m != "edge" for m in a.modes.split(",")):
        apply_profile("none", cloud_host)


if __name__ == "__main__":
    main()
