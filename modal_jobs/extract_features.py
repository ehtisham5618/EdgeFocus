"""Parallel per-frame feature extraction for UTA-RLDD on Modal (CPU only).

Each of the 180 videos is processed by its own container with the *same*
``edgefocus`` code that runs on the simulated Raspberry Pi: frames are resized
to the runtime resolution (640 px wide), sampled at 15 fps, passed through the
MediaPipe Face Landmarker, and converted into per-frame features. Only the
features are stored (Parquet), never frames.

Usage:
    modal run modal_jobs/extract_features.py                 # all videos
    modal run modal_jobs/extract_features.py --limit 3       # smoke test
    modal volume get edgefocus-rldd features data/features   # fetch results
"""
from __future__ import annotations

import modal

ROOT = "/data"
TARGET_FPS = 15.0
TARGET_W = 640

app = modal.App("edgefocus-features")
vol = modal.Volume.from_name("edgefocus-rldd")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libegl1", "libgles2", "ffmpeg")
    .pip_install("mediapipe==1.2.3", "opencv-python-headless==4.12.0.88", "numpy<2.3",
                 "pandas", "pyarrow", "pyyaml")
    .add_local_dir("configs", "/root/configs")
    .add_local_dir("models", "/root/models", ignore=["*.tflite", "*.json"])
    .add_local_python_source("edgefocus")
)


def parse_video(rel: str) -> dict:
    """raw/Fold1_part1/01/0.mov -> fold 1, subject '01', label 0."""
    import re
    from pathlib import PurePosixPath

    p = PurePosixPath(rel)
    fold = re.search(r"Fold(\d)", rel, re.I)
    return {"path": rel, "fold": int(fold.group(1)) if fold else -1,
            "subject": p.parent.name, "label": int(re.match(r"(\d+)", p.stem).group(1))}


@app.function(image=image, volumes={ROOT: vol}, cpu=1.0, memory=2048, timeout=3 * 3600,
              max_containers=100, retries=1)
def extract_one(rel: str) -> dict:
    import os
    import sys
    import time

    import cv2
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root")
    os.chdir("/root")
    from edgefocus.config import load_config
    from edgefocus.engine import FocusEngine
    from edgefocus.features import FRAME_FEATURES

    info = parse_video(rel)
    out = f"{ROOT}/features/fold{info['fold']}/{info['subject']}_{info['label']}.parquet"
    meta_path = out.replace(".parquet", ".json")
    if os.path.exists(out) and os.path.exists(meta_path):
        import json
        with open(meta_path) as fh:
            return {**json.load(fh), "skipped": True}

    cfg = load_config(landmarks={"use_pose": False})
    eng = FocusEngine(cfg, with_vision=True, with_classifier=False)
    cap = cv2.VideoCapture(f"{ROOT}/{rel}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1.0 < fps < 240.0):
        fps = 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / TARGET_FPS)))
    rows, idx, w0, h0 = [], 0, None, None
    vision_ms = []
    t_start = time.time()
    while True:
        if idx % step:
            ok = cap.grab()
            if not ok:
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        if w0 is None:
            h0, w0 = frame.shape[:2]
        h, w = frame.shape[:2]
        if w != TARGET_W:
            frame = cv2.resize(frame, (TARGET_W, int(round(h * TARGET_W / w))),
                               interpolation=cv2.INTER_AREA)
        t = idx / fps
        ff, _, tm = eng.extract(frame, t)
        vision_ms.append(tm["vision_ms"])
        rows.append([t] + [getattr(ff, k) for k in FRAME_FEATURES])
        idx += 1
    cap.release()
    eng.close()
    df = pd.DataFrame(rows, columns=["t"] + list(FRAME_FEATURES)).astype("float32")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_parquet(out, index=False)
    meta = {**info, "fps": fps, "frames_total": n_total, "frames_used": len(df),
            "duration_s": float(df["t"].iloc[-1]) if len(df) else 0.0,
            "face_rate": float(df["face_ok"].mean()) if len(df) else 0.0,
            "width": w0, "height": h0,
            "vision_ms_mean": float(np.mean(vision_ms)) if vision_ms else 0.0,
            "wall_s": time.time() - t_start}
    import json
    with open(meta_path, "w") as fh:
        json.dump(meta, fh)
    vol.commit()
    return {**meta, "skipped": False}


@app.function(image=image, volumes={ROOT: vol}, timeout=600)
def list_videos() -> list[str]:
    import os

    vids = []
    for d, _, files in os.walk(f"{ROOT}/raw"):
        for f in files:
            if f.lower().endswith((".mov", ".mp4", ".m4v", ".avi", ".mkv")) and not f.startswith("._"):
                vids.append(os.path.relpath(os.path.join(d, f), ROOT).replace("\\", "/"))
    return sorted(vids)


@app.function(image=image, volumes={ROOT: vol}, timeout=600)
def save_manifest(rows: list[dict]) -> None:
    import pandas as pd

    pd.DataFrame(rows).to_csv(f"{ROOT}/features/manifest.csv", index=False)
    vol.commit()


@app.local_entrypoint()
def main(limit: int = 0):
    import re

    vids = [v for v in list_videos.remote() if re.match(r"\d+$", v.rsplit("/", 1)[-1].split(".")[0])]
    if limit:
        vids = vids[:limit]
    print(f"{len(vids)} videos")
    rows = []
    for r in extract_one.map(vids, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", r)
            continue
        rows.append(r)
        print({k: r.get(k) for k in ("path", "frames_used", "face_rate", "vision_ms_mean", "skipped")})
    save_manifest.remote(rows)
    print(f"done: {len(rows)} ok of {len(vids)}")
