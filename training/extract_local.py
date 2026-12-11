"""Local (multi-process) equivalent of modal_jobs/extract_features.py.

    python -m training.extract_local --videos data/raw --out data/features --workers 4

Expects the UTA-RLDD layout <root>/Fold{k}_part{p}/<subject>/{0,5,10}.<ext>.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TARGET_FPS, TARGET_W = 15.0, 640


def extract(video: str, out_dir: str) -> dict:
    import cv2
    import pandas as pd

    from edgefocus.config import load_config
    from edgefocus.engine import FocusEngine
    from edgefocus.features import FRAME_FEATURES

    p = Path(video)
    fold = int(re.search(r"Fold(\d)", video, re.I).group(1))
    label = int(re.match(r"(\d+)", p.stem).group(1))
    out = Path(out_dir) / f"fold{fold}" / f"{p.parent.name}_{label}.parquet"
    if out.exists():
        return {"video": video, "skipped": True}
    eng = FocusEngine(load_config(landmarks={"use_pose": False}), with_classifier=False)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / TARGET_FPS)))
    rows, idx, t0 = [], 0, time.time()
    while True:
        if idx % step:
            if not cap.grab():
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w != TARGET_W:
            frame = cv2.resize(frame, (TARGET_W, round(h * TARGET_W / w)), interpolation=cv2.INTER_AREA)
        ff, _, _ = eng.extract(frame, idx / fps)
        rows.append([idx / fps] + [getattr(ff, k) for k in FRAME_FEATURES])
        idx += 1
    eng.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["t"] + list(FRAME_FEATURES)).astype("float32")
    df.to_parquet(out, index=False)
    meta = {"path": video, "fold": fold, "subject": p.parent.name, "label": label, "fps": fps,
            "frames_used": len(df), "face_rate": float(df.face_ok.mean()) if len(df) else 0.0,
            "wall_s": time.time() - t0}
    out.with_suffix(".json").write_text(json.dumps(meta))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/raw")
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    vids = [str(v) for v in Path(a.videos).rglob("*")
            if v.suffix.lower() in (".mov", ".mp4", ".m4v", ".avi") and re.match(r"\d+$", v.stem)]
    print(f"{len(vids)} videos")
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(extract, v, a.out) for v in vids]):
            print(f.result())


if __name__ == "__main__":
    main()
