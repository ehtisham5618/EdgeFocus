"""Turn per-frame UTA-RLDD features into labelled 30 s window vectors.

Input : data/features/fold{k}/{subject}_{label}.parquet  (from modal_jobs/extract_features.py)
Output: data/windows.parquet

Each video yields windows of ``length_s`` seconds with ``stride_s`` hop. To make
the classifier robust to the lower frame rate of an edge device, each window
is also recomputed after decimating the 15 fps stream to 7.5 and 5 fps (the
``rate`` column). Evaluation is reported separately per rate.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edgefocus.config import load_config  # noqa: E402
from edgefocus.features import FRAME_FEATURES  # noqa: E402
from edgefocus.windowing import WINDOW_FEATURES, window_features  # noqa: E402

LABEL_TO_CLASS = {0: 0, 5: 1, 10: 2}
RATES = {15.0: 1, 7.5: 2, 5.0: 3}       # target fps -> decimation step from 15 fps


def windows_for_video(df: pd.DataFrame, length_s: float, stride_s: float, cfg: dict) -> list:
    t = df["t"].to_numpy(np.float64)
    cols = {k: df[k].to_numpy(np.float64) for k in FRAME_FEATURES}
    out = []
    start = t[0]
    while start + length_s <= t[-1] + 1e-6:
        m = (t >= start) & (t < start + length_s)
        idx = np.where(m)[0]
        if idx.size >= 10:
            for rate, step in RATES.items():
                sel = idx[::step]
                vec = window_features(t[sel], {k: v[sel] for k, v in cols.items()},
                                      cfg["features"]["eye_closed_blink"],
                                      cfg["features"]["yawn_jaw_open"],
                                      cfg["features"]["yawn_min_s"])
                out.append((start, rate, vec))
        start += stride_s
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features")
    ap.add_argument("--out", default="data/windows.parquet")
    ap.add_argument("--stride", type=float, default=10.0)
    args = ap.parse_args()
    cfg = load_config()
    length = cfg["window"]["length_s"]
    rows = []
    files = sorted(Path(args.features).glob("fold*/*.parquet"))
    if not files:
        sys.exit(f"no feature files under {args.features}")
    for f in files:
        fold = int(f.parent.name.replace("fold", ""))
        subject, label = f.stem.rsplit("_", 1)
        label = int(label)
        if label not in LABEL_TO_CLASS:
            continue
        df = pd.read_parquet(f)
        if len(df) < 20:
            continue
        for start, rate, vec in windows_for_video(df, length, args.stride, cfg):
            rows.append({"fold": fold, "subject": f"{fold}_{subject}", "label": label,
                         "y": LABEL_TO_CLASS[label], "video": f"{fold}_{subject}_{label}",
                         "t0": start, "rate": rate, **dict(zip(WINDOW_FEATURES, vec))})
        print(f"{f.parent.name}/{f.name}: {len(df)} frames")
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"{len(out)} windows, {out['subject'].nunique()} subjects, {out['video'].nunique()} videos"
          f" -> {args.out}")


if __name__ == "__main__":
    main()
