"""Temporal aggregation of per-frame features into the classifier's window vector.

All window features are expressed in time units (seconds, per-minute rates,
fractions of time) rather than frame counts, so the same model can run at the
15 fps of the laptop or the lower frame rate of a Raspberry Pi. The training
pipeline additionally augments windows at several frame rates (see
``training/build_windows.py``) to make that invariance hold in practice.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

WINDOW_FEATURES = (
    "perclos",            # fraction of time with eyes closed (P80-style, blendshape based)
    "blink_rate",         # closure onsets per minute
    "blink_dur_mean",     # mean duration (s) of closures shorter than 1 s
    "long_closure_frac",  # fraction of time inside closures longer than 0.5 s
    "max_closure_s",      # longest single closure in the window
    "ear_mean", "ear_std", "ear_p10",
    "blink_score_mean",
    "eye_asym",           # mean |left - right| blink score
    "yawn_rate",          # yawns per minute
    "jaw_open_mean", "mar_std",
    "pitch_mean", "pitch_std", "yaw_std", "roll_abs_mean",
    "head_motion",        # mean absolute angular velocity (deg/s)
    "gaze_x_std", "gaze_y_mean",
    "face_missing_frac",
)


def _runs(mask: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    """Return (start_time, duration) of consecutive True runs. Duration uses frame spacing."""
    runs = []
    if mask.size == 0:
        return runs
    dt = np.diff(t, append=t[-1] + (np.median(np.diff(t)) if t.size > 1 else 0.1))
    start = None
    dur = 0.0
    for i, m in enumerate(mask):
        if m:
            if start is None:
                start, dur = t[i], 0.0
            dur += dt[i]
        elif start is not None:
            runs.append((start, dur))
            start = None
    if start is not None:
        runs.append((start, dur))
    return runs


def _nan_stat(fn, x: np.ndarray, default: float = 0.0) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return default
    return float(fn(x))


def window_features(t: np.ndarray, frames: dict[str, np.ndarray], eye_thr: float = 0.55,
                    yawn_thr: float = 0.55, yawn_min_s: float = 1.5) -> np.ndarray:
    """Compute the window vector from arrays of per-frame features (same length as ``t``).

    ``frames`` maps FRAME_FEATURES names to 1-D arrays. Frames without a face
    have ``face_ok == 0`` and NaN elsewhere.
    """
    t = np.asarray(t, dtype=np.float64)
    span = max(float(t[-1] - t[0]), 1e-3) if t.size > 1 else 1e-3
    minutes = span / 60.0
    face_ok = frames["face_ok"] > 0.5
    blink = np.where(face_ok, frames["blink"], np.nan)
    closed = np.nan_to_num(blink, nan=0.0) > eye_thr

    runs = _runs(closed, t)
    durs = np.array([d for _, d in runs]) if runs else np.zeros(0)
    short = durs[durs < 1.0]
    perclos = float(closed[face_ok].mean()) if face_ok.any() else 0.0
    long_frac = float(durs[durs > 0.5].sum() / span) if durs.size else 0.0

    jaw = np.where(face_ok, frames["jaw_open"], np.nan)
    yawn_runs = [d for _, d in _runs(np.nan_to_num(jaw, nan=0.0) > yawn_thr, t) if d >= yawn_min_s]

    pitch, yaw, roll = (np.where(face_ok, frames[k], np.nan) for k in ("pitch", "yaw", "roll"))
    if face_ok.sum() > 2:
        idx = np.where(face_ok)[0]
        dt = np.diff(t[idx])
        dt[dt <= 0] = 1e-3
        ang = np.sqrt(np.diff(pitch[idx]) ** 2 + np.diff(yaw[idx]) ** 2)
        head_motion = _nan_stat(np.mean, ang / dt)
    else:
        head_motion = 0.0

    vec = [
        perclos,
        len(runs) / minutes,
        float(short.mean()) if short.size else 0.0,
        long_frac,
        float(durs.max()) if durs.size else 0.0,
        _nan_stat(np.mean, frames["ear"]),
        _nan_stat(np.std, frames["ear"]),
        _nan_stat(lambda x: np.percentile(x, 10), frames["ear"]),
        _nan_stat(np.mean, blink),
        _nan_stat(np.mean, np.abs(frames["blink_l"] - frames["blink_r"])),
        len(yawn_runs) / minutes,
        _nan_stat(np.mean, jaw),
        _nan_stat(np.std, frames["mar"]),
        _nan_stat(np.mean, pitch),
        _nan_stat(np.std, pitch),
        _nan_stat(np.std, yaw),
        _nan_stat(lambda x: np.mean(np.abs(x)), roll),
        min(head_motion, 500.0),
        _nan_stat(np.std, frames["gaze_x"]),
        _nan_stat(np.mean, frames["gaze_y"]),
        1.0 - float(face_ok.mean()),
    ]
    out = np.asarray(vec, dtype=np.float32)
    out[~np.isfinite(out)] = 0.0
    return out


class RollingWindow:
    """Fixed-duration ring buffer of per-frame features used at run time."""

    def __init__(self, length_s: float, keys: tuple[str, ...]):
        self.length_s = length_s
        self.keys = keys
        self.buf: deque = deque()

    def push(self, t: float, values: dict) -> None:
        self.buf.append((t, tuple(values.get(k, math.nan) for k in self.keys)))
        while self.buf and t - self.buf[0][0] > self.length_s:
            self.buf.popleft()

    def span(self) -> float:
        return self.buf[-1][0] - self.buf[0][0] if len(self.buf) > 1 else 0.0

    def arrays(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        t = np.fromiter((b[0] for b in self.buf), dtype=np.float64, count=len(self.buf))
        cols = np.array([b[1] for b in self.buf], dtype=np.float64).reshape(len(self.buf), -1)
        return t, {k: cols[:, i] for i, k in enumerate(self.keys)}

    def clear(self) -> None:
        self.buf.clear()
