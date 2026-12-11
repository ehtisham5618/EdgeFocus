"""FocusEngine: the complete per-frame EdgeFocus pipeline.

frame -> MediaPipe landmarks -> per-frame features -> 30 s rolling window ->
TFLite fatigue classifier (once per stride) -> rule/state machine -> result.

The engine is split into ``extract`` (vision, the expensive part) and
``decide`` (temporal logic, cheap) so the cloud baseline can be run in two
offload modes: whole frames (cloud does both) or features only (edge extracts,
cloud decides).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .classifier import FatigueClassifier
from .features import FRAME_FEATURES, LEFT_EYE, MOUTH, RIGHT_EYE, FrameFeatures, face_features, pose_features
from .landmarks import LandmarkExtractor
from .rules import StateMachine
from .windowing import RollingWindow, window_features

# A compact subset of landmarks returned for drawing overlays (no image data).
_OVERLAY_FACE = sorted(set(LEFT_EYE + RIGHT_EYE + MOUTH + (468, 473, 1, 10, 152, 234, 454)))


class FocusEngine:
    def __init__(self, cfg: dict, with_vision: bool = True, with_classifier: bool = True):
        self.cfg = cfg
        m = cfg["models"]
        self.extractor = None
        if with_vision:
            pose = m["pose_landmarker"] if cfg["landmarks"]["use_pose"] else None
            self.extractor = LandmarkExtractor(m["face_landmarker"], pose,
                                               cfg["landmarks"]["pose_every_n"])
        self.classifier = None
        if with_classifier and Path(m["classifier"]).exists():
            self.classifier = FatigueClassifier(m["classifier"], m["classifier_meta"])
        # Optional subject-calibrated model: used once a personal alert baseline
        # (the first ``baseline_s`` seconds of the session) has been collected.
        self.personal = None
        if with_classifier and m.get("classifier_personal") and Path(m["classifier_personal"]).exists():
            self.personal = FatigueClassifier(m["classifier_personal"], m["classifier_personal_meta"])
        self.baseline_s = float((self.personal.meta.get("baseline_s") if self.personal else 0) or 200.0)
        self.window = RollingWindow(cfg["window"]["length_s"], FRAME_FEATURES)
        self.sm = StateMachine(cfg)
        self._last_cls_t = -1e9
        self._session_t0: float | None = None
        self._baseline: list[np.ndarray] = []
        self._baseline_vec: np.ndarray | None = None
        self.model_mode = "generic"
        self.fatigue_score: float | None = None
        self.probs: list[float] | None = None
        self.frames = 0

    # ---------------------------------------------------------------- vision
    def extract(self, bgr: np.ndarray, t: float) -> tuple[FrameFeatures, dict, dict]:
        """Run landmarks + per-frame features. Returns (features, overlay, timings ms)."""
        timings = {}
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        lr = self.extractor.process(rgb, int(t * 1000))
        timings["face_ms"], timings["pose_ms"] = lr.face_ms, lr.pose_ms
        t1 = time.perf_counter()
        ff = FrameFeatures(t=t)
        overlay: dict = {"w": w, "h": h}
        if lr.face_px is not None:
            face_features(lr.face_px, lr.blendshapes, lr.face_matrix, w, ff)
            overlay["face"] = (lr.face_px[_OVERLAY_FACE, :2] / [w, h]).round(4).tolist()
            overlay["face_idx"] = _OVERLAY_FACE
        if lr.pose_px is not None:
            pose_features(lr.pose_px, lr.pose_vis, ff)
            overlay["pose"] = (lr.pose_px[[0, 7, 8, 11, 12], :2] / [w, h]).round(4).tolist()
        timings["features_ms"] = (time.perf_counter() - t1) * 1000
        timings["vision_ms"] = (time.perf_counter() - t0) * 1000
        return ff, overlay, timings

    # ------------------------------------------------------------- decision
    def decide(self, ff: FrameFeatures) -> tuple[dict, dict]:
        t = ff.t
        timings = {"classify_ms": 0.0}
        t0 = time.perf_counter()
        if self._session_t0 is None:
            self._session_t0 = t
        self.window.push(t, ff.as_dict())
        wcfg = self.cfg["window"]
        if (self.classifier is not None and self.window.span() >= wcfg["min_fill_s"]
                and t - self._last_cls_t >= wcfg["stride_s"]):
            ts, cols = self.window.arrays()
            vec = window_features(ts, cols, self.cfg["features"]["eye_closed_blink"],
                                  self.cfg["features"]["yawn_jaw_open"],
                                  self.cfg["features"]["yawn_min_s"])
            clf = self.classifier
            x = vec
            if self.personal is not None:
                full = self.window.span() >= wcfg["length_s"] - 1.0
                if self._baseline_vec is None:
                    if full and t - self._session_t0 <= self.baseline_s:
                        self._baseline.append(vec)
                    elif t - self._session_t0 > self.baseline_s and self._baseline:
                        self._baseline_vec = np.mean(self._baseline, axis=0)
                if self._baseline_vec is not None:
                    clf = self.personal
                    x = np.concatenate([vec, vec - self._baseline_vec])
            self.model_mode = "personal" if clf is self.personal else "generic"
            probs = clf.predict_proba(x)[0]
            self.probs = [round(float(p), 4) for p in probs]
            self.fatigue_score = clf.fatigue_score(probs)
            self._last_cls_t = t
            timings["classify_ms"] = clf.last_ms
        d = self.sm.update(t, ff, self.fatigue_score)
        timings["decide_ms"] = (time.perf_counter() - t0) * 1000
        self.frames += 1
        result = {
            "t": round(t, 3),
            "state": d.state,
            "reasons": d.reasons,
            "alerts": d.alerts,
            "flags": d.flags,
            "fatigue_score": None if self.fatigue_score is None else round(self.fatigue_score, 4),
            "probs": self.probs,
            "classes": self.classifier.classes if self.classifier else None,
            "model_mode": self.model_mode,
            "baseline_progress": (None if self.personal is None else
                                  1.0 if self._baseline_vec is not None else
                                  round(min(1.0, (t - (self._session_t0 or t)) / self.baseline_s), 3)),
            "signals": {k: (None if not np.isfinite(v) else round(float(v), 4))
                        for k, v in ff.as_dict().items() if k != "t"},
        }
        return result, timings

    def process(self, bgr: np.ndarray, t: float | None = None) -> dict:
        t = time.monotonic() if t is None else t
        t0 = time.perf_counter()
        ff, overlay, tv = self.extract(bgr, t)
        res, td = self.decide(ff)
        res["overlay"] = overlay
        res["timings"] = {**tv, **td, "total_ms": (time.perf_counter() - t0) * 1000}
        return res

    def recalibrate(self) -> None:
        """New session: posture/gaze baseline and personal alert baseline restart."""
        self.sm.recalibrate()
        self._session_t0 = None
        self._baseline, self._baseline_vec = [], None
        self.model_mode = "generic"

    def close(self) -> None:
        if self.extractor:
            self.extractor.close()
