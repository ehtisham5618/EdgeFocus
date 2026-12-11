"""Real-time state logic: fuses the learned fatigue score with geometric rules.

UTA-RLDD provides labels only for alertness (alert / low-vigilant / drowsy), so
fatigue is learned, while distraction and posture are detected with
interpretable rules over head pose, gaze and shoulder/neck geometry relative to
a per-user baseline captured at calibration. Every state must persist for a
configured duration before it is raised, which suppresses single-frame noise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .features import FrameFeatures

PRIORITY = ("drowsy", "distracted", "bad_posture", "fatigued", "normal")


@dataclass
class Baseline:
    yaw: float = 0.0
    pitch: float = 0.0
    neck_incl: float = math.nan
    head_drop: float = math.nan
    face_scale: float = math.nan
    calibrated: bool = False


class Calibrator:
    """Collects a few seconds of upright, screen-facing posture and stores medians."""

    def __init__(self, duration_s: float = 4.0):
        self.duration_s = duration_s
        self.reset()

    def reset(self) -> None:
        self.samples: list[FrameFeatures] = []
        self.t0: float | None = None

    def add(self, t: float, ff: FrameFeatures) -> Baseline | None:
        if not ff.face_ok:
            return None
        if self.t0 is None:
            self.t0 = t
        self.samples.append(ff)
        if t - self.t0 < self.duration_s or len(self.samples) < 5:
            return None

        def med(k):
            v = np.array([getattr(s, k) for s in self.samples], dtype=np.float64)
            v = v[np.isfinite(v)]
            return float(np.median(v)) if v.size else math.nan

        b = Baseline(yaw=med("yaw"), pitch=med("pitch"), neck_incl=med("neck_incl"),
                     head_drop=med("head_drop"), face_scale=med("face_scale"), calibrated=True)
        self.reset()
        return b


@dataclass
class _Timer:
    since: float | None = None

    def update(self, active: bool, t: float) -> float:
        if active:
            if self.since is None:
                self.since = t
            return t - self.since
        self.since = None
        return 0.0


@dataclass
class Decision:
    state: str
    reasons: list[str]
    alerts: list[dict]
    flags: dict = field(default_factory=dict)


class StateMachine:
    def __init__(self, cfg: dict):
        self.r = cfg["rules"]
        self.f = cfg["features"]
        self.baseline = Baseline()
        self.calibrator = Calibrator()
        self.closed = _Timer()
        self.off = _Timer()
        self.posture = _Timer()
        self.fatigue = _Timer()
        self.drowsy_model = _Timer()
        self.no_face = _Timer()
        self.yawn = _Timer()
        self.yawn_count = 0
        self._yawn_counted = False
        self.last_alert: dict[str, float] = {}
        self.state = "normal"

    def recalibrate(self) -> None:
        self.baseline = Baseline()
        self.calibrator.reset()

    def _alert(self, kind: str, t: float, msg: str, out: list) -> None:
        if t - self.last_alert.get(kind, -1e9) >= self.r["alert_cooldown_s"]:
            self.last_alert[kind] = t
            out.append({"kind": kind, "t": t, "message": msg})

    def update(self, t: float, ff: FrameFeatures, fatigue_score: float | None) -> Decision:
        r, b = self.r, self.baseline
        alerts: list[dict] = []
        if not b.calibrated:
            nb = self.calibrator.add(t, ff)
            if nb is not None:
                self.baseline = b = nb

        missing = self.no_face.update(not ff.face_ok, t)
        if not ff.face_ok:
            # Keep timers frozen while the face is out of view, except no-face itself.
            state = "no_face" if missing > 3.0 else self.state
            self.state = state
            return Decision(state, ["face not visible"] if state == "no_face" else [], alerts,
                            {"calibrated": b.calibrated})

        reasons, active = [], set()

        # Eyes: continuous closure -> microsleep.
        closed_for = self.closed.update(
            np.nan_to_num(ff.blink) > self.f["eye_closed_blink"], t)
        if closed_for >= r["microsleep_s"]:
            active.add("drowsy")
            reasons.append(f"eyes closed {closed_for:.1f}s")
            self._alert("microsleep", t, "Eyes closed - possible microsleep", alerts)

        # Yawning (counted once per yawn).
        yawn_for = self.yawn.update(np.nan_to_num(ff.jaw_open) > self.f["yawn_jaw_open"], t)
        if yawn_for >= self.f["yawn_min_s"] and not self._yawn_counted:
            self.yawn_count += 1
            self._yawn_counted = True
            self._alert("yawn", t, "Yawn detected", alerts)
        if yawn_for == 0.0:
            self._yawn_counted = False

        # Distraction: head turned / looking down / gaze off-screen.
        d_yaw = abs(ff.yaw - b.yaw) if math.isfinite(ff.yaw) else 0.0
        d_pitch = (ff.pitch - b.pitch) if math.isfinite(ff.pitch) else 0.0
        gaze = abs(ff.gaze_x) if math.isfinite(ff.gaze_x) else 0.0
        off_reasons = []
        if d_yaw > r["distraction_yaw_deg"]:
            off_reasons.append(f"head turned {d_yaw:.0f}deg")
        if d_pitch < r["distraction_pitch_deg"]:
            off_reasons.append(f"looking down {-d_pitch:.0f}deg")
        if gaze > r["gaze_offset"] and closed_for == 0.0:
            off_reasons.append("gaze off-screen")
        off_for = self.off.update(bool(off_reasons), t)
        if off_for >= r["distraction_s"]:
            active.add("distracted")
            reasons += off_reasons
            self._alert("distracted", t, "Attention away from screen", alerts)

        # Posture: neck inclination / head drop vs baseline; fallback to leaning in.
        bad = []
        if ff.pose_ok and b.calibrated:
            if math.isfinite(b.neck_incl) and ff.neck_incl - b.neck_incl > r["posture_neck_deg"]:
                bad.append(f"neck +{ff.neck_incl - b.neck_incl:.0f}deg")
            if math.isfinite(b.head_drop) and b.head_drop - ff.head_drop > r["posture_drop"]:
                bad.append("slouching")
            if abs(ff.shoulder_tilt) > 12:
                bad.append("shoulders tilted")
        elif b.calibrated and math.isfinite(b.face_scale) and math.isfinite(ff.face_scale):
            if ff.face_scale / max(b.face_scale, 1e-6) > 1.35:
                bad.append("leaning towards screen")
        posture_for = self.posture.update(bool(bad), t)
        if posture_for >= r["posture_s"]:
            active.add("bad_posture")
            reasons += bad
            self._alert("posture", t, "Poor posture - sit upright", alerts)

        # Learned fatigue score from the TFLite classifier.
        if fatigue_score is not None:
            f_for = self.fatigue.update(fatigue_score >= r["fatigue_prob"], t)
            d_for = self.drowsy_model.update(fatigue_score >= 0.85, t)
            if d_for >= r["fatigue_s"]:
                active.add("drowsy")
                reasons.append(f"fatigue model {fatigue_score:.2f}")
                self._alert("drowsy", t, "Signs of drowsiness - take a break", alerts)
            elif f_for >= r["fatigue_s"]:
                active.add("fatigued")
                reasons.append(f"fatigue model {fatigue_score:.2f}")
                self._alert("fatigued", t, "Fatigue building up", alerts)

        self.state = next((s for s in PRIORITY if s in active), "normal")
        return Decision(self.state, reasons, alerts, {
            "calibrated": b.calibrated, "eyes_closed_s": round(closed_for, 2),
            "off_screen_s": round(off_for, 2), "posture_s": round(posture_for, 2),
            "yawns": self.yawn_count})
