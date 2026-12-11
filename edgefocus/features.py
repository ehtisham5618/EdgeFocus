"""Per-frame behavioural features computed from MediaPipe face and pose landmarks.

Every function here is pure NumPy so the identical code runs in offline feature
extraction (training), on the simulated Raspberry Pi, and on the cloud server.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

# MediaPipe Face Mesh (478-point) indices.
LEFT_EYE = (362, 385, 387, 263, 373, 380)    # p1..p6 for the subject's left eye
RIGHT_EYE = (33, 160, 158, 133, 153, 144)    # p1..p6 for the subject's right eye
LEFT_IRIS = 473
RIGHT_IRIS = 468
MOUTH = (78, 81, 13, 311, 308, 402, 14, 178)  # corners + inner-lip verticals
NOSE_TIP = 1

# MediaPipe Pose (33-point) indices.
P_NOSE, P_L_EAR, P_R_EAR, P_L_SH, P_R_SH = 0, 7, 8, 11, 12

FRAME_FEATURES = (
    "face_ok", "ear", "ear_l", "ear_r", "blink", "blink_l", "blink_r", "mar", "jaw_open",
    "yaw", "pitch", "roll", "gaze_x", "gaze_y", "face_scale",
    "pose_ok", "neck_incl", "shoulder_tilt", "head_drop",
)


@dataclass
class FrameFeatures:
    t: float = 0.0
    face_ok: float = 0.0
    ear: float = math.nan
    ear_l: float = math.nan
    ear_r: float = math.nan
    blink: float = math.nan
    blink_l: float = math.nan
    blink_r: float = math.nan
    mar: float = math.nan
    jaw_open: float = math.nan
    yaw: float = math.nan
    pitch: float = math.nan
    roll: float = math.nan
    gaze_x: float = math.nan
    gaze_y: float = math.nan
    face_scale: float = math.nan
    pose_ok: float = 0.0
    neck_incl: float = math.nan
    shoulder_tilt: float = math.nan
    head_drop: float = math.nan
    extra: dict = field(default_factory=dict, repr=False)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra", None)
        return d

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in FRAME_FEATURES], dtype=np.float32)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(pts: np.ndarray) -> float:
    """Soukupova & Cech EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|). ``pts`` is 6x2 in pixels."""
    p1, p2, p3, p4, p5, p6 = pts
    horiz = _dist(p1, p4)
    if horiz < 1e-6:
        return math.nan
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * horiz)


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """MAR over the inner lips: mean of three vertical gaps over the mouth width."""
    c_l, t1, t2, t3, c_r, b3, b2, b1 = pts
    horiz = _dist(c_l, c_r)
    if horiz < 1e-6:
        return math.nan
    return (_dist(t1, b1) + _dist(t2, b2) + _dist(t3, b3)) / (3.0 * horiz)


def rotation_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix to (yaw, pitch, roll) in degrees.

    MediaPipe's facial transformation matrix uses a right-handed camera frame
    (x right, y up, z towards the viewer), decomposed here as R = Rz(roll) Ry(yaw)
    Rx(pitch). A positive rotation about +x turns the face towards -y, so the
    raw x-angle is negated to report the conventional sign:
    positive pitch = head tilts UP, negative = looking down. This was verified
    on UTA-RLDD frames (modal_jobs/check_pitch_sign.py): the raw x-angle
    correlates at r = 0.90-0.98 with the nose tip moving towards the mouth line,
    i.e. with the head tilting down.
    """
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock, practically unreachable for a face in view
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), -math.degrees(pitch), -math.degrees(roll)


def _iris_offset(face: np.ndarray, eye: tuple, iris: int) -> tuple[float, float]:
    corner_a, corner_b = face[eye[0]], face[eye[3]]
    centre = (corner_a + corner_b) / 2.0
    width = _dist(corner_a, corner_b)
    if width < 1e-6:
        return math.nan, math.nan
    off = (face[iris] - centre) / width
    return float(off[0]), float(off[1])


def face_features(face_px: np.ndarray, blendshapes: dict | None, matrix: np.ndarray | None,
                  img_w: int, out: FrameFeatures) -> FrameFeatures:
    """Fill face-derived fields. ``face_px`` is Nx2 (or Nx3) landmark array in pixels."""
    f = face_px[:, :2]
    out.face_ok = 1.0
    out.ear_l = eye_aspect_ratio(f[list(LEFT_EYE)])
    out.ear_r = eye_aspect_ratio(f[list(RIGHT_EYE)])
    out.ear = float(np.nanmean([out.ear_l, out.ear_r]))
    out.mar = mouth_aspect_ratio(f[list(MOUTH)])
    if blendshapes:
        out.blink_l = float(blendshapes.get("eyeBlinkLeft", math.nan))
        out.blink_r = float(blendshapes.get("eyeBlinkRight", math.nan))
        out.blink = float(np.nanmean([out.blink_l, out.blink_r]))
        out.jaw_open = float(blendshapes.get("jawOpen", math.nan))
    if matrix is not None:
        out.yaw, out.pitch, out.roll = rotation_to_euler(np.asarray(matrix)[:3, :3])
    if f.shape[0] > max(LEFT_IRIS, RIGHT_IRIS):
        lx, ly = _iris_offset(f, LEFT_EYE, LEFT_IRIS)
        rx, ry = _iris_offset(f, RIGHT_EYE, RIGHT_IRIS)
        out.gaze_x = float(np.nanmean([lx, rx]))
        out.gaze_y = float(np.nanmean([ly, ry]))
    out.face_scale = _dist(f[LEFT_EYE[3]], f[RIGHT_EYE[0]]) / max(img_w, 1)
    return out


def pose_features(pose_px: np.ndarray, visibility: np.ndarray, out: FrameFeatures,
                  min_vis: float = 0.5) -> FrameFeatures:
    """Posture cues from pose landmarks (pixels, image y axis pointing down).

    neck_incl: angle in degrees between the ear-midpoint -> shoulder-midpoint
    segment and the vertical (0 = upright, grows when the head pushes forward
    or sideways). head_drop: vertical nose-to-shoulder distance divided by the
    shoulder width; it shrinks when the user slouches.
    """
    need = [P_L_SH, P_R_SH, P_L_EAR, P_R_EAR, P_NOSE]
    if np.any(visibility[need] < min_vis):
        out.pose_ok = 0.0
        return out
    p = pose_px[:, :2]
    sh_mid = (p[P_L_SH] + p[P_R_SH]) / 2.0
    ear_mid = (p[P_L_EAR] + p[P_R_EAR]) / 2.0
    sh_w = _dist(p[P_L_SH], p[P_R_SH])
    if sh_w < 1e-6:
        out.pose_ok = 0.0
        return out
    v = ear_mid - sh_mid
    out.neck_incl = math.degrees(math.atan2(abs(v[0]), max(-v[1], 1e-6)))
    d = p[P_L_SH] - p[P_R_SH]
    out.shoulder_tilt = math.degrees(math.atan2(d[1], abs(d[0]) + 1e-6))
    out.head_drop = float((sh_mid[1] - p[P_NOSE][1]) / sh_w)
    out.pose_ok = 1.0
    return out
