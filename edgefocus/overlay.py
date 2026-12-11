"""Draw landmark overlays and the state banner on a frame (or on a blank canvas in privacy mode)."""
from __future__ import annotations

import cv2
import numpy as np

STATE_COLORS = {  # BGR
    "normal": (94, 197, 34), "fatigued": (11, 158, 245), "drowsy": (68, 68, 239),
    "distracted": (246, 130, 59), "bad_posture": (247, 85, 168), "no_face": (128, 128, 128),
}


def draw(frame: np.ndarray | None, result: dict, privacy: bool, size=(640, 480)) -> np.ndarray:
    if frame is None or privacy:
        h, w = (frame.shape[:2] if frame is not None else (size[1], size[0]))
        canvas = np.full((h, w, 3), (24, 20, 17), np.uint8)
    else:
        canvas = frame.copy()
    h, w = canvas.shape[:2]
    ov = result.get("overlay") or {}
    color = STATE_COLORS.get(result.get("state", "normal"), (200, 200, 200))
    for x, y in ov.get("face", []):
        cv2.circle(canvas, (int(x * w), int(y * h)), 2, color, -1, cv2.LINE_AA)
    pose = ov.get("pose")
    if pose:
        pts = [(int(x * w), int(y * h)) for x, y in pose]
        nose, l_ear, r_ear, l_sh, r_sh = pts
        cv2.line(canvas, l_sh, r_sh, color, 2, cv2.LINE_AA)
        mid_sh = ((l_sh[0] + r_sh[0]) // 2, (l_sh[1] + r_sh[1]) // 2)
        mid_ear = ((l_ear[0] + r_ear[0]) // 2, (l_ear[1] + r_ear[1]) // 2)
        cv2.line(canvas, mid_sh, mid_ear, color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(canvas, p, 4, color, -1, cv2.LINE_AA)
    if privacy:
        cv2.putText(canvas, "PRIVACY MODE - video never leaves the device", (12, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
    return canvas
