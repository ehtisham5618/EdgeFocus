"""MediaPipe Tasks wrappers (Face Landmarker + Pose Landmarker).

Runs in VIDEO mode so MediaPipe can track landmarks between frames instead of
re-detecting the face every frame, which matters on a Raspberry Pi class CPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class LandmarkResult:
    face_px: np.ndarray | None = None          # 478x3, x/y in pixels, z relative
    blendshapes: dict | None = None
    face_matrix: np.ndarray | None = None      # 4x4 facial transformation matrix
    pose_px: np.ndarray | None = None          # 33x3 pixels
    pose_vis: np.ndarray | None = None         # 33 visibility scores
    face_ms: float = 0.0
    pose_ms: float = 0.0


class LandmarkExtractor:
    def __init__(self, face_model: str, pose_model: str | None = None, pose_every_n: int = 2,
                 num_threads_hint: int | None = None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        running = vision.RunningMode.VIDEO
        self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=face_model),
            running_mode=running, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self._pose = None
        if pose_model:
            self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=pose_model),
                running_mode=running, num_poses=1))
        self.pose_every_n = max(1, int(pose_every_n))
        self._n = 0
        self._last_ts = -1
        self._last_pose: tuple | None = None

    def _ts(self, t_ms: int | None) -> int:
        ts = int(t_ms if t_ms is not None else time.monotonic() * 1000)
        if ts <= self._last_ts:      # MediaPipe requires strictly increasing timestamps
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, rgb: np.ndarray, t_ms: int | None = None) -> LandmarkResult:
        """``rgb`` is an HxWx3 uint8 RGB image."""
        h, w = rgb.shape[:2]
        ts = self._ts(t_ms)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = LandmarkResult()

        t0 = time.perf_counter()
        fr = self._face.detect_for_video(img, ts)
        res.face_ms = (time.perf_counter() - t0) * 1000
        if fr.face_landmarks:
            lm = fr.face_landmarks[0]
            res.face_px = np.array([(p.x * w, p.y * h, p.z * w) for p in lm], dtype=np.float32)
            if fr.face_blendshapes:
                res.blendshapes = {c.category_name: c.score for c in fr.face_blendshapes[0]}
            if fr.facial_transformation_matrixes:
                res.face_matrix = np.asarray(fr.facial_transformation_matrixes[0])

        if self._pose is not None:
            if self._n % self.pose_every_n == 0:
                t0 = time.perf_counter()
                pr = self._pose.detect_for_video(img, ts)
                res.pose_ms = (time.perf_counter() - t0) * 1000
                if pr.pose_landmarks:
                    lm = pr.pose_landmarks[0]
                    self._last_pose = (
                        np.array([(p.x * w, p.y * h, p.z * w) for p in lm], dtype=np.float32),
                        np.array([p.visibility if p.visibility is not None else 1.0 for p in lm],
                                 dtype=np.float32))
                else:
                    self._last_pose = None
            if self._last_pose is not None:
                res.pose_px, res.pose_vis = self._last_pose
        self._n += 1
        return res

    def close(self) -> None:
        self._face.close()
        if self._pose is not None:
            self._pose.close()
