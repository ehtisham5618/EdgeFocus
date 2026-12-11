"""Empirically verify the sign of the pitch angle from MediaPipe's transformation matrix.

Correlates the matrix-derived pitch with a purely geometric 2-D cue: the
vertical position of the nose tip between the eye line and the mouth line
(it moves towards the mouth when the head tilts down). Used once to fix the
sign convention documented in edgefocus/features.py.
"""
import modal

app = modal.App("edgefocus-pitch-check")
vol = modal.Volume.from_name("edgefocus-rldd")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .pip_install("mediapipe==1.2.3", "opencv-python-headless==4.12.0.88", "numpy<2.3", "pyyaml")
    .add_local_dir("configs", "/root/configs")
    .add_local_dir("models", "/root/models", ignore=["*.tflite", "*.json"])
    .add_local_python_source("edgefocus")
)


@app.function(image=image, volumes={"/data": vol}, cpu=2, timeout=1800)
def check(paths: list[str], n: int = 600):
    import os
    import sys

    import cv2
    import numpy as np

    sys.path.insert(0, "/root")
    os.chdir("/root")
    from edgefocus.features import rotation_to_euler
    from edgefocus.landmarks import LandmarkExtractor

    out = {}
    for rel in paths:
        ex = LandmarkExtractor("models/face_landmarker.task", None)
        cap = cv2.VideoCapture(f"/data/{rel}")
        pitches, ratios = [], []
        for i in range(n * 3):
            ok, fr = cap.read()
            if not ok:
                break
            if i % 3:
                continue
            fr = cv2.resize(fr, (640, int(fr.shape[0] * 640 / fr.shape[1])))
            r = ex.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), int(i * 33))
            if r.face_px is None or r.face_matrix is None:
                continue
            f = r.face_px
            eye_y = (f[33, 1] + f[263, 1]) / 2
            mouth_y = (f[13, 1] + f[14, 1]) / 2
            ratios.append((f[1, 1] - eye_y) / max(mouth_y - eye_y, 1e-6))
            pitches.append(rotation_to_euler(r.face_matrix[:3, :3])[1])
        ex.close()
        out[rel] = {"n": len(pitches), "corr": float(np.corrcoef(pitches, ratios)[0, 1]),
                    "pitch_std": float(np.std(pitches))}
    return out


@app.local_entrypoint()
def main():
    print(check.remote(["raw/Fold1_part1/01/10.MOV", "raw/Fold1_part1/03/10.mov",
                        "raw/Fold1_part1/02/5.MOV"]))
