"""Cut the fixed benchmark frame sequence from UTA-RLDD (fold 5 videos).

Four clips of 30 s (alert, low-vigilant, drowsy, drowsy from different
subjects) are resized to 640 px and sampled at 15 fps, giving 1,800 JPEG frames
that every benchmark run replays in the same order. The frames stay in the
private volume / local data/ folder and are never committed (UTA-RLDD faces).

    modal run modal_jobs/make_bench_sequence.py
    modal volume get edgefocus-rldd bench data/bench
"""
from __future__ import annotations

import modal

ROOT = "/data"
app = modal.App("edgefocus-bench-seq")
vol = modal.Volume.from_name("edgefocus-rldd")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("opencv-python-headless==4.12.0.88", "numpy<2.3"))


@app.function(image=image, volumes={ROOT: vol}, timeout=1800)
def make(clip_s: float = 30.0, fps: float = 15.0, start_s: float = 240.0, width: int = 640):
    import json
    import os
    import re

    import cv2

    vids = []
    for d, _, files in os.walk(f"{ROOT}/raw"):
        if not re.search(r"Fold5", d, re.I):
            continue
        for f in files:
            m = re.match(r"(\d+)\.", f)
            if m and not f.startswith("._"):
                vids.append((os.path.basename(d), int(m.group(1)), os.path.join(d, f)))
    vids.sort()
    subjects = sorted({s for s, _, _ in vids})
    # One clip per label from different subjects, plus a second drowsy clip.
    plan = [(subjects[0], 0), (subjects[1], 5), (subjects[2], 10), (subjects[3], 10)]
    out_dir = f"{ROOT}/bench/seq"
    os.makedirs(out_dir, exist_ok=True)
    k, meta = 0, []
    for subj, label in plan:
        path = next(p for s, l, p in vids if s == subj and l == label)
        cap = cv2.VideoCapture(path)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
        step = max(1, round(vfps / fps))
        n_needed, i = int(clip_s * fps), 0
        got = 0
        while got < n_needed:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(f"{out_dir}/{k:05d}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                k += 1
                got += 1
            i += 1
        meta.append({"subject": subj, "label": label, "frames": got, "source_fps": vfps,
                     "start_s": start_s})
    with open(f"{ROOT}/bench/sequence.json", "w") as fh:
        json.dump({"fps": fps, "total_frames": k, "clips": meta}, fh, indent=1)
    vol.commit()
    return meta


@app.local_entrypoint()
def main():
    print(make.remote())
