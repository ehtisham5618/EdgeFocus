"""Measure the raw HTTP round-trip and upload cost of the shaped edge->cloud link.

Run inside the edge container after ``netem <profile>``:
    python -m benchmark.net_probe --n 30
"""
from __future__ import annotations

import argparse
import statistics as st
import time

import cv2
import numpy as np
import requests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://cloud:8000")
    ap.add_argument("--frame", default="data/bench/seq/00000.jpg")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    s = requests.Session()
    im = cv2.imread(a.frame)
    if im is None:
        im = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    _, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
    payloads = {"tiny (GET /health)": None, f"{len(buf) // 1024} KB JPEG upload": buf.tobytes()}
    for name, body in payloads.items():
        r = []
        for _ in range(a.n):
            t = time.perf_counter()
            if body is None:
                s.get(f"{a.url}/health", timeout=10)
            else:
                s.post(f"{a.url}/echo", data=body, timeout=10)
            r.append((time.perf_counter() - t) * 1000)
        r = r[3:]
        print(f"{name:24s} p50={st.median(r):7.1f} ms  p95={np.percentile(r, 95):7.1f} ms")


if __name__ == "__main__":
    main()
