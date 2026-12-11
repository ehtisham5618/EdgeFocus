"""Inference dispatcher shared by the live edge node and the benchmark harness.

Modes
-----
edge            everything on the device; nothing leaves it.
cloud-frames    the device JPEG-encodes each frame and sends it to the Flask
                cloud service, which runs the full pipeline (proposal's cloud baseline).
cloud-features  the device runs MediaPipe + feature extraction and sends only the
                ~20 per-frame features; the cloud runs the window/classifier/rules.
"""
from __future__ import annotations

import json
import time
import uuid

import cv2
import numpy as np
import requests

from .engine import FocusEngine
from .features import FrameFeatures

MODES = ("edge", "cloud-frames", "cloud-features")


class Inferencer:
    def __init__(self, cfg: dict, engine: FocusEngine | None = None, mode: str = "edge"):
        self.cfg = cfg
        self.engine = engine or FocusEngine(cfg)
        self.session = requests.Session()
        self.sid = uuid.uuid4().hex[:12]
        self.mode = "edge"
        self.set_mode(mode)

    @property
    def cloud_url(self) -> str:
        return self.cfg["cloud"]["url"].rstrip("/")

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != self.mode:
            # Fresh temporal state on both sides when switching paths.
            self.sid = uuid.uuid4().hex[:12]
            self.engine.window.clear()
        self.mode = mode

    def recalibrate(self) -> None:
        self.engine.recalibrate()
        if self.mode != "edge":
            try:
                self.session.post(f"{self.cloud_url}/v1/session/{self.sid}/calibrate", timeout=2)
            except requests.RequestException:
                pass

    def _post(self, path: str, data: bytes, ctype: str, t: float) -> tuple[dict, int, int, float]:
        headers = {"Content-Type": ctype, "X-Session": self.sid, "X-Timestamp": f"{t:.4f}"}
        t0 = time.perf_counter()
        r = self.session.post(f"{self.cloud_url}{path}", data=data, headers=headers,
                              timeout=self.cfg["cloud"]["timeout_s"])
        rtt = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        # Approximate bytes on the wire: body + request line/headers (HTTP/1.1).
        up = len(data) + 200
        down = len(r.content) + 150
        return r.json(), up, down, rtt

    def infer(self, bgr: np.ndarray, t: float) -> tuple[dict, dict, int, int]:
        """Returns (result, timings_ms, bytes_up, bytes_down)."""
        t0 = time.perf_counter()
        if self.mode == "edge":
            res = self.engine.process(bgr, t)
            timings = res.pop("timings")
            timings["total_ms"] = (time.perf_counter() - t0) * 1000
            return res, timings, 0, 0

        if self.mode == "cloud-frames":
            te = time.perf_counter()
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY,
                                                 self.cfg["camera"]["jpeg_quality"]])
            enc_ms = (time.perf_counter() - te) * 1000
            res, up, down, rtt = self._post("/v1/infer/frame", buf.tobytes(), "image/jpeg", t)
            server = res.pop("timings", {})
            timings = {"encode_ms": enc_ms, "rtt_ms": rtt,
                       "server_ms": server.get("server_ms", 0.0),
                       "network_ms": max(rtt - server.get("server_ms", 0.0), 0.0),
                       "vision_ms": server.get("vision_ms", 0.0)}
        else:  # cloud-features
            ff, overlay, tv = self.engine.extract(bgr, t)
            payload = json.dumps(_ff_payload(ff), separators=(",", ":")).encode()
            res, up, down, rtt = self._post("/v1/infer/features", payload, "application/json", t)
            res["overlay"] = overlay
            server = res.pop("timings", {})
            timings = {**tv, "rtt_ms": rtt, "server_ms": server.get("server_ms", 0.0),
                       "network_ms": max(rtt - server.get("server_ms", 0.0), 0.0)}
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return res, timings, up, down


def _ff_payload(ff: FrameFeatures) -> dict:
    d = ff.as_dict()
    return {k: (None if (isinstance(v, float) and not np.isfinite(v)) else round(v, 5))
            for k, v in d.items()}


def ff_from_payload(d: dict) -> FrameFeatures:
    ff = FrameFeatures()
    for k, v in d.items():
        if hasattr(ff, k):
            setattr(ff, k, float("nan") if v is None else float(v))
    return ff
