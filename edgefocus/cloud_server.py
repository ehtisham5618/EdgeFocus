"""Flask cloud baseline (proposal Sec. 6, step 7).

Receives either full JPEG frames or per-frame feature vectors from an edge
device and runs the same EdgeFocus pipeline server-side. One engine (with its
own temporal window and state machine) is kept per client session.

    python -m edgefocus.cloud_server --port 8000
"""
from __future__ import annotations

import argparse
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request

from .config import load_config
from .engine import FocusEngine
from .metrics import ResourceSampler
from .offload import ff_from_payload

app = Flask(__name__)
CFG: dict = {}
_sessions: dict[str, tuple[FocusEngine, threading.Lock, float]] = {}
_sessions_lock = threading.Lock()
_sampler: ResourceSampler | None = None
SESSION_TTL_S = 300


def _engine(sid: str, vision: bool) -> tuple[FocusEngine, threading.Lock]:
    with _sessions_lock:
        now = time.monotonic()
        for k in [k for k, v in _sessions.items() if now - v[2] > SESSION_TTL_S]:
            _sessions.pop(k)[0].close()
        if sid not in _sessions or (vision and _sessions[sid][0].extractor is None):
            _sessions[sid] = (FocusEngine(CFG, with_vision=vision), threading.Lock(), now)
        eng, lock, _ = _sessions[sid]
        _sessions[sid] = (eng, lock, now)
        return eng, lock


@app.get("/health")
def health():
    return jsonify({"ok": True, "sessions": len(_sessions),
                    **(_sampler.snapshot() if _sampler else {})})


@app.post("/echo")
def echo():
    """Network probe: consumes the body and returns its size (no processing)."""
    return jsonify({"bytes": len(request.get_data())})


@app.post("/v1/infer/frame")
def infer_frame():
    t_recv = time.perf_counter()
    sid = request.headers.get("X-Session", "default")
    t = float(request.headers.get("X-Timestamp", time.monotonic()))
    buf = np.frombuffer(request.get_data(), np.uint8)
    t0 = time.perf_counter()
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    decode_ms = (time.perf_counter() - t0) * 1000
    if frame is None:
        return jsonify({"error": "bad image"}), 400
    eng, lock = _engine(sid, vision=True)
    with lock:
        res = eng.process(frame, t)
    tm = res.pop("timings")
    res["timings"] = {"decode_ms": decode_ms, "vision_ms": tm["vision_ms"],
                      "classify_ms": tm["classify_ms"],
                      "server_ms": (time.perf_counter() - t_recv) * 1000}
    return jsonify(res)


@app.post("/v1/infer/features")
def infer_features():
    t_recv = time.perf_counter()
    sid = request.headers.get("X-Session", "default")
    ff = ff_from_payload(request.get_json(force=True))
    eng, lock = _engine(sid, vision=False)
    with lock:
        res, tm = eng.decide(ff)
    res["timings"] = {"classify_ms": tm["classify_ms"],
                      "server_ms": (time.perf_counter() - t_recv) * 1000}
    return jsonify(res)


@app.post("/v1/session/<sid>/calibrate")
def calibrate(sid: str):
    with _sessions_lock:
        if sid in _sessions:
            _sessions[sid][0].recalibrate()
    return jsonify({"ok": True})


def create_app(cfg: dict | None = None) -> Flask:
    global CFG, _sampler
    CFG = cfg or load_config()
    if _sampler is None:
        _sampler = ResourceSampler()
        _sampler.start()
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="EdgeFocus Flask cloud baseline")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dev", action="store_true", help="use Flask's development server")
    a = ap.parse_args()
    app_ = create_app(load_config(a.config))
    if a.dev:
        app_.run(host=a.host, port=a.port, threaded=True)
        return
    # Waitress (production WSGI server): HTTP/1.1 keep-alive and TCP_NODELAY.
    # Werkzeug's dev server answers "Connection: close", so every frame would pay
    # a new TCP handshake (one extra RTT) - an unfair penalty for the cloud path.
    from waitress import serve
    serve(app_, host=a.host, port=a.port, threads=a.threads, ident="edgefocus-cloud")


if __name__ == "__main__":
    main()
