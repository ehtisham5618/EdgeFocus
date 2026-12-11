"""EdgeFocus edge node: the application that runs on the (simulated) Raspberry Pi.

Frame sources
  --source 0 | /dev/video0   a camera attached to the device (native run)
  --source path/to/video.mp4 a recorded clip (replayed at its native frame rate)
  --source bridge            frames are pushed to POST /api/frame by
                             ``edgefocus.camera_bridge``; this emulates the Pi
                             Camera bus when the device is a Docker container
                             that cannot open the host's webcam directly.

The node serves its own dashboard (the Pi's local display) on --port.
Only the state/telemetry leaves the device in ``edge`` mode.

    python -m edgefocus.edge_node --source 0 --port 5000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from . import __version__
from .config import load_config
from .metrics import LatencyStats, ResourceSampler
from .offload import MODES, Inferencer
from .overlay import draw

WEB = Path(__file__).parent / "web"
log = logging.getLogger("edgefocus")


class EdgeNode:
    def __init__(self, cfg: dict, source: str, mode: str = "edge", privacy: bool = False):
        self.cfg = cfg
        self.source = source
        self.inf = Inferencer(cfg, mode=mode)
        self.privacy = privacy
        self.stats = LatencyStats()
        self.sampler = ResourceSampler()
        self.sampler.start()
        self._frame: np.ndarray | None = None
        self._frame_t = 0.0
        self._frame_seq = 0
        self._cond = threading.Condition()
        self.latest: dict = {"state": "starting", "signals": {}, "reasons": []}
        self.display: bytes | None = None
        self.history: deque = deque(maxlen=900)        # ~15 min at 1 Hz
        self.events: deque = deque(maxlen=200)
        self.error: str | None = None
        self.running = True
        self._last_hist = 0.0
        self.bridge_bytes = 0

    # ------------------------------------------------------------ sources
    def push_frame(self, frame: np.ndarray, t: float | None = None) -> None:
        with self._cond:
            self._frame = frame
            self._frame_t = time.monotonic() if t is None else t
            self._frame_seq += 1
            self._cond.notify()

    def _capture_loop(self) -> None:
        src = int(self.source) if self.source.isdigit() else self.source
        is_file = isinstance(src, str) and Path(src).exists()
        while self.running:
            cap = cv2.VideoCapture(src)
            if not is_file:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["camera"]["width"])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["camera"]["height"])
                cap.set(cv2.CAP_PROP_FPS, self.cfg["camera"]["fps"])
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            if "%" in str(src) or not (1.0 < fps < 240.0):   # image sequences carry no fps
                fps = float(self.cfg["camera"]["fps"])
            if not cap.isOpened():
                self.error = f"cannot open source {self.source}"
                time.sleep(2)
                continue
            self.error = None
            t_start = time.monotonic()
            n = 0
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != self.cfg["camera"]["width"]:
                    w = self.cfg["camera"]["width"]
                    frame = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])))
                self.push_frame(frame)
                n += 1
                if is_file:  # replay in real time
                    delay = t_start + n / fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
            cap.release()
            if not is_file:
                time.sleep(1)

    # --------------------------------------------------------- processing
    def _process_loop(self) -> None:
        seen = 0
        while self.running:
            with self._cond:
                self._cond.wait_for(lambda: self._frame_seq != seen or not self.running, timeout=1)
                if self._frame_seq == seen:
                    continue
                frame, t, seen = self._frame, self._frame_t, self._frame_seq
            try:
                res, timings, up, down = self.inf.infer(frame, t)
                self.error = None
            except Exception as e:  # cloud unreachable etc.: report, keep running
                self.error = f"{type(e).__name__}: {e}"[:200]
                log.warning("inference failed: %s", self.error)
                time.sleep(0.2)
                continue
            self.stats.add(timings["total_ms"], timings, up, down)
            res["mode"] = self.inf.mode
            res["timings"] = {k: round(v, 2) for k, v in timings.items()}
            self.latest = res
            for a in res.get("alerts", []):
                self.events.appendleft({**a, "wall": time.time(), "state": res["state"]})
            if t - self._last_hist >= 1.0:
                self._last_hist = t
                self.history.append({"wall": time.time(), "state": res["state"],
                                     "fatigue": res.get("fatigue_score"),
                                     "latency": round(timings["total_ms"], 1)})
            img = draw(frame, res, self.privacy)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                self.display = buf.tobytes()

    def start(self) -> None:
        if self.source != "bridge":
            threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._process_loop, daemon=True).start()

    def status(self) -> dict:
        return {"version": __version__, "mode": self.inf.mode, "privacy": self.privacy,
                "source": self.source, "error": self.error,
                "device": {"machine": platform.machine(), "system": platform.system(),
                           "python": platform.python_version(),
                           "device_name": os.environ.get("EDGEFOCUS_DEVICE", "host"),
                           "classifier": (self.inf.engine.classifier.backend
                                          if self.inf.engine.classifier else "none"),
                           "model": (self.inf.engine.classifier.meta.get("model")
                                     if self.inf.engine.classifier else None)},
                "cloud_url": self.inf.cloud_url,
                "perf": {**self.stats.snapshot(), **self.sampler.snapshot()}}


def _isnum(v: str) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def create_app(node: EdgeNode) -> Flask:
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/static/<path:p>")
    def static_files(p):
        return send_from_directory(WEB, p)

    @app.get("/stream.mjpg")
    def stream():
        def gen():
            last = None
            while node.running:
                frame = node.display
                if frame is not None and frame is not last:
                    last = frame
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                time.sleep(0.03)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

    @app.get("/api/state")
    def state():
        r = dict(node.latest)
        r.pop("overlay", None)
        return jsonify({"result": r, **node.status(), "events": list(node.events)[:20]})

    @app.get("/api/events")
    def events():
        def gen():
            while node.running:
                r = dict(node.latest)
                r.pop("overlay", None)
                payload = {"result": r, **node.status(), "events": list(node.events)[:20]}
                yield f"data: {json.dumps(payload, default=float)}\n\n"
                time.sleep(0.25)
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/history")
    def history():
        return jsonify(list(node.history))

    @app.post("/api/mode")
    def set_mode():
        mode = (request.get_json(silent=True) or {}).get("mode", "edge")
        if mode not in MODES:
            return jsonify({"error": f"mode must be one of {MODES}"}), 400
        node.inf.set_mode(mode)
        node.stats.reset()
        return jsonify({"mode": mode})

    @app.post("/api/privacy")
    def set_privacy():
        node.privacy = bool((request.get_json(silent=True) or {}).get("privacy", True))
        return jsonify({"privacy": node.privacy})

    @app.post("/api/calibrate")
    def calibrate():
        node.inf.recalibrate()
        return jsonify({"ok": True, "message": "Sit upright and look at the screen for 4 s"})

    @app.get("/api/bench")
    def bench():
        import csv
        root = Path(__file__).resolve().parents[1]
        summ = root / "results" / "benchmark" / "summary_table.csv"
        figs = root / "results" / "figures" / "figures.json"
        rows, cols = [], []
        if summ.exists():
            with open(summ, newline="", encoding="utf-8") as fh:
                rd = csv.DictReader(fh)
                cols = rd.fieldnames or []
                for r in rd:
                    rows.append({k: (float(v) if _isnum(v) else v) for k, v in r.items()})
        fig_list = json.loads(figs.read_text()) if figs.exists() else []
        return jsonify({"columns": cols, "rows": rows, "figures": fig_list})

    @app.get("/figures/<path:p>")
    def figures(p):
        return send_from_directory(Path(__file__).resolve().parents[1] / "results" / "figures", p)

    @app.post("/api/frame")
    def frame():
        """Camera-bus emulation: the camera bridge pushes JPEG frames here."""
        data = request.get_data()
        node.bridge_bytes += len(data)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "bad image"}), 400
        node.push_frame(img)
        return ("", 204)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="EdgeFocus edge node")
    ap.add_argument("--source", default="0", help="camera index, video file, or 'bridge'")
    ap.add_argument("--mode", default="edge", choices=MODES)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--privacy", action="store_true", help="start with video hidden in the UI")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    node = EdgeNode(load_config(a.config), a.source, a.mode, a.privacy)
    node.start()
    log.info("EdgeFocus edge node on http://localhost:%d (mode=%s, source=%s)", a.port, a.mode, a.source)
    from werkzeug.serving import WSGIRequestHandler
    WSGIRequestHandler.protocol_version = "HTTP/1.1"   # keep-alive for the camera bridge
    WSGIRequestHandler.disable_nagle_algorithm = True
    create_app(node).run(host=a.host, port=a.port, threaded=True)


if __name__ == "__main__":
    main()
