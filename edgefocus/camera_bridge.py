"""Camera bridge: emulates the Raspberry Pi camera bus for the Docker-simulated device.

Docker Desktop on Windows/macOS cannot pass a USB webcam into a Linux
container, so this small host process reads the laptop webcam (or a video
file) and pushes JPEG frames to the edge node's ``/api/frame`` endpoint over
the container's loopback-equivalent bridge network. It plays the role of the
CSI ribbon cable; it is not part of the edge/cloud comparison.

    python -m edgefocus.camera_bridge --camera 0 --edge http://localhost:5000
"""
from __future__ import annotations

import argparse
import time

import cv2
import requests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="webcam index or video file")
    ap.add_argument("--edge", default="http://localhost:5000")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    a = ap.parse_args()
    src = int(a.camera) if a.camera.isdigit() else a.camera
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {a.camera}")
    s = requests.Session()
    period = 1.0 / a.fps
    sent, t_log = 0, time.monotonic()
    print(f"bridging {a.camera} -> {a.edge}/api/frame at {a.fps} fps (Ctrl+C to stop)")
    try:
        while True:
            t0 = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                if isinstance(src, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.5)
                continue
            if frame.shape[1] != a.width:
                frame = cv2.resize(frame, (a.width, int(frame.shape[0] * a.width / frame.shape[1])))
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            try:
                s.post(f"{a.edge}/api/frame", data=buf.tobytes(),
                       headers={"Content-Type": "image/jpeg"}, timeout=2)
                sent += 1
            except requests.RequestException as e:
                print("edge node not reachable:", e)
                time.sleep(1)
            if time.monotonic() - t_log > 5:
                print(f"{sent / (time.monotonic() - t_log):.1f} fps pushed")
                sent, t_log = 0, time.monotonic()
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


if __name__ == "__main__":
    main()
