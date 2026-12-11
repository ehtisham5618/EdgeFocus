"""Screenshot the live dashboard with headless Chrome via the DevTools protocol.

Waits in real time (Chrome's --screenshot/--timeout flags use virtual time,
which never advances while the MJPEG stream keeps the page loading).

    python scripts/screenshot.py --url http://localhost:5000 --out results/figures/dashboard.png
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request

import websocket  # websocket-client

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser",
]


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if os.path.exists(c) or shutil.which(c):
            return c
    raise SystemExit("Chrome/Edge not found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5000")
    ap.add_argument("--out", default="results/figures/dashboard.png")
    ap.add_argument("--wait", type=float, default=8.0)
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--height", type=int, default=1380)
    ap.add_argument("--js", default="", help="JavaScript to run before the screenshot")
    a = ap.parse_args()
    profile = tempfile.mkdtemp()
    port = 9333
    proc = subprocess.Popen([find_chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                             f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
                             f"--window-size={a.width},{a.height}", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        ws = websocket.create_connection(ws_url, timeout=30)
        msg_id = 0

        def call(method, **params):
            nonlocal msg_id
            msg_id += 1
            ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
            while True:
                r = json.loads(ws.recv())
                if r.get("id") == msg_id:
                    return r.get("result", {})

        call("Emulation.setDeviceMetricsOverride", width=a.width, height=a.height,
             deviceScaleFactor=1, mobile=False)
        call("Page.navigate", url=a.url)
        time.sleep(a.wait)
        if a.js:
            call("Runtime.evaluate", expression=a.js)
            time.sleep(1.5)
        shot = call("Page.captureScreenshot", format="png")
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "wb") as fh:
            fh.write(base64.b64decode(shot["data"]))
        print("saved", a.out)
        ws.close()
    finally:
        proc.terminate()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    main()
