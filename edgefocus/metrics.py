"""Runtime performance accounting: latency, FPS, CPU/RAM and network bytes."""
from __future__ import annotations

import os
import threading
import time
from collections import deque

import numpy as np
import psutil


class ResourceSampler(threading.Thread):
    """Samples process CPU% (normalised to the cores available to the process) and RSS."""

    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.proc = psutil.Process(os.getpid())
        self.interval = interval
        self.cores = cpu_quota()
        self.cpu = deque(maxlen=600)
        self.rss = deque(maxlen=600)
        self._stop = threading.Event()
        self.proc.cpu_percent(None)

    def run(self) -> None:
        while not self._stop.wait(self.interval):
            self.cpu.append(self.proc.cpu_percent(None) / self.cores)
            self.rss.append(self.proc.memory_info().rss / 2**20)

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> dict:
        return {"cpu_pct": float(np.mean(list(self.cpu)[-6:])) if self.cpu else 0.0,
                "rss_mb": float(self.rss[-1]) if self.rss else 0.0,
                "cores": self.cores}


def cpu_quota() -> float:
    """CPU cores available to this process, honouring a cgroup v2 quota (docker --cpus)."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            q, p = fh.read().split()
            if q != "max":
                return max(float(q) / float(p), 0.01)
    except OSError:
        pass
    try:
        return float(len(os.sched_getaffinity(0)))
    except AttributeError:
        return float(psutil.cpu_count() or 1)


class LatencyStats:
    def __init__(self, n: int = 300):
        self.lat = deque(maxlen=n)
        self.ts = deque(maxlen=n)
        self.breakdown: dict[str, deque] = {}
        self.bytes_up = 0
        self.bytes_down = 0
        self.frames = 0
        self.lock = threading.Lock()

    def add(self, total_ms: float, parts: dict | None = None, up: int = 0, down: int = 0) -> None:
        with self.lock:
            self.lat.append(total_ms)
            self.ts.append(time.monotonic())
            self.bytes_up += up
            self.bytes_down += down
            self.frames += 1
            for k, v in (parts or {}).items():
                self.breakdown.setdefault(k, deque(maxlen=self.lat.maxlen)).append(v)

    def reset(self) -> None:
        with self.lock:
            self.lat.clear(); self.ts.clear(); self.breakdown.clear()
            self.bytes_up = self.bytes_down = self.frames = 0

    def snapshot(self) -> dict:
        with self.lock:
            lat = np.array(self.lat) if self.lat else np.zeros(1)
            span = (self.ts[-1] - self.ts[0]) if len(self.ts) > 1 else 0.0
            fps = (len(self.ts) - 1) / span if span > 0 else 0.0
            return {"latency_ms_mean": float(lat.mean()), "latency_ms_p50": float(np.percentile(lat, 50)),
                    "latency_ms_p95": float(np.percentile(lat, 95)), "fps": fps,
                    "bytes_up": self.bytes_up, "bytes_down": self.bytes_down, "frames": self.frames,
                    "bytes_up_per_frame": self.bytes_up / max(self.frames, 1),
                    "breakdown": {k: float(np.mean(v)) for k, v in self.breakdown.items()},
                    "recent": [round(x, 1) for x in list(self.lat)[-60:]]}
