"""Run the full benchmark matrix on the Docker simulator, then analyse it.

    python -m benchmark.run_all              # everything (~1.5 h on a 4-core laptop)
    python -m benchmark.run_all --quick      # 300 frames per run, for a smoke test

Matrix
  pi4sim        Pi 4 envelope (CPU quota 0.29 core, 4 cores, 4 GB): edge, cloud-features
                and cloud-frames under none/LAN/broadband/LTE/constrained links;
                --reps repetitions of 600 frames, all pairs interleaved per repetition
  sensitivity   edge only, quota 0.27 / 0.29 / 0.31 core (ends of the Geekbench ratio
                range) and 1.0 core (unscaled host core), repeated --reps times in an
                interleaved order so slow drifts of the host (thermal state, background
                load) affect every configuration alike
  pi4-arm64     linux/arm64 image under QEMU: functional check + parity (300 frames)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENSITIVITY = [("pi4sim-low", "2700"), ("pi4sim-mid", "2900"), ("pi4sim-high", "3100"),
               ("host-1core", "10000")]


def on_battery() -> bool | None:
    """True if a laptop host runs on battery (CPU clocks drop and timings become
    meaningless for the Pi scaling factor). None if it cannot be determined."""
    if os.name == "nt":
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus"],
                           capture_output=True, text=True)
        s = r.stdout.strip()
        return None if not s else s != "2"            # 2 = connected to AC power
    p = Path("/sys/class/power_supply")
    if p.exists():
        for ac in p.glob("A*/online"):
            return ac.read_text().strip() == "0"
    return None


def sh(cmd: list[str], env: dict | None = None, check: bool = True) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, check=check).returncode


def wait_ready(service: str, port_in_container: int = 5000, tries: int = 90) -> None:
    for _ in range(tries):
        rc = subprocess.run(["docker", "compose", "exec", "-T", service, "python", "-c",
                             f"import urllib.request;urllib.request.urlopen('http://localhost:{port_in_container}/api/state',timeout=2)"],
                            cwd=ROOT, capture_output=True).returncode
        if rc == 0:
            return
        time.sleep(2)
    raise SystemExit(f"{service} did not become ready")


def edge_up(quota: str) -> None:
    sh(["docker", "compose", "up", "-d", "--force-recreate", "edge"], env={"PI_CPU_QUOTA": quota})
    wait_ready("edge")


def bench(service: str, device: str, modes: str, limit: int, profiles: str | None = None,
          out: str | None = None, reps: int = 1) -> None:
    cmd = ["docker", "compose", "exec", "-T", "-e", f"BENCH_DEVICE={device}", service,
           "python", "-m", "benchmark.run_benchmark", "--device", device, "--modes", modes,
           "--reps", str(reps)]
    if profiles:
        cmd += ["--profiles", profiles]
    if limit:
        cmd += ["--limit", str(limit)]
    if out:
        cmd += ["--out", out]
    sh(cmd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", default="", help="comma list: pi4sim,sensitivity,arm64")
    ap.add_argument("--allow-battery", action="store_true",
                    help="run even if the host laptop is on battery (timings will be skewed)")
    a = ap.parse_args()
    if on_battery() and not a.allow_battery:
        raise SystemExit("Host is running on battery: the CPU clocks down and every timing "
                         "(and the Pi scaling factor) becomes invalid. Plug in the charger, "
                         "or pass --allow-battery.")
    limit = 300 if a.quick else 0
    only = set(filter(None, a.only.split(",")))
    want = lambda k: not only or k in only  # noqa: E731

    sh(["docker", "compose", "up", "-d", "--build", "cloud"])
    if want("pi4sim"):
        # Three repetitions; inside each, all (path, link) pairs run in a rotated order,
        # so a slow phase of the host (e.g. thermal throttling) hits every path alike.
        edge_up("2900")
        bench("edge", "pi4sim", "edge,cloud-features,cloud-frames", limit or 600, reps=a.reps)
    if want("sensitivity"):
        for rep in range(a.reps):
            order = SENSITIVITY if rep % 2 == 0 else SENSITIVITY[::-1]
            for dev, quota in order:
                edge_up(quota)
                bench("edge", f"{dev}-r{rep}", "edge", limit or 900,
                      out="results/benchmark/sensitivity")
    if want("arm64"):
        sh(["docker", "compose", "--profile", "arm64", "up", "-d", "--build", "edge-arm64"])
        wait_ready("edge-arm64", tries=300)          # QEMU start-up is slow
        # Edge path only: tc/netem cannot shape links under QEMU user-mode emulation
        # ("Cannot talk to rtnetlink"), and the ARM run is a correctness check anyway.
        bench("edge-arm64", "pi4-arm64", "edge", 300)
        sh(["docker", "compose", "--profile", "arm64", "stop", "edge-arm64"])
    edge_up("2900")
    sh([sys.executable, "-m", "benchmark.analyze"])


if __name__ == "__main__":
    main()
