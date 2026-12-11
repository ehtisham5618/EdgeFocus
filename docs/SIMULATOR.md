# Simulator: Raspberry Pi 4B emulation with Docker

The approved proposal targets a Raspberry Pi 4B/5 and names Docker as the
"CPU/RAM-constrained backup simulation if Raspberry Pi is unavailable". No Pi
was available, so the device is simulated with Docker. This is the only
change to the proposed methodology.

## Why Docker (and not Wokwi, Velxio or full QEMU)

| Option | What it simulates | Runs Linux + Python + OpenCV + MediaPipe + TFLite? | Usable for latency/FPS/CPU/RAM? | Verdict |
|---|---|---|---|---|
| **Wokwi** | Arduino (AVR), Raspberry Pi **Pico** (RP2040), ESP32 microcontrollers ([supported hardware](https://docs.wokwi.com/getting-started/supported-hardware)) | No. Microcontroller firmware only, no Linux userland | No | Unsuitable: the Pi 4 is a Linux computer, not a microcontroller |
| **Velxio** | Pi 3 Linux through QEMU (beta) ([review](https://www.cnx-software.com/2026/04/04/velxio-open-source-self-hosted-arduino-raspberry-pi-and-esp32-simulator/)) | In principle | No. Full-system emulation is far slower than the real board | Too slow and immature |
| **QEMU `raspi4b` machine** | Pi 4 SoC | Boots, but no USB/network/camera peripherals | No | Cannot run the client/server comparison |
| **Docker (chosen)** | The Pi's software stack and resource envelope | **Yes.** Same Debian 12 base as Raspberry Pi OS, official aarch64 wheels for MediaPipe 1.2.3 and LiteRT 2.4.1 | **Yes**, with CPU quota, core pinning, memory cap and netem link shaping | Practical, reproducible, already named in the proposal |

## Two complementary modes

1. **`edge-arm64`: architecture fidelity.** The device image is built for
   `linux/arm64` and run under QEMU user-mode emulation (Docker Desktop's
   binfmt) with **`QEMU_CPU=cortex-a72`**, the exact core of the Pi 4. It
   runs the same aarch64 binaries a Pi 4 with 64-bit Raspberry Pi OS would
   run. It shows that the full edge stack installs and runs on ARM, and how
   closely its predictions match the x86 build. Its timings are **not**
   representative, because instruction translation makes it many times slower
   than real hardware.

   > **Deployment bug found by the simulator.** With QEMU's default `max` CPU
   > the container crashed with a segfault. Emulating the real Cortex-A72
   > revealed the cause: `FATAL ERROR: This binary was compiled with lse
   > enabled, but this feature is not available on this processor`. The
   > MediaPipe 1.2.3 aarch64 wheel requires ARMv8.1 LSE atomics, which the
   > Pi 4's ARMv8.0 Cortex-A72 lacks, so it would abort at start-up on a real
   > Pi 4 (a Pi 5's ARMv8.2 Cortex-A76 is fine). `requirements-edge.txt`
   > therefore installs MediaPipe 0.10.18 on aarch64, which runs on the
   > Cortex-A72, and 1.2.3 elsewhere.
2. **`edge`: resource fidelity.** The same image built for `linux/amd64`
   runs natively inside a Raspberry Pi 4B resource envelope:

   | Pi 4B property | Docker setting |
   |---|---|
   | 4 CPU cores | `cpuset: "0-3"` |
   | Per-core speed of a Cortex-A72 @ 1.5 GHz | CPU quota **r = 0.29 core** (`cpu_quota: 2900` per `cpu_period: 10000` µs) |
   | 4 GB RAM, no swap | `mem_limit: 4g`, `memswap_limit: 4g` |
   | Wi-Fi / Ethernet uplink to the cloud | `tc netem` profile on the edge→cloud route |

### CPU scaling factor r

`r` is the single-core speed of a Pi 4 core relative to one core of the host
used for the experiments (Intel Core i5-8350U), from the same benchmark
(Geekbench 5, single-core):

* Raspberry Pi 4B, 1.5 GHz, 64-bit Linux: **≈ 232** (runs of 231–234 on the
  [Geekbench browser](https://browser.geekbench.com/v5/cpu/baseline/10585696))
* Intel Core i5-8350U: **744–864** ([Geekbench browser](https://browser.geekbench.com/v5/cpu/baseline/8146996),
  [cpu-monkey](https://www.cpu-monkey.com/es/benchmark-intel_core_i5_8350u-geekbench_5_64bit_single_core))

r = 232 / ~800 ≈ 0.29 (range 0.27–0.31).

**Why the quota is r and not 4r.** A first version used `cpus = 4r = 1.15`
(four Pi cores' worth of host time). Measurements showed this did not slow
anything down. The EdgeFocus pipeline processes one frame at a time and kept
only about **1.05 cores** busy. A CFS quota limits the total CPU time of a
cgroup; it cannot make one thread run slower unless the quota is below one
core. With 1.15 cores the serial path ran at full host speed, as fast as with
4 unrestricted cores. A quota of r makes the serial path run at Pi-core speed.
It is slightly pessimistic for the small parallel portions, which a real Pi
could spread over its four cores. A 10 ms CFS period (instead of the default
100 ms) keeps the throttling smooth at frame time scales.

The benchmark also runs quotas of 0.27, 0.31 (the ends of the range) and
1.0 core (unscaled host core), each repeated three times in an interleaved
order, because the laptop's own state (thermal throttling, background load)
changed single-run latencies by up to 2× in an earlier attempt. **On a
different host CPU, recompute the quota** from that CPU's Geekbench 5
single-core score: `PI_CPU_QUOTA = 10000 × 232 / score`.

## Network emulation

`simulator/netem.sh` installs a `prio` qdisc with a `netem` child and a `u32`
filter matching only the cloud container's IP, so the dashboard and camera
bridge are never delayed. The delay is applied on the uplink (edge → cloud),
so it adds directly to the measured round-trip time. The rate limit applies to
the uplink, the direction that carries frames.

| Profile | RTT added | Uplink | Loss | Represents |
|---|---|---|---|---|
| `none` | 0 | unlimited | 0 | Docker bridge only (same-host "cloud") |
| `lan` | 2 ms | 100 Mbit/s | 0 | Edge server on the same LAN |
| `broadband` | 30 ms | 20 Mbit/s | 0 | Fixed broadband to a regional cloud |
| `lte` | 60 ms | 10 Mbit/s | 0 | 4G/LTE |
| `constrained` | 150 ms | 2 Mbit/s | 0.5 % | Congested / 3G-class link |

These are representative assumptions for a controlled comparison, not
measurements of a specific network. **Jitter is not emulated**: netem jitter
reorders packets inside one TCP stream and triggers retransmissions that real
(order-preserving) access networks do not cause. In a test it inflated a
56 KB upload over the `lte` profile from 271 to 331 ms.

Two transport settings keep the cloud baseline fair:

* the Flask cloud app is served by **Waitress** (HTTP/1.1 keep-alive,
  `TCP_NODELAY`). Flask's development server answers `Connection: close`, so
  every frame would pay a new TCP handshake. Measured on the `lte` profile,
  that doubled a tiny request's round trip from about 65 to about 130 ms;
* the device sets `net.ipv4.tcp_slow_start_after_idle=0`, as a streaming
  client would, so the congestion window is not reset between frames.

Check a link with `docker compose exec edge python -m benchmark.net_probe`.

## Camera

Docker Desktop on Windows/macOS cannot pass a USB webcam into a Linux
container. `edgefocus/camera_bridge.py` therefore runs on the host, reads the
webcam and pushes JPEG frames to the device's `/api/frame` endpoint. It plays
the role of the Pi Camera ribbon cable and is not part of any measured path.
For benchmarks, frames are replayed from disk *inside* the container, so the
bridge plays no part in them. On a Linux host or a real Pi,
`--source /dev/video0` (or `0`) reads the camera directly.

## Commands

```bash
docker compose up -d --build                       # cloud + simulated Pi 4 (x86 envelope)
docker compose exec edge netem lte                 # shape the edge->cloud link
docker compose --profile arm64 up -d --build edge-arm64   # aarch64 under QEMU, port 5001
PI_CPU_QUOTA=3100 docker compose up -d --force-recreate edge   # different CPU envelope (0.31 core)
```

## Moving to a real Raspberry Pi

Nothing in `edgefocus/` is simulator-specific. On a Pi 4/5 with 64-bit
Raspberry Pi OS:

```bash
pip install -r requirements-edge.txt
python -m edgefocus.edge_node --source 0 --port 5000          # Pi Camera / USB webcam
EDGEFOCUS_CLOUD_URL=http://<laptop-ip>:8000 python -m edgefocus.edge_node --source 0
```
