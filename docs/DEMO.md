# Live demonstration script (about 8 minutes)

## Before the session (5 min)

```powershell
# Windows host with Docker Desktop running
cd EdgeFocus
docker compose up -d --build                  # simulated Pi 4 (edge) + Flask cloud
.\.venv\Scripts\python -m edgefocus.camera_bridge --camera 0   # laptop webcam -> simulated Pi camera
# open http://localhost:5000
```

No Docker? Run everything natively on the laptop:

```powershell
.\.venv\Scripts\python -m edgefocus.cloud_server --port 8000            # terminal 1
$env:EDGEFOCUS_CLOUD_URL="http://localhost:8000"
.\.venv\Scripts\python -m edgefocus.edge_node --source 0 --port 5000    # terminal 2
```

No camera (or no consenting presenter)? Replay a clip:
`python -m edgefocus.camera_bridge --camera path\to\clip.mp4`.

## Script

| # | Action | What the audience sees | Point to make |
|---|---|---|---|
| 1 | Sit upright facing the screen for 4 s | "Calibrating" banner, then **FOCUSED** | Per-user baseline: camera placement and posture are learned, not assumed |
| 2 | Point at the device badge and the KPI row | `Raspberry Pi 4B (simulated)`, CPU % of the 0.29-core quota (one Pi 4 core's worth of laptop CPU), RAM, **Data sent off-device: 0 B** | Everything runs on the device and no video leaves it |
| 3 | Close eyes for ~2 s | **DROWSY**, red banner, beep, "eyes closed 1.5 s" reason | Microsleep rule (safety-critical, instant) |
| 4 | Yawn | Yawn counter increments, alert in log | Blendshape-based yawn detector with a minimum duration |
| 5 | Look at your phone in your lap for 3 s | **DISTRACTED**, "looking down 30°" | Head pitch relative to the calibrated baseline |
| 6 | Turn your head to the side for 3 s | **DISTRACTED**, "head turned" | Yaw rule with persistence, so glances do not alarm |
| 7 | Slouch / push the head forward for 5 s (shoulders in view) | **BAD POSTURE**, neck-inclination reason | MediaPipe Pose neck/shoulder geometry |
| 8 | Show the fatigue gauge and timeline | Probability bars for alert / low-vigilant / drowsy | TFLite model trained on UTA-RLDD (30 s window) |
| 9 | Switch to **Cloud · frames** | Latency drops on the local link (the laptop's CPU is faster than a Pi core), network bar appears, **uplink ≈ 40–60 KB/frame** depending on the camera image, data counter climbs | Proposal's cloud baseline: faster on short links, but privacy and bandwidth cost (≈ 3 GB/h) |
| 10 | `docker compose exec edge netem lte` | Cloud latency grows by the RTT and FPS drops below edge mode; edge mode is unaffected | On mobile links the edge path wins (benchmark: 92 vs 149 ms) |
| 11 | Switch to **Cloud · features** | Uplink drops to ~0.5 KB/frame | Middle ground: no images leave the device |
| 12 | Toggle **Privacy view** | Video replaced by the landmark skeleton | Even the local display can avoid showing the face |
| 13 | Open the **Benchmarks** tab | Tables and figures from `results/` | Quantitative edge-vs-cloud comparison |

Reset the link afterwards: `docker compose exec edge netem none`.

## Optional: architecture check on emulated ARM

```powershell
docker compose --profile arm64 up -d --build edge-arm64     # http://localhost:5001
docker compose exec edge-arm64 python -c "import platform; print(platform.machine())"   # aarch64
```
