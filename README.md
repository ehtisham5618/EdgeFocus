# EdgeFocus

**A privacy-preserving edge-AI system for real-time posture, fatigue and distraction monitoring, with edge-vs-cloud benchmarking.**

EdgeFocus watches a user through an ordinary camera and tells them, in real time, when they are getting **drowsy** (eye closure, PERCLOS, blinks, yawns), **distracted** (head turned, looking down, gaze off-screen) or **slouching** (neck inclination, head drop). Everything runs on a Raspberry Pi-class device, so the video never leaves it. The same pipeline can also run behind a Flask "cloud" service, which lets the two deployment paths be compared on latency, throughput, CPU/RAM and network cost.

> Course project (Edge Computing, FAST-NUCES Islamabad), *Development* track.
> Team: Abdul Mateen (23i-2511), Nade Ali (23i-0116), Ehtisham Abid (23i-0091).

<!-- RESULTS-SUMMARY:START -->
**Key results**

* **Fatigue model:** 45.4% 3-class accuracy, drowsy-vs-alert ROC-AUC 0.787 (subject-independent, 58 participants).
* **Edge (simulated Pi 4):** 92 ms median per frame, 12.3 FPS, **0 bytes** uplink.
* **Cloud with frames:** faster only on short links (LAN 44 ms), equal on broadband (92 ms), slower on LTE (149 ms, 6.6 FPS), and uploads 3.15 GB/h of face video.
* **Simulator caught a real deployment bug:** MediaPipe 1.2.3's aarch64 wheel needs ARMv8.1 atomics and would crash on a Pi 4 (Cortex-A72); the aarch64 build uses 0.10.18 and agrees with x86 on 100.0% of frames.
<!-- RESULTS-SUMMARY:END -->

---

## Contents

1. [Architecture](#architecture)
2. [Repository layout](#repository-layout)
3. [Installation](#installation)
4. [Running the system (live demo)](#running-the-system)
5. [Dataset and training](#dataset-and-training)
6. [Testing](#testing)
7. [Benchmarking](#benchmarking)
8. [Results](#results)
9. [Simulator](#simulator)
10. [Limitations](#limitations)
11. [References](#references)

---

## Architecture

```
camera ─► MediaPipe Face Landmarker (+ Pose Lite) ─► per-frame features ─► 30 s window ─► TFLite fatigue model ─┐
                                                          │                                                     ▼
                                                          └──────────────────────────────► calibrated rule engine ─► state + alerts ─► dashboard
cloud-frames path:   device ── JPEG (~61 KB) ──► Flask cloud (same pipeline) ── state ──► device
cloud-features path: device ── features (~0.5 KB) ──► Flask cloud (window + model + rules) ── state ──► device
```

* **Learned:** fatigue/drowsiness. A TensorFlow Lite classifier (alert / low-vigilant / drowsy) over 21 temporal features, trained on UTA-RLDD with the dataset's subject-independent 5-fold protocol.
* **Rule-based, per-user calibrated:** microsleep (≥ 1.2 s eye closure), distraction (head yaw/pitch or gaze off-screen ≥ 2.5 s), posture (neck inclination / head drop ≥ 5 s). UTA-RLDD has no posture or distraction labels, so these use interpretable thresholds relative to a 4-second calibration baseline.
* **Three inference paths** behind one interface (`edgefocus/offload.py`): `edge`, `cloud-frames`, `cloud-features`.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

```
edgefocus/            core package (runs on the device and in the cloud)
  landmarks.py        MediaPipe Tasks wrappers (VIDEO mode)
  features.py         per-frame features (EAR, blendshapes, head pose, gaze, posture)
  windowing.py        30 s temporal features (PERCLOS, blink rate, yawns, ...)
  classifier.py       TFLite / LiteRT interpreter wrapper
  rules.py            calibrated state machine and alerts
  engine.py           full pipeline (extract + decide)
  offload.py          edge / cloud-frames / cloud-features dispatcher
  edge_node.py        device application + dashboard server
  cloud_server.py     Flask cloud baseline (served by Waitress)
  camera_bridge.py    host webcam -> simulated Pi camera
  web/                dashboard (HTML/CSS/JS, Chart.js vendored for offline demos)
training/             windows, model comparison + TFLite export, figures, local extraction
modal_jobs/           optional cloud-batch jobs (dataset download, feature extraction)
benchmark/            benchmark harness, network probe, analysis + figures
simulator/            Dockerfiles (device + training) and netem link emulation
configs/default.yaml  all thresholds and runtime parameters
models/               MediaPipe .task files + trained TFLite model and metadata
results/              classification + benchmark results, figures (tracked in git)
tests/                pytest suite (unit + integration + privacy property)
paper/                IEEE conference paper (LaTeX source + PDF)
docs/                 architecture, simulator, dataset, demo script
```

## Installation

Requirements: Python 3.11–3.12, [Docker Desktop](https://www.docker.com/products/docker-desktop/) (for the Raspberry Pi simulator), a webcam for the live demo.

```bash
git clone https://github.com/ehtisham5618/EdgeFocus.git && cd EdgeFocus
python -m venv .venv
# Windows: .\.venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The trained model (`models/edgefocus_fatigue.tflite`) and the MediaPipe model files are in the repository, so the system runs without retraining.

> **Windows note:** do not install TensorFlow into the runtime environment if `import tensorflow` fails on your machine. MediaPipe tries to import it and will fail too. TensorFlow is only needed for retraining, which runs in a Docker image (`simulator/Dockerfile.train`).

## Running the system

### A. Simulated Raspberry Pi 4 + cloud (recommended)

```bash
docker compose up -d --build                         # 'edge' (Pi 4 envelope) + 'cloud' (Flask)
python -m edgefocus.camera_bridge --camera 0         # laptop webcam -> simulated Pi camera
```

Open **http://localhost:5000**. The dashboard shows the live state, fatigue gauge and class probabilities, eye/yawn/head-pose/posture signals, latency breakdown, CPU/RAM and **bytes sent off-device**. Use the switch at the top to move between *Edge*, *Cloud · features* and *Cloud · frames*, and shape the link with:

```bash
docker compose exec edge netem lte        # none | lan | broadband | lte | constrained
```

### B. Everything native (no Docker)

```bash
python -m edgefocus.cloud_server --port 8000                                     # terminal 1
EDGEFOCUS_CLOUD_URL=http://localhost:8000 python -m edgefocus.edge_node --source 0   # terminal 2
```

`--source` accepts a camera index, a video file, an image sequence (`clip/%05d.jpg`) or `bridge`.

### C. Real Raspberry Pi 4/5 (64-bit Raspberry Pi OS)

```bash
pip install -r requirements-edge.txt
python -m edgefocus.edge_node --source 0
```

A step-by-step live demo script is in [docs/DEMO.md](docs/DEMO.md).

## Dataset and training

UTA-RLDD (60 participants, 180 videos, ~30 h, labels alert / low-vigilant / drowsy) is **not** redistributed. See [docs/DATASET.md](docs/DATASET.md) for download (gdown, or rclone with a read-only token when Drive's quota blocks anonymous downloads), feature extraction, and training:

```bash
python -m training.extract_local --videos data/raw          # or modal run modal_jobs/extract_features.py
python training/build_windows.py
docker build -f simulator/Dockerfile.train -t edgefocus-train .
docker run --rm -v "$PWD:/repo" edgefocus-train              # train.py + make_figures.py
```

## Testing

```bash
pytest -q
```

33 tests (they pass on Windows and inside the device container) cover feature geometry (EAR/MAR, Euler angles incl. the empirically verified pitch sign, posture), temporal features (PERCLOS, blink/yawn counting, frame-rate invariance), the state machine (persistence, priorities, calibration, cooldowns), the TFLite classifier, the cloud API, the device API, and a **privacy property test**: in edge mode no network call is made and no file is written while frames are processed.

## Benchmarking

```bash
docker compose up -d --build
python -m benchmark.run_all            # full matrix (~1.5 h, laptop must be on AC power) | --quick for a smoke run
python -m benchmark.analyze            # tables + figures into results/
python scripts/sync_results.py         # push every number into README + paper
```

Frames from held-out UTA-RLDD participants are replayed closed-loop through each path: 3 repetitions × 600 frames, with all 11 (path, link) configurations interleaved in a rotated order per repetition, and medians reported. CPU sensitivity (quota 0.27/0.29/0.31/1.0 core) uses 3 interleaved repetitions × 900 frames. Every run logs per-frame latency breakdowns, bytes on the wire, predicted state, and CPU/RAM of the device process (`results/benchmark/all_runs.csv`). The frames themselves are not distributed; `modal_jobs/make_bench_sequence.py` documents exactly how they were cut. See [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Results

<!-- RESULTS:START -->
### Fatigue classifier (UTA-RLDD, subject-independent 5-fold CV, 58 participants / 158 videos / 9,493 windows per rate)

| Model | TFLite | Accuracy | Macro-F1 | ROC-AUC (OvR) | Video acc. | Drowsy-vs-alert F1 | Drowsy-vs-alert AUC |
|---|---|---|---|---|---|---|---|
| Logistic regression **(deployed)** | yes | 0.454 ± 0.021 | 0.436 | 0.643 | 0.493 | 0.656 | 0.787 |
| MLP (21-64-32-3) | yes | 0.442 ± 0.038 | 0.417 | 0.642 | 0.439 | 0.651 | 0.760 |
| Random forest | no | 0.470 ± 0.033 | 0.464 | 0.668 | 0.520 | 0.670 | 0.769 |
| Gradient boosting | no | 0.431 ± 0.023 | 0.426 | 0.623 | 0.485 | 0.660 | 0.732 |
| Logistic regression + personal baseline | yes | 0.452 | 0.446 | 0.661 | 0.493 | 0.775 | 0.841 |
| MLP (21-64-32-3) + personal baseline **(deployed, personal)** | yes | 0.527 | 0.529 | 0.717 | 0.575 | 0.788 | 0.868 |
| Random forest + personal baseline | no | 0.566 | 0.569 | 0.775 | 0.688 | 0.858 | 0.936 |
| Gradient boosting + personal baseline | no | 0.569 | 0.565 | 0.770 | 0.634 | 0.859 | 0.935 |

*Personal baseline:* the first 200 s of each participant's alert video (held out from train and test) serve as a per-user reference, following the UTA-RLDD authors' protocol. At run time it is collected during the first 200 s of a session.

Deployed artefact: `LogReg` exported as **float32** TFLite (1.5 KB, 100.0% prediction agreement with float32).

![models](results/figures/cls_models.png) ![confusion](results/figures/cls_confusion.png)

### Edge vs cloud (simulated Raspberry Pi 4B; medians of 3 interleaved repetitions × 600 frames, closed loop, host on AC power)

| Path | Network | p50 latency (ms) | p95 (ms) | FPS | Device CPU (cores) | Device RAM (MB) | Uplink (KB/frame) |
|---|---|---|---|---|---|---|---|
| Edge | — | 92 | 141 | 12.3 | 0.28 | 457 | 0.00 |
| Cloud · features | local | 100 | 149 | 11.2 | 0.28 | 457 | 0.52 |
| Cloud · features | LAN | 100 | 137 | 11.4 | 0.28 | 466 | 0.52 |
| Cloud · features | Broadband | 124 | 173 | 8.6 | 0.23 | 477 | 0.52 |
| Cloud · features | LTE | 156 | 219 | 6.3 | 0.19 | 481 | 0.52 |
| Cloud · features | Constrained | 250 | 313 | 4.0 | 0.12 | 472 | 0.52 |
| Cloud · frames | local | 37 | 47 | 30.9 | 0.16 | 469 | 61.13 |
| Cloud · frames | LAN | 44 | 61 | 23.9 | 0.14 | 457 | 61.13 |
| Cloud · frames | Broadband | 92 | 111 | 11.0 | 0.08 | 433 | 61.13 |
| Cloud · frames | LTE | 149 | 174 | 6.6 | 0.05 | 441 | 61.13 |
| Cloud · frames | Constrained | 466 | 656 | 2.0 | 0.02 | 431 | 61.13 |

![latency](results/figures/bench_latency.png) ![breakdown](results/figures/bench_breakdown.png)
![bandwidth](results/figures/bench_bandwidth.png) ![resources](results/figures/bench_resources.png)
![sensitivity](results/figures/bench_sensitivity.png)

<!-- RESULTS:END -->

## Simulator

No Raspberry Pi was available, so the device is simulated with Docker, the backup option named in the approved proposal. Wokwi only simulates microcontrollers (Arduino, Pi Pico, ESP32) and cannot run Linux, OpenCV, MediaPipe or TFLite. Full-system QEMU is too slow for meaningful timings. The device image (Debian 12, as Raspberry Pi OS) runs in two modes:

* **linux/arm64 under QEMU emulating the Pi 4's Cortex-A72:** the real aarch64 software stack, used to confirm it works and to compare its predictions with the x86 build. This caught a real deployment bug: the MediaPipe 1.2.3 aarch64 wheel needs ARMv8.1 LSE atomics and would abort on a Pi 4, so the device installs MediaPipe 0.10.18 on aarch64;
* **linux/amd64 with a Pi 4 resource envelope:** 4 pinned cores, 4 GB RAM, a netem-shaped uplink, and a CPU quota of r = 0.29 core, the speed of one Pi 4 core relative to one laptop core (Geekbench 5 single-core 232 vs ≈800). The pipeline is serial (≈1 core busy), so a quota of 4r would not slow it down at all.

Full justification, scaling factor and network profiles: [docs/SIMULATOR.md](docs/SIMULATOR.md).

## Limitations

* The device is simulated. Absolute latencies on a physical Pi 4 will differ, and the CPU scaling is a benchmark-derived estimate, reported with a sensitivity range. Benchmarks are only valid with the host on AC power (on battery the same frames took 2.4× longer); `run_all` checks this.
* UTA-RLDD labels are self-reported and describe whole 10-minute videos, so window-level accuracy is bounded by label noise.
* Posture and distraction rules have no labelled dataset in this project and are validated by unit tests and live demonstration only.
* 158 of the 180 videos (58 of 60 participants) were processed before the cloud batch budget ran out (see `results/classification/selection.json`).

## References

* R. Ghoddoosian, M. Galib, V. Athitsos, "A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection," CVPRW 2019.
* T. Soukupová, J. Čech, "Real-Time Eye Blink Detection using Facial Landmarks," CVWW 2016.
* C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," arXiv:1906.08172, 2019.
* Full list in the paper: [paper/edgefocus_paper.pdf](paper/edgefocus_paper.pdf).

## License

Code: MIT (see [LICENSE](LICENSE)). MediaPipe model files are distributed by Google under Apache-2.0. UTA-RLDD is subject to its authors' terms.
