# System architecture

```mermaid
flowchart LR
  subgraph DEV["Edge device: Raspberry Pi 4B (simulated)"]
    CAM["Camera<br/>(Pi Camera / USB, or camera bridge)"] --> CAP["Capture<br/>640x480 @ 15 fps"]
    CAP --> LM["MediaPipe Face Landmarker<br/>478 pts + 52 blendshapes + pose matrix<br/>MediaPipe Pose Lite (every 2nd frame)"]
    LM --> FF["Per-frame features (19)<br/>EAR, blink, jaw, MAR, yaw/pitch/roll,<br/>gaze, face scale, neck angle, head drop"]
    FF --> WIN["30 s rolling window<br/>21 temporal features<br/>(PERCLOS, blink rate, yawns, head motion...)"]
    WIN --> TFL["TFLite fatigue classifier<br/>alert / low-vigilant / drowsy"]
    FF --> RULES["Rule engine + calibration<br/>microsleep, distraction, posture"]
    TFL --> RULES
    RULES --> UI["Local dashboard + alerts<br/>(state, signals, perf, privacy view)"]
  end
  subgraph CLOUD["Cloud baseline: Flask on laptop"]
    API["/v1/infer/frame<br/>/v1/infer/features"] --> SAME["Same EdgeFocus pipeline<br/>per client session"]
  end
  CAP -. "cloud-frames: JPEG ~60 KB/frame" .-> API
  FF -. "cloud-features: ~0.5 KB/frame" .-> API
  SAME -. "state JSON" .-> UI
  NET["tc netem link<br/>LAN / broadband / LTE / constrained"] --- API
```

## Components

| Module | Responsibility |
|---|---|
| `edgefocus/landmarks.py` | MediaPipe Tasks (Face Landmarker with blendshapes and transformation matrix, Pose Landmarker Lite) in VIDEO mode, so landmarks are tracked rather than re-detected every frame |
| `edgefocus/features.py` | Per-frame geometry: EAR (Soukupová & Čech), inner-lip MAR, Euler angles from the facial transformation matrix (pitch sign verified empirically), iris-based gaze offset, neck inclination / shoulder tilt / head drop from pose |
| `edgefocus/windowing.py` | Time-based window statistics, invariant to frame rate: PERCLOS, blink rate and duration, long closures, yawns per minute, head-pose statistics and angular velocity, gaze variability, face-missing fraction |
| `edgefocus/classifier.py` | LiteRT/TFLite interpreter wrapper (falls back to `tflite_runtime` or TensorFlow). Standardisation is inside the model |
| `edgefocus/rules.py` | Calibrated state machine. Every state must persist (microsleep 1.2 s, distraction 2.5 s, posture 5 s, fatigue 10 s) before it is raised. Priority drowsy > distracted > bad posture > fatigued > normal. Alerts have a cooldown |
| `edgefocus/engine.py` | `extract()` (vision) and `decide()` (temporal logic), split so the cloud can take over either half |
| `edgefocus/offload.py` | `edge`, `cloud-frames`, `cloud-features` paths, shared by the app and the benchmark |
| `edgefocus/edge_node.py` | Device application: capture thread, latest-frame-wins processing loop, Flask API, MJPEG and SSE for the dashboard |
| `edgefocus/cloud_server.py` | Flask cloud baseline served by Waitress, one engine per client session |
| `edgefocus/camera_bridge.py` | Host-side webcam → simulated-camera bridge (Docker Desktop cannot pass USB cameras) |
| `edgefocus/web/` | Dashboard (vanilla JS + Chart.js, works offline) |

## Why a hybrid of learned model and rules

UTA-RLDD labels only alertness (alert / low-vigilant / drowsy). Fatigue is
therefore learned from it, under the dataset's subject-independent 5-fold
protocol. Posture and distraction have no labels in the dataset, so they use
interpretable thresholds on head pose, gaze and shoulder/neck geometry, measured
relative to a per-user baseline captured during calibration. Safety-critical
eye closure (microsleep) is a direct rule, so it does not wait for the 30 s
classifier window.

## Privacy

* In `edge` mode no frame or feature leaves the device. Only the state and
  telemetry are served to the local dashboard. A test (`tests/test_system.py`)
  asserts that no network call is made and no file is written while frames are
  processed.
* No frame is ever written to disk by the runtime. Training stores only
  numeric features.
* The dashboard's privacy view replaces the video with the landmark skeleton.

## Data flow per frame (edge mode)

1. Capture (or bridge push) → latest frame slot (older frames are dropped, so latency never accumulates)
2. Face landmarks (~14 ms on the laptop) and pose landmarks on every 2nd frame
3. Per-frame features (< 1 ms) → rolling 30 s window
4. Once per second, after ≥ 10 s of history: window vector → TFLite → class probabilities → fatigue score = Σ p·severity
5. Rule engine → state, reasons, alerts → dashboard (SSE, 4 Hz)
