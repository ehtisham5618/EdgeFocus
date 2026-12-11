"""Integration tests: classifier, engine, cloud API, edge API and the privacy property."""
import json
import os

import cv2
import numpy as np
import pytest

from conftest import mediapipe_available, model_available

needs_mp = pytest.mark.skipif(not mediapipe_available(), reason="mediapipe/model files missing")
needs_model = pytest.mark.skipif(not model_available(), reason="trained TFLite model missing")


@needs_model
def test_tflite_classifier_outputs_distribution(cfg):
    from edgefocus.classifier import FatigueClassifier
    from edgefocus.windowing import WINDOW_FEATURES
    clf = FatigueClassifier(cfg["models"]["classifier"], cfg["models"]["classifier_meta"])
    assert clf.feature_names == list(WINDOW_FEATURES)
    p = clf.predict_proba(np.random.default_rng(0).random((5, len(WINDOW_FEATURES))))
    assert p.shape == (5, len(clf.classes))
    assert np.allclose(p.sum(1), 1, atol=1e-2)
    assert 0.0 <= clf.fatigue_score(p[0]) <= 1.0


@pytest.mark.skipif(not (model_available() and
                         (__import__("pathlib").Path(__file__).parents[1] / "models" /
                          "edgefocus_fatigue_personal.tflite").exists()),
                    reason="personal model missing")
def test_engine_switches_to_personal_model_after_baseline(cfg):
    from edgefocus.engine import FocusEngine
    from edgefocus.features import FrameFeatures
    eng = FocusEngine(cfg, with_vision=False)
    assert eng.personal is not None
    rng = np.random.default_rng(0)
    modes = []
    for i in range(int((eng.baseline_s + 40) * 5)):          # 5 fps of synthetic features
        t = i / 5
        ff = FrameFeatures(t=t, face_ok=1.0, ear=0.3, blink=float(rng.uniform(0, 0.3)),
                           blink_l=0.1, blink_r=0.1, jaw_open=0.0, yaw=0.0, pitch=0.0, roll=0.0,
                           gaze_x=0.0, gaze_y=0.0, mar=0.01, face_scale=0.2)
        res, _ = eng.decide(ff)
        modes.append(res["model_mode"])
    assert modes[int(60 * 5)] == "generic"
    assert modes[-1] == "personal" and res["baseline_progress"] == 1.0
    assert res["probs"] is not None and abs(sum(res["probs"]) - 1) < 1e-2
    eng.recalibrate()
    assert eng.model_mode == "generic"


@needs_mp
def test_engine_handles_frame_without_face(cfg):
    from edgefocus.engine import FocusEngine
    eng = FocusEngine(cfg)
    res = None
    for i in range(5):
        res = eng.process(np.zeros((480, 640, 3), np.uint8), i / 15)
    assert res["signals"]["face_ok"] == 0.0
    assert res["timings"]["total_ms"] > 0
    eng.close()


@needs_mp
def test_cloud_frame_and_feature_endpoints(cfg):
    from edgefocus import cloud_server
    app = cloud_server.create_app(cfg)
    c = app.test_client()
    assert c.get("/health").json["ok"]
    ok, buf = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))
    r = c.post("/v1/infer/frame", data=buf.tobytes(), headers={"X-Session": "t1", "X-Timestamp": "0.0"})
    assert r.status_code == 200 and "state" in r.json and "server_ms" in r.json["timings"]
    r = c.post("/v1/infer/features", data=json.dumps({"t": 0.1, "face_ok": 1, "blink": 0.1, "yaw": 0,
                                                       "pitch": 0}),
               headers={"X-Session": "t2", "Content-Type": "application/json"})
    assert r.status_code == 200 and r.json["state"] in ("normal", "no_face")
    assert c.post("/v1/infer/frame", data=b"not an image").status_code == 400


@needs_mp
def test_edge_mode_sends_nothing_off_device(cfg, tmp_path, monkeypatch):
    """Privacy property: in edge mode no byte goes to the network and no frame touches disk."""
    from edgefocus.offload import Inferencer
    monkeypatch.chdir(tmp_path)
    before = set(os.listdir(tmp_path))
    inf = Inferencer(cfg, mode="edge")

    def boom(*a, **k):
        raise AssertionError("network used in edge mode")
    monkeypatch.setattr(inf.session, "post", boom)
    up_total = 0
    for i in range(10):
        _, timings, up, down = inf.infer(np.zeros((480, 640, 3), np.uint8), i / 15)
        up_total += up + down
    assert up_total == 0
    assert set(os.listdir(tmp_path)) == before


@needs_mp
def test_edge_api_routes(cfg):
    from edgefocus.edge_node import EdgeNode, create_app
    node = EdgeNode(cfg, source="bridge")
    node.start()
    c = create_app(node).test_client()
    assert c.get("/").status_code == 200
    assert c.post("/api/mode", json={"mode": "cloud-frames"}).json["mode"] == "cloud-frames"
    assert c.post("/api/mode", json={"mode": "bogus"}).status_code == 400
    c.post("/api/mode", json={"mode": "edge"})
    ok, buf = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))
    assert c.post("/api/frame", data=buf.tobytes()).status_code == 204
    st = c.get("/api/state").json
    assert st["mode"] == "edge" and "perf" in st
    node.running = False
