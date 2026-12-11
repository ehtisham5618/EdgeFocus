from edgefocus.features import FrameFeatures
from edgefocus.rules import StateMachine


def frame(t, **kw):
    base = dict(face_ok=1.0, blink=0.1, blink_l=0.1, blink_r=0.1, jaw_open=0.0, yaw=0.0,
                pitch=0.0, roll=0.0, gaze_x=0.0, gaze_y=0.0, face_scale=0.2, ear=0.3)
    base.update(kw)
    return FrameFeatures(t=t, **base)


def run(sm, start, seconds, fps=15, fatigue=None, **kw):
    d = None
    for i in range(int(seconds * fps)):
        d = sm.update(start + i / fps, frame(start + i / fps, **kw), fatigue)
    return d


def calibrated(cfg):
    sm = StateMachine(cfg)
    run(sm, 0, 5)
    assert sm.baseline.calibrated
    return sm


def test_normal_after_calibration(cfg):
    sm = calibrated(cfg)
    assert run(sm, 5, 3).state == "normal"


def test_microsleep_raises_drowsy_and_alert(cfg):
    sm = calibrated(cfg)
    d = run(sm, 5, 0.5, blink=0.95)
    assert d.state == "normal"           # a normal blink must not alarm
    alerts = []
    for i in range(30):
        d = sm.update(5.5 + i / 15, frame(5.5 + i / 15, blink=0.95), None)
        alerts += d.alerts
    assert d.state == "drowsy"
    assert any(a["kind"] == "microsleep" for a in alerts)


def test_distraction_requires_persistence(cfg):
    sm = calibrated(cfg)
    assert run(sm, 5, 1.0, yaw=45).state == "normal"
    assert run(sm, 6, 2.0, yaw=45).state == "distracted"
    assert run(sm, 8, 0.2, yaw=0).state == "normal"


def test_looking_down_is_distraction(cfg):
    sm = calibrated(cfg)
    assert run(sm, 5, 3.0, pitch=-35).state == "distracted"


def test_distraction_relative_to_baseline(cfg):
    sm = StateMachine(cfg)
    run(sm, 0, 5, yaw=30)                # camera placed off-axis
    assert run(sm, 5, 4, yaw=30).state == "normal"


def test_fatigue_score_needs_persistence(cfg):
    sm = calibrated(cfg)
    assert run(sm, 5, 5, fatigue=0.7).state == "normal"
    assert run(sm, 10, 6, fatigue=0.7).state == "fatigued"
    assert run(sm, 16, 11, fatigue=0.9).state == "drowsy"


def test_yawn_counted_once(cfg):
    sm = calibrated(cfg)
    run(sm, 5, 3, jaw_open=0.9)
    run(sm, 8, 1, jaw_open=0.0)
    run(sm, 9, 3, jaw_open=0.9)
    assert sm.yawn_count == 2


def test_no_face_state(cfg):
    sm = calibrated(cfg)
    d = None
    for i in range(60):
        d = sm.update(5 + i / 15, FrameFeatures(t=5 + i / 15, face_ok=0.0), None)
    assert d.state == "no_face"


def test_priority_drowsy_over_distracted(cfg):
    sm = calibrated(cfg)
    d = run(sm, 5, 3, yaw=45, blink=0.95)
    assert d.state == "drowsy"
