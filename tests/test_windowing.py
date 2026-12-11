import numpy as np
import pytest

from edgefocus.features import FRAME_FEATURES
from edgefocus.windowing import WINDOW_FEATURES, RollingWindow, window_features


def synth(seconds=30.0, fps=15.0, closures=(), yawns=(), face_missing=()):
    t = np.arange(0, seconds, 1 / fps)
    cols = {k: np.zeros_like(t) for k in FRAME_FEATURES}
    cols["face_ok"][:] = 1
    cols["ear"][:] = 0.3
    cols["blink"][:] = cols["blink_l"][:] = cols["blink_r"][:] = 0.1
    for s, d in closures:
        m = (t >= s) & (t < s + d)
        cols["blink"][m] = cols["blink_l"][m] = cols["blink_r"][m] = 0.9
        cols["ear"][m] = 0.05
    for s, d in yawns:
        cols["jaw_open"][(t >= s) & (t < s + d)] = 0.8
    for s, d in face_missing:
        m = (t >= s) & (t < s + d)
        cols["face_ok"][m] = 0
        for k in FRAME_FEATURES:
            if k != "face_ok":
                cols[k][m] = np.nan
    return t, cols


def feat(vec, name):
    return vec[WINDOW_FEATURES.index(name)]


def test_vector_shape_and_finite():
    v = window_features(*synth())
    assert v.shape == (len(WINDOW_FEATURES),)
    assert np.isfinite(v).all()


def test_perclos_and_blinks():
    v = window_features(*synth(closures=[(2, 0.2), (8, 0.2), (14, 0.2), (20, 3.0)]))
    assert feat(v, "blink_rate") == pytest.approx(4 / (30 - 1 / 15) * 60, rel=0.05)
    assert feat(v, "max_closure_s") == pytest.approx(3.0, abs=0.1)
    assert feat(v, "perclos") == pytest.approx(3.6 / 30, abs=0.02)
    assert feat(v, "long_closure_frac") == pytest.approx(3.0 / 30, abs=0.02)


def test_yawn_needs_min_duration():
    short = window_features(*synth(yawns=[(5, 0.5)]))
    long_ = window_features(*synth(yawns=[(5, 3.0)]))
    assert feat(short, "yawn_rate") == 0
    assert feat(long_, "yawn_rate") > 0


def test_rate_invariance():
    a = window_features(*synth(fps=15, closures=[(10, 2.0)]))
    b = window_features(*synth(fps=5, closures=[(10, 2.0)]))
    for k in ("perclos", "max_closure_s", "long_closure_frac"):
        assert feat(a, k) == pytest.approx(feat(b, k), abs=0.05)


def test_face_missing_fraction():
    v = window_features(*synth(face_missing=[(0, 15)]))
    assert feat(v, "face_missing_frac") == pytest.approx(0.5, abs=0.02)


def test_rolling_window_keeps_duration():
    w = RollingWindow(10.0, ("a",))
    for i in range(300):
        w.push(i / 15, {"a": i})
    assert w.span() <= 10.0
    t, cols = w.arrays()
    assert cols["a"][-1] == 299 and len(t) == len(cols["a"])
