import math

import numpy as np
import pytest

from edgefocus.features import (FrameFeatures, eye_aspect_ratio, mouth_aspect_ratio,
                                pose_features, rotation_to_euler)


def eye(h_open: float) -> np.ndarray:
    # p1 (0,0) ... p4 (1,0) with symmetric lids at +/- h_open/2
    return np.array([[0, 0], [0.33, -h_open / 2], [0.66, -h_open / 2], [1, 0],
                     [0.66, h_open / 2], [0.33, h_open / 2]], dtype=float)


def test_ear_open_vs_closed():
    assert eye_aspect_ratio(eye(0.3)) == pytest.approx(0.3)
    assert eye_aspect_ratio(eye(0.02)) == pytest.approx(0.02)
    assert eye_aspect_ratio(eye(0.3)) > eye_aspect_ratio(eye(0.05))


def test_ear_degenerate_is_nan():
    assert math.isnan(eye_aspect_ratio(np.zeros((6, 2))))


def test_mar_grows_with_mouth_opening():
    def mouth(o):
        return np.array([[0, 0], [.25, -o], [.5, -o], [.75, -o], [1, 0], [.75, o], [.5, o], [.25, o]])
    assert mouth_aspect_ratio(mouth(0.4)) > mouth_aspect_ratio(mouth(0.02))


def _rot(yaw=0.0, pitch=0.0, roll=0.0):
    y, p, r = np.radians([yaw, pitch, roll])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (30, 0), (-25, 0), (0, 20), (0, -15), (20, -10)])
def test_rotation_roundtrip(yaw, pitch):
    y, p, _ = rotation_to_euler(_rot(yaw, pitch))
    assert y == pytest.approx(yaw, abs=1e-6)
    # +x rotation turns the face down; reported pitch uses "positive = up".
    assert p == pytest.approx(-pitch, abs=1e-6)


def _pose(neck_dx=0.0, head_y=100.0):
    pts = np.zeros((33, 3))
    pts[11] = [260, 300, 0]   # left shoulder (image coords)
    pts[12] = [380, 300, 0]   # right shoulder
    pts[7] = [300 + neck_dx, 180, 0]
    pts[8] = [340 + neck_dx, 180, 0]
    pts[0] = [320 + neck_dx, head_y, 0]
    return pts


def test_posture_upright_vs_forward_head():
    vis = np.ones(33)
    up = pose_features(_pose(), vis, FrameFeatures())
    fwd = pose_features(_pose(neck_dx=70), vis, FrameFeatures())
    assert up.pose_ok == 1.0
    assert up.neck_incl == pytest.approx(0.0, abs=1e-6)
    assert fwd.neck_incl > 25


def test_posture_slouch_reduces_head_drop():
    vis = np.ones(33)
    upright = pose_features(_pose(head_y=100), vis, FrameFeatures())
    slouch = pose_features(_pose(head_y=220), vis, FrameFeatures())
    assert slouch.head_drop < upright.head_drop


def test_posture_requires_visible_shoulders():
    vis = np.ones(33)
    vis[11] = 0.1
    assert pose_features(_pose(), vis, FrameFeatures()).pose_ok == 0.0
