import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def cfg():
    from edgefocus.config import load_config
    return load_config()


def model_available() -> bool:
    return (ROOT / "models" / "edgefocus_fatigue.tflite").exists()


def mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        return False
    return (ROOT / "models" / "face_landmarker.task").exists()
