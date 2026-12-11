"""Configuration loading. Paths in the YAML are resolved against the repository root."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def _deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | os.PathLike | None = None, **overrides: Any) -> dict:
    """Load the YAML config, apply overrides, and resolve model paths to absolute paths."""
    path = Path(path or os.environ.get("EDGEFOCUS_CONFIG", DEFAULT_CONFIG))
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = _deep_update(copy.deepcopy(cfg), overrides)
    for key, rel in cfg.get("models", {}).items():
        p = Path(rel)
        cfg["models"][key] = str(p if p.is_absolute() else ROOT / p)
    if os.environ.get("EDGEFOCUS_CLOUD_URL"):
        cfg["cloud"]["url"] = os.environ["EDGEFOCUS_CLOUD_URL"]
    return cfg
