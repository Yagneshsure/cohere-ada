"""
Cohere ADAS — Configuration loader.

Loads config.yaml and exposes it as a typed object.
Falls back to defaults if the file is missing — the system
must never crash because a config value is absent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml


DEFAULTS: dict = {
    "source": {"default": 0, "width": 1280, "height": 720, "fps_target": 30},
    "pipeline": {"queue_maxsize": 30, "drop_old_frames": True, "target_fps": 30},
    "lane": {
        "enabled": True,
        "roi_top": 0.45,
        "perspective_src": [[600, 450], [680, 450], [120, 680], [0, 680]],
        "perspective_dst": [[100, 0], [1180, 0], [1180, 720], [100, 720]],
        "poly_degree": 2,
        "smooth_history": 5,
        "min_pixels": 100,
        "departure_threshold_px": 20,
        "debounce_sec": 0.5,
        "turn_signal_active": False,
    },
    "collision": {
        "enabled": True,
        "vehicle_class": "car",
        "confidence_threshold": 0.5,
        "ahead_region": {"ymin": 0.3, "ymax": 1.0, "xmin": 0.2, "xmax": 0.8},
        "ref_height_m": 1.5,
        "ref_distance_m": 30.0,
        "meters_per_pixel_at_ref": 0.125,
        "caution_ttc": 2.5,
        "danger_ttc": 1.5,
        "clear_ttc": 4.0,
        "min_ttc": 0.3,
        "max_distance_m": 100.0,
    },
    "signs": {
        "enabled": False,
        "confidence_threshold": 0.6,
        "sign_model_path": "models/sign_classifier.onnx",
        "class_map": {},
    },
    "driver": {
        "enabled": False,
        "ear_threshold": 0.20,
        "perclos_threshold": 0.40,
        "window_sec": 10,
        "debounce_sec": 3.0,
    },
    "voice": {
        "enabled": True,
        "backend": "piper",
        "voices_dir": "voices",
        "caution_voice": "en_US-lessac-medium.onnx",
        "danger_voice": "en_US-hvc-medium.onnx",
        "info_voice": "en_US-amy-medium.onnx",
        "rate_caution": 160,
        "rate_danger": 185,
        "rate_info": 150,
        "speak_on_transition": True,
        "interrupt_on_higher_severity": True,
        "cooldown_sec": 2.0,
    },
    "alerts": {
        "severity_order": {"info": 1, "caution": 2, "danger": 3},
        "hysteresis": True,
    },
    "evaluation": {
        "test_clips_dir": "data/test_clips",
        "expected_events_file": "data/expected_events.json",
        "false_alarm_metric": "alarms_per_hour",
    },
    "logging": {"level": "INFO", "log_file": "outputs/events.jsonl", "log_video": False},
}


def _merge(base: dict, override: dict) -> dict:
    """Deep-merge override into base. Override wins."""
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


class Config:
    """Typed access to the merged configuration."""

    def __init__(self, path: str = "config.yaml"):
        self._raw: dict = dict(DEFAULTS)
        self.path = path
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return  # use defaults
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                user = yaml.safe_load(f) or {}
            self._raw = _merge(DEFAULTS, user)
        except Exception as exc:  # never crash on bad config
            import warnings
            warnings.warn(f"Failed to load {self.path}: {exc}. Using defaults.")

    def get(self, *keys, default: Any = None) -> Any:
        """Config.get('collision', 'caution_ttc') -> 2.5"""
        node = self._raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    def reload(self) -> None:
        self._load()

    def __repr__(self) -> str:
        return f"Config(path={self.path!r})"


# Module-level singleton
_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config


def reset_config() -> None:
    global _config
    _config = None