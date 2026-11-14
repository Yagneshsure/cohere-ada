"""
Cohere ADAS — Core types.

These are the ONLY data structures that cross module boundaries.
Every module emits Detection / AlertEvent objects; the fusion layer
consumes them. Keeping types centralized prevents interface drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Severity(str, Enum):
    """Alert severity. Higher = more urgent.

    Order matters: fusion uses this to decide whether to interrupt
    an in-progress voice announcement.
    """
    INFO = "info"
    CAUTION = "caution"
    DANGER = "danger"


class AlertType(str, Enum):
    """Every kind of warning the system can produce."""
    LANE_DEPARTURE_LEFT = "lane_departure_left"
    LANE_DEPARTURE_RIGHT = "lane_departure_right"
    COLLISION_IMMINENT = "collision_imminent"
    VEHICLE_AHEAD = "vehicle_ahead"
    VEHICLE_MERGE = "vehicle_merge"
    SPEED_LIMIT = "speed_limit"
    DROWSINESS = "drowsiness"
    SYSTEM_ACTIVE = "system_active"


@dataclass
class Lane:
    """A fitted lane line in the bird's-eye view."""
    coeffs: list          # polynomial coefficients [a, b, c] for y = a*x^2 + b*x + c
    confidence: float     # 0..1, how good the fit was
    pixels: int           # number of pixels used in the fit


@dataclass
class Detection:
    """A single detected object from any module."""
    class_name: str
    bbox: tuple           # (x1, y1, x2, y2) in frame pixels
    confidence: float
    center: tuple         # (cx, cy)
    depth_m: Optional[float] = None      # estimated distance, meters
    velocity_ms: Optional[float] = None  # closing speed, m/s
    ttc: Optional[float] = None           # time to collision, seconds
    extra: dict = field(default_factory=dict)


@dataclass
class AlertEvent:
    """An alert emitted by the fusion layer.

    The voice announcer subscribes to these. It only speaks on
    transitions (state changes), never on every frame.
    """
    alert_type: AlertType
    severity: Severity
    message: str           # human-readable, e.g. "Warning: lane departure to the left."
    side: Optional[str] = None   # "left" | "right" | None
    ttc: Optional[float] = None  # seconds, for collision warnings
    speed_limit: Optional[int] = None
    timestamp_sec: float = 0.0
    frame_idx: int = 0

    def __lt__(self, other: "AlertEvent") -> bool:
        """Order by severity so we can pick the most urgent."""
        order = {Severity.INFO: 1, Severity.CAUTION: 2, Severity.DANGER: 3}
        return order[self.severity] < order[other.severity]


@dataclass
class FrameResult:
    """Everything produced for a single frame. Passed from inference
    threads to the output/render thread."""
    frame_idx: int
    timestamp_sec: float
    lanes: list           # list[Lane]
    detections: list      # list[Detection]
    alert: Optional[AlertEvent] = None
    fps: float = 0.0
    latency_ms: float = 0.0