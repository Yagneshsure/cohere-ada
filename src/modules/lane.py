"""
Cohere ADAS — Lane Detection Module.

Detects lane markings, fits polynomial curves in bird's-eye view,
and detects lane departures with debounce.

Outputs: list[Lane] + optional AlertEvent for departure warnings.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.config import get_config
from src.types import AlertEvent, AlertType, Lane, Severity
from src.utils.geometry import (
    compute_perspective_matrix,
    find_lane_pixels,
    fit_lane_polynomial,
    compute_lane_offset,
    is_crossing_lane,
    warp_perspective,
)
from src.utils.logger import get_logger


log = get_logger()


@dataclass
class LaneState:
    """Persistent state for temporal smoothing and departure debounce."""
    left_coeffs: Optional[np.ndarray] = None
    right_coeffs: Optional[np.ndarray] = None
    left_history: list = None
    right_history: list = None
    last_cross_left: float = 0.0
    last_cross_right: float = 0.0
    departure_active: bool = False

    def __post_init__(self):
        self.left_history = []
        self.right_history = []


class LaneModule:
    """Lane detection with lane-departure warning."""

    def __init__(self, cfg=None):
        self.cfg = cfg or get_config()
        self.lane_cfg = self.cfg.get("lane") or {}
        self.enabled = self.lane_cfg.get("enabled", True)

        # Perspective transform matrices
        src = self.lane_cfg.get("perspective_src")
        dst = self.lane_cfg.get("perspective_dst")
        self.M = None
        if src and dst:
            self.M = compute_perspective_matrix(src, dst)

        # State for smoothing + debounce
        self.state = LaneState()

        # Config values
        self.roi_top = self.lane_cfg.get("roi_top", 0.45)
        self.poly_degree = self.lane_cfg.get("poly_degree", 2)
        self.smooth_history = self.lane_cfg.get("smooth_history", 5)
        self.min_pixels = self.lane_cfg.get("min_pixels", 100)
        self.departure_threshold = self.lane_cfg.get("departure_threshold_px", 20)
        self.debounce_sec = self.lane_cfg.get("debounce_sec", 0.5)

    def process(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> tuple:
        """Process one frame.

        Returns:
            (lanes: list[Lane], alert: Optional[AlertEvent])
        """
        if not self.enabled:
            return [], None

        if frame is None or frame.size == 0:
            return [], None

        h, w = frame.shape[:2]
        try:
            return self._process_frame(frame, frame_idx, timestamp, w, h)
        except Exception as exc:
            log.warning(f"Lane module error: {exc}")
            return [], None

    def _process_frame(
        self, frame: np.ndarray, frame_idx: int, timestamp: float, w: int, h: int
    ) -> tuple:
        # 1. ROI crop — lanes are in the bottom portion
        roi_y = int(h * self.roi_top)
        roi = frame[roi_y:h, :]

        # 2. Grayscale + color filter for lane markings
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Enhance white/yellow lanes
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, (0, 0, 180), (180, 60, 255))
        yellow_mask = cv2.inRange(hsv, (15, 80, 80), (35, 255, 255))
        color_mask = cv2.bitwise_or(white_mask, yellow_mask)
        gray = cv2.bitwise_and(gray, gray, mask=color_mask)

        # 3. Perspective warp to bird's-eye view
        if self.M is None:
            return [], None
        birdseye = warp_perspective(gray, self.M, dsize=(w, h))

        # 4. Find lane pixels via sliding windows
        leftx, lefty, rightx, righty = find_lane_pixels(
            birdseye, minpix=self.min_pixels
        )

        if leftx is None or rightx is None:
            return [], None

        # 5. Polynomial fit
        left_coeffs, right_coeffs = fit_lane_polynomial(
            leftx, lefty, rightx, righty, self.poly_degree
        )
        if left_coeffs is None or right_coeffs is None:
            return [], None

        # 6. Temporal smoothing (average over history)
        self.state.left_history.append(left_coeffs)
        self.state.right_history.append(right_coeffs)
        if len(self.state.left_history) > self.smooth_history:
            self.state.left_history.pop(0)
            self.state.right_history.pop(0)

        left_avg = np.mean(self.state.left_history, axis=0)
        right_avg = np.mean(self.state.right_history, axis=0)

        # 7. Confidence based on pixel count
        left_conf = min(1.0, len(leftx) / 500.0)
        right_conf = min(1.0, len(rightx) / 500.0)

        lanes = [
            Lane(coeffs=left_avg.tolist(), confidence=left_conf, pixels=len(leftx)),
            Lane(coeffs=right_avg.tolist(), confidence=right_conf, pixels=len(rightx)),
        ]

        # 8. Lane departure check
        alert = self._check_departure(left_avg, right_avg, w, timestamp, frame_idx)

        return lanes, alert

    def _check_departure(
        self, left_coeffs, right_coeffs, w: int, timestamp: float, frame_idx: int
    ) -> Optional[AlertEvent]:
        """Check if ego vehicle is crossing a lane line."""
        # Ego position in bird's-eye view (center bottom)
        ego_x = w / 2.0

        # Evaluate lane lines at bottom of bird's-eye view (y = h)
        y_eval = 720  # matching warp output height
        left_x = np.polyval(left_coeffs, y_eval)
        right_x = np.polyval(right_coeffs, y_eval)

        # Distance from ego to each lane line
        dist_left = abs(ego_x - left_x)
        dist_right = abs(ego_x - right_x)

        alert = None
        now = timestamp

        # Left lane departure
        if dist_left < self.departure_threshold:
            if now - self.state.last_cross_left > self.debounce_sec:
                self.state.last_cross_left = now
                alert = AlertEvent(
                    alert_type=AlertType.LANE_DEPARTURE_LEFT,
                    severity=Severity.CAUTION,
                    message="Warning: lane departure to the left.",
                    side="left",
                    timestamp_sec=now,
                    frame_idx=frame_idx,
                )
        else:
            self.state.last_cross_left = 0.0

        # Right lane departure
        if dist_right < self.departure_threshold:
            if now - self.state.last_cross_right > self.debounce_sec:
                self.state.last_cross_right = now
                if alert is None:  # don't double-alert if both sides somehow trigger
                    alert = AlertEvent(
                        alert_type=AlertType.LANE_DEPARTURE_RIGHT,
                        severity=Severity.CAUTION,
                        message="Warning: lane departure to the right.",
                        side="right",
                        timestamp_sec=now,
                        frame_idx=frame_idx,
                    )
        else:
            self.state.last_cross_right = 0.0

        return alert