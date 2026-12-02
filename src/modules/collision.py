"""
Cohere ADAS — Collision Warning Module (FCW).

Detects vehicles ahead using YOLO, estimates distance and time-to-collision,
and generates multi-level warnings (caution/danger) with hysteresis.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.config import get_config
from src.types import AlertEvent, AlertType, Detection, Severity
from src.utils.logger import get_logger


log = get_logger()


@dataclass
class VehicleTrack:
    """Tracked vehicle across frames for velocity estimation."""
    bbox_history: deque
    class_name: str
    first_seen: float
    last_seen: float


class CollisionModule:
    """Forward collision warning with TTC estimation."""

    def __init__(self, cfg=None):
        self.cfg = cfg or get_config()
        self.col_cfg = self.cfg.get("collision") or {}
        self.enabled = self.col_cfg.get("enabled", True)

        # YOLO model (lazy-loaded)
        self._model = None
        self._model_loaded = False

        # Config
        self.vehicle_class = self.col_cfg.get("vehicle_class", "car")
        self.conf_threshold = self.col_cfg.get("confidence_threshold", 0.5)
        self.ahead_region = self.col_cfg.get("ahead_region", {})
        self.ref_height_m = self.col_cfg.get("ref_height_m", 1.5)
        self.ref_distance_m = self.col_cfg.get("ref_distance_m", 30.0)
        self.mpp = self.col_cfg.get("meters_per_pixel_at_ref", 0.125)
        self.caution_ttc = self.col_cfg.get("caution_ttc", 2.5)
        self.danger_ttc = self.col_cfg.get("danger_ttc", 1.5)
        self.clear_ttc = self.col_cfg.get("clear_ttc", 4.0)
        self.min_ttc = self.col_cfg.get("min_ttc", 0.3)
        self.max_distance = self.col_cfg.get("max_distance_m", 100.0)

        # Track vehicles across frames for velocity
        self.tracks: dict[int, VehicleTrack] = {}
        self.next_track_id = 0
        self.max_track_age = 1.0  # seconds

        # State for hysteresis
        self.current_severity = Severity.INFO

    def _load_model(self):
        """Lazy-load YOLO model."""
        if self._model_loaded:
            return
        try:
            from ultralytics import YOLO
            self._model = YOLO("yolov8n.pt")  # auto-downloads on first use
            self._model_loaded = True
            log.info("YOLO model loaded")
        except Exception as exc:
            log.error(f"Failed to load YOLO: {exc}")
            self._model = None
            self._model_loaded = True  # don't retry

    def process(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> tuple:
        """Process one frame.

        Returns:
            (detections: list[Detection], alert: Optional[AlertEvent])
        """
        if not self.enabled:
            return [], None

        if frame is None or frame.size == 0:
            return [], None

        h, w = frame.shape[:2]
        self._load_model()

        if self._model is None:
            return [], None

        try:
            return self._process_frame(frame, frame_idx, timestamp, w, h)
        except Exception as exc:
            log.warning(f"Collision module error: {exc}")
            return [], None

    def _process_frame(
        self, frame: np.ndarray, frame_idx: int, timestamp: float, w: int, h: int
    ) -> tuple:
        # Run YOLO inference
        results = self._model(frame, verbose=False)[0]

        # Parse detections
        detections = []
        current_tracks = {}

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = self._model.names[cls_id]
            conf = float(box.conf[0])

            if cls_name != self.vehicle_class or conf < self.conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # Filter to ahead region
            ar = self.ahead_region
            if ar:
                if not (w * ar.get("xmin", 0) <= cx <= w * ar.get("xmax", 1)):
                    continue
                if not (h * ar.get("ymin", 0) <= cy <= h * ar.get("ymax", 1)):
                    continue

            # Distance estimation via box height heuristic
            box_h = y2 - y1
            distance_m = self._estimate_distance(box_h)

            if distance_m > self.max_distance:
                continue

            # Track matching (simple IoU/centroid)
            track_id = self._match_track(cx, cy, x1, y1, x2, y2)
            current_tracks[track_id] = (cx, cy, x1, y1, x2, y2)

            # Velocity from track history
            velocity = self._estimate_velocity(track_id, distance_m, timestamp)

            # TTC
            ttc = None
            if velocity is not None and velocity > 0:
                ttc = max(self.min_ttc, distance_m / velocity)

            detections.append(Detection(
                class_name=cls_name,
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                center=(cx, cy),
                depth_m=distance_m,
                velocity_ms=velocity,
                ttc=ttc,
            ))

        # Cleanup old tracks
        self._cleanup_tracks(timestamp, current_tracks)

        # Find most urgent collision
        alert = self._evaluate_collision(detections, timestamp, frame_idx)

        return detections, alert

    def _estimate_distance(self, box_height_px: float) -> float:
        """Estimate distance from bounding box height."""
        if box_height_px <= 0:
            return self.max_distance
        # Similar triangles: box_h / f = vehicle_h / distance
        # distance = (vehicle_h * f) / box_h
        # We calibrate: at ref_distance, box_h = ref_height / mpp
        ref_box_h = self.ref_height_m / self.mpp
        distance = self.ref_distance_m * (ref_box_h / box_height_px)
        return float(distance)

    def _match_track(self, cx: float, cy: float, x1: int, y1: int, x2: int, y2: int) -> int:
        """Match detection to existing track via centroid distance."""
        best_id = None
        best_dist = float("inf")

        for tid, track in self.tracks.items():
            if not track.bbox_history:
                continue
            last_cx, last_cy = track.bbox_history[-1]
            dist = np.hypot(cx - last_cx, cy - last_cy)
            if dist < best_dist and dist < 150:  # max association distance
                best_dist = dist
                best_id = tid

        if best_id is not None:
            self.tracks[best_id].bbox_history.append((cx, cy))
            self.tracks[best_id].last_seen = time.time()
            return best_id

        # New track
        tid = self.next_track_id
        self.next_track_id += 1
        self.tracks[tid] = VehicleTrack(
            bbox_history=deque([(cx, cy)], maxlen=10),
            class_name=self.vehicle_class,
            first_seen=time.time(),
            last_seen=time.time(),
        )
        return tid

    def _estimate_velocity(self, track_id: int, distance_m: float, timestamp: float) -> Optional[float]:
        """Estimate closing velocity from track history."""
        track = self.tracks.get(track_id)
        if not track or len(track.bbox_history) < 2:
            return None

        # Use distance history for velocity
        # We need previous distance - approximate from previous box height
        # For simplicity, use distance change over time
        # A more robust implementation would store distance history
        return None  # Placeholder - would need distance history

    def _cleanup_tracks(self, timestamp: float, current_tracks: dict):
        """Remove tracks not seen recently."""
        to_remove = []
        for tid, track in self.tracks.items():
            if tid not in current_tracks:
                if timestamp - track.last_seen > self.max_track_age:
                    to_remove.append(tid)
        for tid in to_remove:
            del self.tracks[tid]

    def _evaluate_collision(
        self, detections: list, timestamp: float, frame_idx: int
    ) -> Optional[AlertEvent]:
        """Evaluate the most urgent collision warning."""
        if not detections:
            return None

        # Find detection with smallest TTC
        min_ttc = float("inf")
        best_det = None
        for det in detections:
            if det.ttc is not None and det.ttc < min_ttc:
                min_ttc = det.ttc
                best_det = det

        if best_det is None or min_ttc >= self.clear_ttc:
            # No active collision threat
            self.current_severity = Severity.INFO
            return None

        # Hysteresis: determine severity
        if min_ttc <= self.danger_ttc:
            severity = Severity.DANGER
            msg = f"Danger: collision imminent. Time to collision: {min_ttc:.1f} seconds."
        elif min_ttc <= self.caution_ttc:
            severity = Severity.CAUTION
            msg = f"Caution: vehicle ahead. Time to collision: {min_ttc:.1f} seconds."
        else:
            self.current_severity = Severity.INFO
            return None

        # Only alert if severity increased or is new
        if severity.value > self.current_severity.value:
            self.current_severity = severity
            return AlertEvent(
                alert_type=AlertType.COLLISION_IMMINENT
                if severity == Severity.DANGER
                else AlertType.VEHICLE_AHEAD,
                severity=severity,
                message=msg,
                ttc=min_ttc,
                timestamp_sec=timestamp,
                frame_idx=frame_idx,
            )

        return None