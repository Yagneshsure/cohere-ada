"""
Cohere ADAS — Fusion & Alert State Machine.

Combines outputs from all modules into a single coherent alert.
Implements hysteresis, debounce, and transition detection for
the voice announcer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.config import get_config
from src.types import AlertEvent, AlertType, Detection, Lane, Severity
from src.utils.logger import get_logger


log = get_logger()


@dataclass
class AlertState:
    """Persistent alert state for hysteresis and transitions."""
    active_alert: Optional[AlertEvent] = None
    alert_start_time: float = 0.0
    last_alert_type: Optional[str] = None
    # Hysteresis: clear at higher threshold than warn
    caution_ttc: float = 2.5
    danger_ttc: float = 1.5
    clear_ttc: float = 4.0


class FusionEngine:
    """Fuses module outputs and manages alert state machine."""

    def __init__(self, cfg=None):
        self.cfg = cfg or get_config()
        self.alerts_cfg = self.cfg.get("alerts") or {}
        self.hysteresis = self.alerts_cfg.get("hysteresis", True)

        self.state = AlertState()
        self.state.caution_ttc = self.alerts_cfg.get("caution_ttc", 2.5)
        self.state.danger_ttc = self.alerts_cfg.get("danger_ttc", 1.5)
        self.state.clear_ttc = self.alerts_cfg.get("clear_ttc", 4.0)

        # Module enables
        self.lane_enabled = self.cfg.get("lane", "enabled", True)
        self.collision_enabled = self.cfg.get("collision", "enabled", True)
        self.signs_enabled = self.cfg.get("signs", "enabled", False)
        self.driver_enabled = self.cfg.get("driver", "enabled", False)

    def fuse(
        self,
        lanes: list[Lane],
        detections: list[Detection],
        frame_idx: int,
        timestamp: float,
    ) -> Optional[AlertEvent]:
        """Fuse all module outputs into a single alert.

        Priority: DANGER > CAUTION > INFO
        Hysteresis: warn at low threshold, clear at high.
        """
        candidates = []

        # 1. Collision warnings (highest priority when imminent)
        if self.collision_enabled:
            alert = self._evaluate_collision(detections, timestamp, frame_idx)
            if alert:
                candidates.append(alert)

        # 2. Lane departure
        if self.lane_enabled:
            alert = self._evaluate_lane_departure(lanes, timestamp, frame_idx)
            if alert:
                candidates.append(alert)

        # 3. Sign recognition (info level)
        if self.signs_enabled:
            alert = self._evaluate_signs(detections, timestamp, frame_idx)
            if alert:
                candidates.append(alert)

        # 4. Driver monitoring
        if self.driver_enabled:
            alert = self._evaluate_driver(detections, timestamp, frame_idx)
            if alert:
                candidates.append(alert)

        # Pick most severe
        if not candidates:
            return self._maybe_clear(timestamp, frame_idx)

        # Sort by severity (danger > caution > info)
        severity_rank = {"danger": 3, "caution": 2, "info": 1}
        candidates.sort(key=lambda a: severity_rank.get(a.severity.value, 0), reverse=True)
        best = candidates[0]

        # Hysteresis check
        return self._apply_hysteresis(best, timestamp, frame_idx)

    def _evaluate_collision(
        self, detections: list[Detection], timestamp: float, frame_idx: int
    ) -> Optional[AlertEvent]:
        """Already evaluated in collision module, but we can re-check for fusion."""
        # The collision module already does TTC evaluation
        # Here we just pass through if it's the most urgent
        for det in detections:
            if det.ttc is not None and det.ttc <= self.state.danger_ttc:
                return AlertEvent(
                    alert_type=AlertType.COLLISION_IMMINENT,
                    severity=Severity.DANGER,
                    message=f"Danger: collision imminent. Time to collision: {det.ttc:.1f} seconds.",
                    ttc=det.ttc,
                    timestamp_sec=timestamp,
                    frame_idx=frame_idx,
                )
            elif det.ttc is not None and det.ttc <= self.state.caution_ttc:
                return AlertEvent(
                    alert_type=AlertType.VEHICLE_AHEAD,
                    severity=Severity.CAUTION,
                    message=f"Caution: vehicle ahead. Time to collision: {det.ttc:.1f} seconds.",
                    ttc=det.ttc,
                    timestamp_sec=timestamp,
                    frame_idx=frame_idx,
                )
        return None

    def _evaluate_lane_departure(
        self, lanes: list[Lane], timestamp: float, frame_idx: int
    ) -> Optional[AlertEvent]:
        """Lane departure alerts come from the lane module.
        Here we just check if any lane has a departure alert pending.
        The lane module already emits these via its process() return.
        """
        # The lane module returns alert directly in its process()
        # This is a placeholder - actual alert is passed through frame result
        return None

    def _evaluate_signs(
        self, detections: list[Detection], timestamp: float, frame_idx: int
    ) -> Optional[AlertEvent]:
        """Sign recognition alerts."""
        # Look for sign detections
        for det in detections:
            if det.class_name.startswith("sign_"):
                speed = det.extra.get("speed_limit")
                if speed:
                    return AlertEvent(
                        alert_type=AlertType.SPEED_LIMIT,
                        severity=Severity.INFO,
                        message=f"Speed limit {speed}.",
                        speed_limit=speed,
                        timestamp_sec=timestamp,
                        frame_idx=frame_idx,
                    )
        return None

    def _evaluate_driver(
        self, detections: list[Detection], timestamp: float, frame_idx: int
    ) -> Optional[AlertEvent]:
        """Driver monitoring alerts."""
        # Would come from driver module
        return None

    def _apply_hysteresis(
        self, alert: AlertEvent, timestamp: float, frame_idx: int
    ) -> Optional[AlertEvent]:
        """Apply hysteresis: only alert on entering danger zone,
        clear when exiting clear zone."""
        if not self.hysteresis:
            self.state.active_alert = alert
            return alert

        curr = self.state.active_alert

        # If we have an active alert, check if we should clear it
        if curr is not None:
            # Get current TTC if available
            current_ttc = alert.ttc if alert.ttc else float("inf")

            # Clear if TTC improved beyond clear threshold
            if current_ttc >= self.state.clear_ttc:
                self.state.active_alert = None
                self.state.last_alert_type = curr.alert_type.value
                return None  # cleared, no new alert

            # If severity increased, upgrade
            severity_rank = {"danger": 3, "caution": 2, "info": 1}
            if severity_rank.get(alert.severity.value, 0) > severity_rank.get(curr.severity.value, 0):
                self.state.active_alert = alert
                return alert

            # Same severity - don't re-alert (transition handled by voice)
            return None

        # No active alert - check if we should activate
        if alert.severity in (Severity.CAUTION, Severity.DANGER):
            self.state.active_alert = alert
            self.state.alert_start_time = timestamp
            self.state.last_alert_type = alert.alert_type.value
            return alert

        return None

    def _maybe_clear(self, timestamp: float, frame_idx: int) -> Optional[AlertEvent]:
        """No candidates - check if we should clear active alert."""
        if self.state.active_alert is not None:
            # We don't emit a "clear" event, just clear internal state
            self.state.active_alert = None
        return None

    def inject_lane_alert(self, alert: AlertEvent, timestamp: float, frame_idx: int) -> Optional[AlertEvent]:
        """Inject an alert from the lane module (bypasses collision evaluation)."""
        candidates = [alert]
        if candidates:
            best = candidates[0]
            return self._apply_hysteresis(best, timestamp, frame_idx)
        return None