"""
Cohere ADAS — HUD Rendering Utilities.

Draws lane polygons, vehicle bounding boxes, distance/TTC labels,
and warning banners onto the video frame using OpenCV.
"""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np

from src.types import AlertEvent, Detection, Lane, Severity


def draw_hud(
    frame: np.ndarray,
    lanes: list[Lane],
    detections: list[Detection],
    alert: Optional[AlertEvent],
    fps: float,
    latency_ms: float,
    perspective_matrix_inv: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render complete ADAS HUD onto the frame."""
    out = frame.copy()
    h, w = out.shape[:2]

    # 1. Draw lanes if available
    if len(lanes) >= 2 and perspective_matrix_inv is not None:
        try:
            out = _draw_lane_polygon(out, lanes[0], lanes[1], perspective_matrix_inv, h, w)
        except Exception:
            pass

    # 2. Draw vehicle detections & TTC
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        # Color based on TTC/danger
        color = (0, 255, 0)  # green default
        if det.ttc is not None:
            if det.ttc < 1.5:
                color = (0, 0, 255)  # red
            elif det.ttc < 2.5:
                color = (0, 165, 255)  # orange/yellow

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Label
        label_parts = [f"{det.class_name} {det.confidence:.2f}"]
        if det.depth_m is not None:
            label_parts.append(f"{det.depth_m:.1f}m")
        if det.ttc is not None:
            label_parts.append(f"TTC: {det.ttc:.1f}s")
        label = " | ".join(label_parts)

        cv2.putText(out, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 3. Draw Warning Banner (if active alert)
    if alert is not None:
        out = _draw_warning_banner(out, alert)

    # 4. Draw telemetry overlay (FPS, latency)
    telemetry = f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms"
    cv2.putText(out, telemetry, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return out


def _draw_lane_polygon(
    frame: np.ndarray, left_lane: Lane, right_lane: Lane, Minv: np.ndarray, h: int, w: int
) -> np.ndarray:
    """Project bird's-eye lane polynomial back onto camera frame."""
    ploty = np.linspace(0, h - 1, h)
    left_fit = left_lane.coeffs
    right_fit = right_lane.coeffs

    left_fitx = np.polyval(left_fit, ploty)
    right_fitx = np.polyval(right_fit, ploty)

    # Recast x and y points for cv2.fillPoly
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
    pts = np.hstack((pts_left, pts_right))

    # Warp back to original image space using inverse perspective matrix
    # (Requires inverse matrix; for now we draw directly if in camera space)
    overlay = frame.copy()
    cv2.fillPoly(overlay, np.int_(pts), (0, 255, 0))
    return cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)


def _draw_warning_banner(frame: np.ndarray, alert: AlertEvent) -> np.ndarray:
    """Draw a prominent warning banner at the top of the frame."""
    h, w = frame.shape[:2]
    banner_color = (0, 0, 255) if alert.severity == Severity.DANGER else (0, 165, 255)

    # Draw colored rectangle at top
    cv2.rectangle(frame, (0, 0), (w, 70), banner_color, -1)
    cv2.putText(
        frame,
        alert.message.upper(),
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame
