"""
Cohere ADAS — Geometry utilities.

Perspective transform (bird's-eye view) and polynomial fitting
are the core of monocular lane detection. These functions are
pure, testable, and have no OpenCV dependencies beyond basic ops.
"""

from __future__ import annotations

import numpy as np


def compute_perspective_matrix(src: list, dst: list) -> np.ndarray:
    """Compute the 3x3 homography matrix mapping src -> dst.

    Args:
        src: 4 source points [[x,y], ...]
        dst: 4 destination points [[x,y], ...]

    Returns:
        3x3 numpy array (float32)
    """
    src_arr = np.array(src, dtype=np.float32)
    dst_arr = np.array(dst, dtype=np.float32)
    return cv2.getPerspectiveTransform(src_arr, dst_arr)


def warp_perspective(
    image: np.ndarray,
    matrix: np.ndarray,
    dsize: tuple = (1280, 720),
) -> np.ndarray:
    """Apply the perspective warp to get a bird's-eye view."""
    return cv2.warpPerspective(image, matrix, dsize)


def find_lane_pixels(
    birdseye_gray: np.ndarray,
    n_windows: int = 9,
    margin: int = 100,
    minpix: int = 50,
) -> tuple:
    """Sliding-window search for left/right lane pixels in bird's-eye view.

    Returns:
        (leftx, lefty, rightx, righty) pixel arrays, or (None,None,None,None)
        if not enough pixels found.
    """
    h, w = birdseye_gray.shape
    # Threshold to isolate lane markings (bright pixels on dark road)
    _, binary = cv2.threshold(birdseye_gray, 160, 255, cv2.THRESH_BINARY)

    # Starting positions: bottom half, split at midpoint
    midpoint = w // 2
    bottom = binary[int(h * 0.5):, :]

    # Histogram of bottom half to find lane starting x
    histogram = np.sum(bottom, axis=0)

    leftx_current = int(np.argmax(histogram[:midpoint]))
    rightx_current = int(np.argmax(histogram[midpoint:]) + midpoint)

    leftx, lefty = [], []
    rightx, righty = [], []

    window_height = h // n_windows

    for window in range(n_windows):
        win_y_low = h - (window + 1) * window_height
        win_y_high = h - window * window_height

        # Left window
        lx_low = max(0, leftx_current - margin)
        lx_high = min(w, leftx_current + margin)
        left_window = binary[win_y_low:win_y_high, lx_low:lx_high]
        left_pts = np.where(left_window > 0)
        if len(left_pts[0]) >= minpix:
            leftx_current = int(np.mean(left_pts[1]) + lx_low)
            leftx.extend((left_pts[1] + lx_low).tolist())
            lefty.extend((left_pts[0] + win_y_low).tolist())

        # Right window
        rx_low = max(0, rightx_current - margin)
        rx_high = min(w, rightx_current + margin)
        right_window = binary[win_y_low:win_y_high, rx_low:rx_high]
        right_pts = np.where(right_window > 0)
        if len(right_pts[0]) >= minpix:
            rightx_current = int(np.mean(right_pts[1]) + rx_low)
            rightx.extend((right_pts[1] + rx_low).tolist())
            righty.extend((right_pts[0] + win_y_low).tolist())

    if len(leftx) < minpix or len(rightx) < minpix:
        return None, None, None, None
    return np.array(leftx), np.array(lefty), np.array(rightx), np.array(righty)


def fit_lane_polynomial(leftx, lefty, rightx, righty, degree: int = 2) -> tuple:
    """Fit a polynomial to left and right lane pixels.

    Returns:
        (left_coeffs, right_coeffs) as numpy arrays, or (None, None) on failure.
    """
    try:
        left_coeffs = np.polyfit(lefty, leftx, degree)
        right_coeffs = np.polyfit(righty, rightx, degree)
        return left_coeffs, right_coeffs
    except (np.linalg.LinAlgError, ValueError):
        return None, None


def lane_points_at_y(coeffs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Evaluate polynomial at given y values. Returns x values."""
    return np.polyval(coeffs, ys)


def compute_lane_offset(left_coeffs, right_coeffs, birdseye_w: int) -> float:
    """Compute ego vehicle's offset from lane center (pixels).

    Positive = ego is right of center; negative = left.
    """
    y_eval = 720  # bottom of bird's-eye view
    left_x = np.polyval(left_coeffs, y_eval)
    right_x = np.polyval(right_coeffs, y_eval)
    lane_center = (left_x + right_x) / 2.0
    ego_x = birdseye_w / 2.0
    return ego_x - lane_center


def is_crossing_lane(ego_x: float, lane_x: float, threshold_px: float) -> bool:
    """Check if ego position has crossed a lane line."""
    return abs(ego_x - lane_x) < threshold_px


# Lazy import to avoid hard dependency at module load
try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None