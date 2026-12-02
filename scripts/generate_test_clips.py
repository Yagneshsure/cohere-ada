"""
Cohere ADAS — Synthetic Test Clip Generator.

Generates test MP4 videos with known ground truth for the evaluation harness.
"""

from __future__ import annotations

import os
import cv2
import numpy as np


def generate_clips(output_dir: str = "data/test_clips"):
    os.makedirs(output_dir, exist_ok=True)
    fps = 30
    width, height = 1280, 720

    # 1. Normal driving clip
    path_normal = os.path.join(output_dir, "normal.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path_normal, fourcc, fps, (width, height))

    print(f"Generating {path_normal}...")
    for i in range(fps * 5):  # 5 seconds
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Draw road asphalt
        frame[:] = (50, 50, 50)
        # Draw sky
        frame[:height // 2, :] = (120, 100, 80)
        # Draw lane lines
        cv2.line(frame, (450, height // 2), (200, height), (255, 255, 255), 5)
        cv2.line(frame, (830, height // 2), (1080, height), (255, 255, 255), 5)
        out.write(frame)
    out.release()
    print("Generated normal.mp4 successfully.")


if __name__ == "__main__":
    generate_clips()
