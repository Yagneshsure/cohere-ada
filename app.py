"""
Cohere ADAS — Gradio Web Demo App.

Designed for easy deployment on Hugging Face Spaces.
Upload a dashcam video and run the ADAS pipeline in the browser.
"""

from __future__ import annotations

import os
import tempfile
import cv2
import gradio as gr

from src.config import get_config
from src.fusion import FusionEngine
from src.modules.collision import CollisionModule
from src.modules.lane import LaneModule
from src.utils.draw import draw_hud


def process_video_demo(video_path: str):
    """Process uploaded video with ADAS pipeline and return annotated video."""
    if not video_path or not os.path.exists(video_path):
        return None

    cfg = get_config()
    lane_mod = LaneModule(cfg)
    col_mod = CollisionModule(cfg)
    fusion = FusionEngine(cfg)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Output temp file
    output_fd, output_path = tempfile.mkstemp(suffix=".mp4")
    os.close(output_fd)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps

        # Run modules
        lanes, lane_alert = lane_mod.process(frame, frame_idx, timestamp)
        detections, col_alert = col_mod.process(frame, frame_idx, timestamp)

        # Fusion
        alert = fusion.fuse(lanes, detections, frame_idx, timestamp)
        if lane_alert:
            alert = fusion.inject_lane_alert(lane_alert, timestamp, frame_idx)

        # Render HUD
        annotated = draw_hud(frame, lanes, detections, alert, fps=fps, latency_ms=15.0)
        out.write(annotated)
        frame_idx += 1

    cap.release()
    out.release()
    return output_path


# Gradio Interface
demo = gr.Interface(
    fn=process_video_demo,
    inputs=gr.Video(label="Upload Dashcam Video (.mp4)"),
    outputs=gr.Video(label="Cohere ADAS Processed Output"),
    title="Cohere — Real-Time Monocular ADAS",
    description="Production-style Advanced Driver Assistance System. Detects lanes, vehicles, and triggers collision warnings with hysteresis and debounce.",
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
