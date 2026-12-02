"""
Cohere ADAS — Threaded Producer-Consumer Pipeline.

Decouples camera/video reading (producer) from CV inference (consumer)
using a bounded queue. Drops old frames under heavy load so the camera
never blocks or lags behind real time.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import cv2
import numpy as np

from src.config import get_config
from src.utils.logger import get_logger


log = get_logger()


class VideoPipeline:
    """Threaded video capture and processing pipeline."""

    def __init__(self, source: int | str = 0, cfg=None):
        self.cfg = cfg or get_config()
        self.source = source
        self.pipe_cfg = self.cfg.get("pipeline") or {}

        self.maxsize = self.pipe_cfg.get("queue_maxsize", 30)
        self.drop_frames = self.pipe_cfg.get("drop_old_frames", True)

        self.frame_queue: queue.Queue = queue.Queue(maxsize=self.maxsize)
        self.running = False
        self.producer_thread: Optional[threading.Thread] = None

        self.cap: Optional[cv2.VideoCapture] = None

    def start(self):
        """Start the capture producer thread."""
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        self.running = True
        self.producer_thread = threading.Thread(target=self._producer_loop, daemon=True)
        self.producer_thread.start()
        log.info(f"Video pipeline started (source={self.source})")

    def _producer_loop(self):
        """Continuously grab frames from camera/video and push to queue."""
        frame_idx = 0
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                # End of video file — loop or break
                # For demo, loop video if it's a file
                if isinstance(self.source, str):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            timestamp = time.time()
            item = (frame_idx, timestamp, frame)

            if self.frame_queue.full():
                if self.drop_frames:
                    try:
                        self.frame_queue.get_nowait()  # drop oldest
                    except queue.Empty:
                        pass
                try:
                    self.frame_queue.put(item, timeout=0.01)
                except queue.Full:
                    pass
            else:
                try:
                    self.frame_queue.put_nowait(item)
                except queue.Full:
                    pass

            frame_idx += 1

        self.running = False

    def get_frame(self, timeout: float = 0.1) -> Optional[tuple[int, float, np.ndarray]]:
        """Get next frame from queue for consumer inference."""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        """Stop threads and release resources."""
        self.running = False
        if self.producer_thread:
            self.producer_thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        log.info("Video pipeline stopped")
