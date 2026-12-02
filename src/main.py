"""
Cohere ADAS — Main Execution Entry Point.

Orchestrates the pipeline, modules, fusion, voice, and HUD rendering.
"""

from __future__ import annotations

import argparse
import time

import cv2

from src.config import get_config
from src.fusion import FusionEngine
from src.modules.collision import CollisionModule
from src.modules.lane import LaneModule
from src.modules.voice import VoiceAnnouncer
from src.pipeline import VideoPipeline
from src.types import FrameResult
from src.utils.draw import draw_hud
from src.utils.logger import get_logger


log = get_logger()


def main():
    parser = argparse.ArgumentParser(description="Cohere ADAS")
    parser.add_argument("--source", type=str, default="0", help="Camera index or video file")
    args = parser.parse_args()

    # Source handling
    source = int(args.source) if args.source.isdigit() else args.source

    cfg = get_config()

    # Initialize Modules
    pipeline = VideoPipeline(source=source, cfg=cfg)
    lane_mod = LaneModule(cfg)
    col_mod = CollisionModule(cfg)
    voice = VoiceAnnouncer(cfg)
    fusion = FusionEngine(cfg)

    # Startup
    pipeline.start()
    voice.announce_system_ready(time.time())

    log.info("System ready. Press 'q' to quit.")

    prev_time = time.time()
    latency_ms = 0.0

    try:
        while True:
            # 1. Pipeline get frame
            item = pipeline.get_frame()
            if item is None:
                continue

            frame_idx, timestamp, frame = item

            # 2. Inference (run modules)
            lanes, lane_alert = lane_mod.process(frame, frame_idx, timestamp)
            detections, col_alert = col_mod.process(frame, frame_idx, timestamp)

            # 3. Fusion
            alert = fusion.fuse(lanes, detections, frame_idx, timestamp)
            # Lane departure alert from lane_mod
            if lane_alert:
                alert = fusion.inject_lane_alert(lane_alert, timestamp, frame_idx)

            # 4. Voice announcer
            if alert:
                voice.speak(alert, timestamp)
            else:
                voice.clear()

            # 5. Render HUD
            fps = 1.0 / (time.time() - prev_time + 1e-6)
            prev_time = time.time()

            output_frame = draw_hud(frame, lanes, detections, alert, fps, latency_ms)

            # 6. Display
            cv2.imshow("Cohere ADAS HUD", output_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        log.info("System shut down.")


if __name__ == "__main__":
    main()
