"""
Cohere ADAS — Voice Model Downloader.

Downloads Piper TTS ONNX voice models for offline audio warnings.
"""

from __future__ import annotations

import os
import urllib.request


VOICES = {
    "en_US-lessac-medium.onnx": "https://github.com/rhasspy/piper/releases/download/v1.2.0/en_US-lessac-medium.onnx",
    "en_US-lessac-medium.onnx.json": "https://github.com/rhasspy/piper/releases/download/v1.2.0/en_US-lessac-medium.onnx.json",
    "en_US-hvc-medium.onnx": "https://github.com/rhasspy/piper/releases/download/v1.2.0/en_US-hvc-medium.onnx",
    "en_US-hvc-medium.onnx.json": "https://github.com/rhasspy/piper/releases/download/v1.2.0/en_US-hvc-medium.onnx.json",
}


def download_voices(voices_dir: str = "voices"):
    os.makedirs(voices_dir, exist_ok=True)
    print(f"Downloading Piper voice models to {voices_dir}/...")

    for filename, url in VOICES.items():
        dest = os.path.join(voices_dir, filename)
        if os.path.exists(dest):
            print(f"  [skip] {filename} already exists.")
            continue
        print(f"  [downloading] {filename}...")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"  [success] {filename}")
        except Exception as exc:
            print(f"  [error] Failed to download {filename}: {exc}")


if __name__ == "__main__":
    download_voices()
