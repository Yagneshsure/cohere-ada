"""
Cohere ADAS — Voice Announcer (Piper TTS).

Subscribes to AlertEvents, speaks only on state transitions,
with urgency-based voice selection and interrupt logic.

All offline, no cloud dependencies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from src.config import get_config
from src.types import AlertEvent, Severity
from src.utils.logger import get_logger


log = get_logger()


@dataclass
class VoiceState:
    """Tracks current spoken alert for transition detection."""
    current_alert_type: Optional[str] = None
    current_severity: Optional[Severity] = None
    last_spoken_time: float = 0.0
    is_speaking: bool = False


class VoiceAnnouncer:
    """Offline neural TTS announcer with transition-based speaking."""

    def __init__(self, cfg=None):
        self.cfg = cfg or get_config()
        self.voice_cfg = self.cfg.get("voice") or {}
        self.enabled = self.voice_cfg.get("enabled", True)
        self.backend = self.voice_cfg.get("backend", "piper")

        # Voice model paths
        self.voices_dir = self.voice_cfg.get("voices_dir", "voices")
        self.caution_voice = self.voice_cfg.get("caution_voice", "en_US-lessac-medium.onnx")
        self.danger_voice = self.voice_cfg.get("danger_voice", "en_US-hvc-medium.onnx")
        self.info_voice = self.voice_cfg.get("info_voice", "en_US-amy-medium.onnx")

        # Speech rates (words per minute)
        self.rate_caution = self.voice_cfg.get("rate_caution", 160)
        self.rate_danger = self.voice_cfg.get("rate_danger", 185)
        self.rate_info = self.voice_cfg.get("rate_info", 150)

        # Behavior
        self.speak_on_transition = self.voice_cfg.get("speak_on_transition", True)
        self.interrupt_on_higher = self.voice_cfg.get("interrupt_on_higher_severity", True)
        self.cooldown_sec = self.voice_cfg.get("cooldown_sec", 2.0)

        # Piper voices (lazy-loaded)
        self._voices: dict[str, any] = {}
        self._piper_available = None

        # State
        self.state = VoiceState()

        # Severity order for interrupt logic
        self.severity_order = self.cfg.get("alerts", "severity_order") or {
            "info": 1, "caution": 2, "danger": 3
        }

    def _check_piper(self) -> bool:
        """Check if Piper TTS is available."""
        if self._piper_available is not None:
            return self._piper_available
        try:
            from piper import PiperVoice
            self._piper_available = True
            return True
        except ImportError:
            log.warning("Piper TTS not available. Install: pip install piper-tts")
            self._piper_available = False
            return False

    def _get_voice(self, voice_file: str):
        """Lazy-load a Piper voice."""
        if voice_file in self._voices:
            return self._voices[voice_file]

        if not self._check_piper():
            return None

        path = f"{self.voices_dir}/{voice_file}"
        try:
            from piper import PiperVoice
            voice = PiperVoice.load(path)
            self._voices[voice_file] = voice
            log.info(f"Loaded voice: {voice_file}")
            return voice
        except Exception as exc:
            log.error(f"Failed to load voice {voice_file}: {exc}")
            return None

    def _select_voice_and_rate(self, severity: Severity) -> tuple:
        """Select voice model and speech rate for severity."""
        if severity == Severity.DANGER:
            return self._get_voice(self.danger_voice), self.rate_danger
        elif severity == Severity.CAUTION:
            return self._get_voice(self.caution_voice), self.rate_caution
        else:
            return self._get_voice(self.info_voice), self.rate_info

    def should_speak(self, event: Optional[AlertEvent], timestamp: float) -> bool:
        """Determine if we should speak this event.

        Rules:
        1. Only speak on transitions (new alert type or higher severity)
        2. Respect cooldown between identical warnings
        3. Interrupt if higher severity arrives
        """
        if not self.enabled or event is None:
            return False

        # New alert type
        if event.alert_type != self.state.current_alert_type:
            if timestamp - self.state.last_spoken_time > self.cooldown_sec:
                return True

        # Higher severity
        curr_sev = self.state.current_severity
        if curr_sev and self.severity_order.get(event.severity.value, 0) > self.severity_order.get(curr_sev.value, 0):
            if self.interrupt_on_higher:
                return True

        return False

    def speak(self, event: AlertEvent, timestamp: float) -> bool:
        """Speak the alert event. Returns True if spoken."""
        if not self.enabled or event is None:
            return False

        if not self.should_speak(event, timestamp):
            return False

        # Check Piper
        if not self._check_piper():
            log.warning("Piper not available, skipping voice")
            return False

        # Get voice and rate
        voice, rate = self._select_voice_and_rate(event.severity)
        if voice is None:
            log.error("No voice loaded")
            return False

        # Speak
        try:
            self.state.is_speaking = True
            log.info(f"Speaking: {event.message}")

            # Piper synthesize to audio and play
            import sounddevice as sd
            import numpy as np

            # Synthesize
            audio_chunks = []
            for audio_bytes in voice.synthesize_stream_raw(event.message):
                audio_chunks.append(np.frombuffer(audio_bytes, dtype=np.int16))

            if audio_chunks:
                audio = np.concatenate(audio_chunks)
                # Apply rate adjustment by resampling (simple approach)
                # Piper doesn't directly support rate control, so we play as-is
                sd.play(audio, samplerate=voice.config.sample_rate)
                sd.wait()  # block until done

            self.state.current_alert_type = event.alert_type
            self.state.current_severity = event.severity
            self.state.last_spoken_time = timestamp
            self.state.is_speaking = False
            return True

        except Exception as exc:
            log.error(f"Voice synthesis error: {exc}")
            self.state.is_speaking = False
            return False

    def clear(self):
        """Clear current alert state (when no active warnings)."""
        self.state.current_alert_type = None
        self.state.current_severity = None

    def announce_system_ready(self, timestamp: float):
        """Speak startup message."""
        from src.types import AlertType, Severity
        event = AlertEvent(
            alert_type=AlertType.SYSTEM_ACTIVE,
            severity=Severity.INFO,
            message="Driver assistance system active.",
            timestamp_sec=timestamp,
            frame_idx=0,
        )
        self.speak(event, timestamp)