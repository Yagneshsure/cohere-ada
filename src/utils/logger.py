"""
Cohere ADAS — Logging utilities.

Structured JSONL logging. Never raises.
Every event is one JSON line → easy to grep, plot, and analyze
for false-alarm metrics.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from typing import Any


class Logger:
    """Minimal structured logger. Writes JSONL to a file and stdout."""

    def __init__(self, path: str = "outputs/events.jsonl", level: str = "INFO"):
        self.path = path
        self.level = level.upper()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Truncate old log
        try:
            open(path, "w").close()
        except Exception:
            pass

    def _emit(self, level: str, msg: str, **kwargs: Any) -> None:
        if level < self.level:
            return
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "epoch": time.time(),
            "level": level,
            "msg": msg,
        }
        record.update(kwargs)
        line = json.dumps(record, default=str)
        # stdout
        try:
            print(line, flush=True)
        except Exception:
            pass
        # file
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def info(self, msg: str, **kwargs: Any) -> None:
        self._emit("INFO", msg, **kwargs)

    def warning(self, msg: str, **kwargs: Any) -> None:
        self._emit("WARNING", msg, **kwargs)

    def error(self, msg: str, **kwargs: Any) -> None:
        self._emit("ERROR", msg, **kwargs)

    def debug(self, msg: str, **kwargs: Any) -> None:
        self._emit("DEBUG", msg, **kwargs)

    def alert(self, event: Any) -> None:
        """Log an AlertEvent."""
        self.info("ALERT", **{
            "type": getattr(event, "alert_type", "?"),
            "severity": getattr(event, "severity", "?"),
            "message": getattr(event, "message", "?"),
            "ttc": getattr(event, "ttc", None),
        })


# Singleton
_log: Logger | None = None


def get_logger() -> Logger:
    global _log
    if _log is None:
        _log = Logger()
    return _log


def reset_logger() -> None:
    global _log
    _log = None