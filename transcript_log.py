"""History of everything the user dictated: raw transcription + AI output.

Each transcription is stored as its own JSON file. On Linux the files live in
$XDG_STATE_HOME/flowclone/transcriptions (default ~/.local/state/...), the XDG
location for history data; elsewhere next to the other user data.

(Not named logging.py: that would shadow the standard library module.)
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

from config import APP_DIR

MODE_DICTATION = "dictation"
MODE_COMMAND = "command"
MODE_TRANSFORM = "transform"

_FORMAT_VERSION = 1


def _log_dir() -> Path:
    if sys.platform.startswith("linux"):
        base = os.environ.get("XDG_STATE_HOME", "").strip()
        # The spec says relative paths are invalid and must be ignored.
        root = (
            Path(base) if base and os.path.isabs(base) else Path.home() / ".local/state"
        )
        return root / "flowclone" / "transcriptions"
    return APP_DIR / "transcriptions"


LOG_DIR = _log_dir()


@dataclass
class Metrics:
    """Models used and their latency; None when that step didn't run."""

    transcription_model: str | None = None
    transcription_ms: int | None = None
    ai_model: str | None = None
    ai_ms: int | None = None


def elapsed_ms(start: float) -> int:
    """Milliseconds since `start`, a time.perf_counter() value."""
    return round((time.perf_counter() - start) * 1000)


@dataclass(frozen=True)
class Entry:
    timestamp: datetime  # timezone-aware
    mode: str
    transcription: str
    ai_processed: str | None  # None when no AI processing happened
    selected_text: str | None = None  # Selection Transform input
    transcription_model: str | None = None
    transcription_ms: int | None = None
    ai_model: str | None = None
    ai_ms: int | None = None


def record(
    transcription: str,
    ai_processed: str | None,
    mode: str = MODE_DICTATION,
    selected_text: str | None = None,
    metrics: Metrics | None = None,
) -> Path | None:
    """Write one transcription to its own JSON file. Never raises."""
    metrics = metrics or Metrics()
    now = datetime.now().astimezone()
    data = {
        "version": _FORMAT_VERSION,
        "timestamp": now.isoformat(timespec="milliseconds"),
        "mode": mode,
        "transcription": transcription,
        "ai_processed": ai_processed,
        "selected_text": selected_text,
        "transcription_model": metrics.transcription_model,
        "transcription_latency_ms": metrics.transcription_ms,
        "ai_model": metrics.ai_model,
        "ai_latency_ms": metrics.ai_ms,
    }
    try:
        # Dictations are private: keep the folder and files user-only.
        LOG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        stem = now.strftime("%Y%m%d-%H%M%S-%f")
        for n in range(100):
            path = LOG_DIR / (f"{stem}.json" if n == 0 else f"{stem}-{n}.json")
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return path
    except OSError as e:
        print(f"FlowClone: couldn't save transcription log: {e}", file=sys.stderr)
    return None


def _read(path: Path) -> Entry | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        timestamp = datetime.fromisoformat(data["timestamp"])
        if timestamp.tzinfo is None:
            timestamp = timestamp.astimezone()
        processed = data.get("ai_processed")
        selected = data.get("selected_text")
        stt_model = data.get("transcription_model")
        stt_ms = data.get("transcription_latency_ms")
        ai_model = data.get("ai_model")
        ai_ms = data.get("ai_latency_ms")
        return Entry(
            timestamp=timestamp,
            mode=str(data.get("mode", MODE_DICTATION)),
            transcription=str(data.get("transcription", "")),
            ai_processed=None if processed is None else str(processed),
            selected_text=None if selected is None else str(selected),
            transcription_model=None if stt_model is None else str(stt_model),
            transcription_ms=None if stt_ms is None else int(stt_ms),
            ai_model=None if ai_model is None else str(ai_model),
            ai_ms=None if ai_ms is None else int(ai_ms),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def load_entries(*, limit: int | None = None) -> list[Entry]:
    """Read log entries newest first, optionally limiting reads by filename date."""
    try:
        paths = list(LOG_DIR.glob("*.json"))
    except OSError:
        return []
    if limit is not None:
        # record() names files with a sortable timestamp. Visit the newest files
        # first and skip unreadable entries without counting them toward the cap.
        paths.sort(key=lambda path: path.name, reverse=True)
    readable = (entry for entry in map(_read, paths) if entry is not None)
    entries = list(islice(readable, limit)) if limit is not None else list(readable)
    entries.sort(key=lambda e: e.timestamp, reverse=True)
    return entries
