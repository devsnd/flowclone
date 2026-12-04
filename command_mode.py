"""Command Mode: user selects text, presses hotkey, speaks a transform command."""

from __future__ import annotations

import sys
import threading
import time

import transcript_log
from config import config
from audio import record_until_silence, MicNotFoundError
from transcription import transcribe, TranscriptionError
import transcription
from ai_processor import apply_command, AIError
import ai_processor

if sys.platform == "win32":
    from injector import copy_selection, inject_text, ElevationRequired
else:
    from injector_linux import copy_selection, inject_text, ElevationRequired


class CommandModeController:
    """Toggle-based controller. First press starts listening; second press stops early."""

    def __init__(self, overlay, on_error):
        self._overlay = overlay
        self._on_error = on_error
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def toggle(self):
        with self._lock:
            if self.active:
                if self._stop_event is not None:
                    self._stop_event.set()
                return
            self._stop_event = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(self._stop_event,), daemon=True
            )
            self._thread.start()

    def _run(self, stop_event: threading.Event):
        overlay = self._overlay

        # Capture current selection BEFORE entering listening state, so the
        # user's selection isn't lost if they accidentally click away.
        selected = ""
        try:
            selected = copy_selection()
        except Exception:
            selected = ""

        overlay.show_command_signal.emit()
        if config.missing_transcription_key or config.missing_ai_key:
            overlay.notice_signal.emit("No API key")

        silence_s = float(config.get("command_mode_silence_seconds", 1.5))
        silence_t = float(config.get("command_mode_silence_threshold", 0.01))

        stream = None
        try:
            stream = transcription.start_stream()
            wav_bytes, duration = record_until_silence(
                silence_seconds=silence_s,
                silence_threshold=silence_t,
                stop_event=stop_event,
                on_level=overlay.amplitude_signal.emit,
                device=config.get("input_device") or None,
                on_chunk=stream.feed if stream is not None else None,
            )
        except MicNotFoundError:
            if stream is not None:
                stream.cancel()
            overlay.show_error_signal.emit("No microphone detected")
            return
        except Exception as e:
            if stream is not None:
                stream.cancel()
            overlay.show_error_signal.emit(str(e))
            return

        if duration < float(config.get("min_recording_seconds", 0.5)) or not wav_bytes:
            if stream is not None:
                stream.cancel()
            overlay.hide_signal.emit()
            return

        if config.missing_transcription_key or config.missing_ai_key:
            if stream is not None:
                stream.cancel()
            overlay.show_error_signal.emit("No API key — open Settings")
            return

        overlay.show_processing_signal.emit("Transcribing")

        start = time.perf_counter()
        try:
            command_text = transcribe(wav_bytes, stream)
        except TranscriptionError as e:
            overlay.show_error_signal.emit(f"Transcription failed: {e}")
            return
        metrics = transcript_log.Metrics(
            transcription_ms=transcription.latency_ms(start, stream),
            transcription_model=transcription.model_name(stream),
        )

        if not command_text.strip():
            overlay.hide_signal.emit()
            return

        overlay.show_processing_signal.emit("AI processing")
        mode = transcript_log.MODE_COMMAND
        metrics.ai_model = ai_processor.model_name()
        start = time.perf_counter()
        try:
            result = apply_command(
                selected, command_text, streaming=stream is not None and stream.used
            )
        except AIError as e:
            metrics.ai_ms = transcript_log.elapsed_ms(start)
            transcript_log.record(command_text, None, mode, metrics=metrics)
            overlay.show_error_signal.emit(f"AI failed: {e}")
            return
        metrics.ai_ms = transcript_log.elapsed_ms(start)

        transcript_log.record(command_text, result, mode, metrics=metrics)

        try:
            inject_text(result)
        except ElevationRequired:
            overlay.show_error_signal.emit(
                "Target window is elevated — right-click tray → Run as admin"
            )
            return
        except Exception as e:
            overlay.show_error_signal.emit(f"Inject failed: {e}")
            return

        overlay.show_done_signal.emit()
