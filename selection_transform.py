"""Selection Transform: the user selects text, holds the hotkey and speaks an
instruction. The selection is transformed by the AI using that (cleaned-up)
instruction as the prompt, and the result is put on the clipboard."""

from __future__ import annotations

import sys
import time

import pyperclip

import transcript_log
import transcription
from ai_processor import AIError, cleanup, cleanup_active, transform_selection
import ai_processor
from hotkeys import wait_for_modifiers_released
from transcription import TranscriptionError, transcribe

if sys.platform == "win32":
    from injector import copy_selection
else:
    from injector_linux import copy_selection


def run(wav_bytes: bytes, overlay, stream: transcription.Session | None = None) -> None:
    """Worker thread, started once the hotkey has been released."""
    # Still-held hotkey modifiers would turn the synthetic Ctrl+C into e.g.
    # Ctrl+Shift+C, which isn't "copy" in most apps.
    wait_for_modifiers_released(timeout=2.0)
    try:
        selected = copy_selection()
    except Exception:
        selected = ""

    start = time.perf_counter()
    try:
        raw = transcribe(wav_bytes, stream)
    except TranscriptionError as e:
        overlay.show_error_signal.emit(f"Transcription failed: {e}")
        return
    except Exception as e:
        overlay.show_error_signal.emit(str(e))
        return
    metrics = transcript_log.Metrics(
        transcription_ms=transcription.latency_ms(start, stream),
        transcription_model=transcription.model_name(stream),
    )

    if not raw.strip():
        overlay.hide_signal.emit()
        return

    mode = transcript_log.MODE_TRANSFORM
    # AI latency covers both the instruction cleanup and the transform.
    metrics.ai_model = ai_processor.model_name()
    start = time.perf_counter()
    try:
        cleanup_enabled = cleanup_active()
        streaming = stream is not None and stream.used
        if cleanup_enabled:
            overlay.show_processing_signal.emit("AI processing")
        instruction = cleanup(raw, streaming=streaming)
        if not instruction.strip():
            metrics.ai_ms = transcript_log.elapsed_ms(start)
            transcript_log.record(raw, None, mode, selected, metrics)
            overlay.hide_signal.emit()
            return
        overlay.show_processing_signal.emit("Applying Prompt")
        result = transform_selection(
            selected, instruction, streaming=streaming and not cleanup_enabled
        )
    except AIError as e:
        metrics.ai_ms = transcript_log.elapsed_ms(start)
        transcript_log.record(raw, None, mode, selected, metrics)
        overlay.show_error_signal.emit(f"AI failed: {e}")
        return
    metrics.ai_ms = transcript_log.elapsed_ms(start)

    transcript_log.record(raw, result, mode, selected, metrics)

    if not result.strip():
        overlay.show_error_signal.emit("AI returned no text")
        return

    try:
        pyperclip.copy(result)
    except Exception as e:
        overlay.show_error_signal.emit(f"Clipboard failed: {e}")
        return

    overlay.show_toast_signal.emit("Copied")
