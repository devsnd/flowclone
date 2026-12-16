"""FlowClone entry point."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
import traceback

import pyperclip
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication

from config import config, PROVIDER_LOCAL_LLAMA
from overlay import Overlay
from tray import Tray
from hotkeys import HotkeyManager
from audio import Recorder, MicNotFoundError
from transcription import transcribe, TranscriptionError
import transcription
from ai_processor import cleanup, AIError
import ai_processor
import clipboard_keywords
from command_mode import CommandModeController
from settings_window import SettingsDialog
import llamacpp
import selection_transform
import transcript_log
import whispercpp
import whisper_stream

if sys.platform == "win32":
    from injector import inject_text, ElevationRequired
else:
    import keyhook_linux
    from injector_linux import inject_text, ElevationRequired


def _is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class App(QObject):
    """Main controller. Lives on the Qt main thread."""

    open_settings_signal = pyqtSignal()
    ai_unavailable_signal = pyqtSignal(str)  # reason; emitted by the health check
    whisper_gpu_signal = pyqtSignal()  # whispercpp.server.gpu_error changed

    def __init__(self, qt_app: QApplication):
        super().__init__()
        self._qt_app = qt_app

        self.overlay = Overlay()
        self.recorder = Recorder(
            on_level=self._emit_level, device=config.get("input_device") or None
        )
        self._ptt_thread: threading.Thread | None = None
        self._ptt_active = False
        # Which hold-to-record hotkey owns the recorder: "dictation" or
        # "transform" (Selection Transform).
        self._ptt_mode: str | None = None
        self._ptt_stream: transcription.Session | None = None
        self._ptt_lock = threading.Lock()

        self.command = CommandModeController(
            overlay=self.overlay, on_error=self._show_error
        )

        self.hotkeys = HotkeyManager(
            on_ptt_press=self._on_ptt_press,
            on_ptt_release=self._on_ptt_release,
            on_command_toggle=self.command.toggle,
            on_settings=self._request_open_settings,
            on_transform_press=self._on_transform_press,
            on_transform_release=self._on_transform_release,
        )

        self.tray = Tray(
            on_open_settings=self._request_open_settings,
            on_quit=self._quit,
            on_restart=self._restart,
            on_copy_last_result=self._copy_last_result,
        )

        self._settings_dialog: SettingsDialog | None = None
        self.open_settings_signal.connect(self._open_settings)
        self.ai_unavailable_signal.connect(self._on_ai_unavailable)
        self.whisper_gpu_signal.connect(self._on_whisper_gpu_status)
        whispercpp.server.on_gpu_status = self.whisper_gpu_signal.emit
        self._ai_check_gen = 0  # newest health check wins
        self.restart_requested = False

    # --- Lifecycle ------------------------------------------------------

    def start(self):
        self.tray.start()
        # "Follow system" colour scheme: swap the tray glyph when the desktop
        # switches between light and dark.
        QGuiApplication.styleHints().colorSchemeChanged.connect(
            lambda _scheme: self.tray.refresh_icon()
        )
        self._apply_hotkeys()
        self._apply_whisper_server()
        self._apply_llama_server()

        if sys.platform != "win32" and not keyhook_linux.is_installed():
            print(
                "FlowClone: no readable keyboard devices in /dev/input — global "
                "hotkeys are disabled. Add your user to the 'input' group "
                "(sudo usermod -aG input $USER) and log in again.",
                file=sys.stderr,
            )
            self.overlay.show_error_signal.emit("Can't read /dev/input")
            return

        if config.missing_api_key:
            self.overlay.show_error_signal.emit("No API key — open Settings")

        self._check_ai_service()

    def _check_ai_service(self):
        """Ping the cloud / custom AI provider in the background; if it fails,
        cleanup is off for this run (config.json is not changed)."""
        ai_processor.cleanup_unavailable = False
        self._ai_check_gen += 1
        if (
            config.ai_provider == PROVIDER_LOCAL_LLAMA  # reports its own errors
            or not config.get("ai_cleanup_enabled", True)
            or config.missing_ai_key  # already reported as "No API key"
        ):
            return
        threading.Thread(
            target=self._ping_ai, args=(self._ai_check_gen,), daemon=True
        ).start()

    def _ping_ai(self, gen: int):
        try:
            ai_processor.ping()
            return
        except AIError as e:
            reason = str(e)
        if gen != self._ai_check_gen:  # settings changed meanwhile
            return
        ai_processor.cleanup_unavailable = True
        self.ai_unavailable_signal.emit(reason)

    @pyqtSlot(str)
    def _on_ai_unavailable(self, reason: str):
        print(
            f"FlowClone: {config.ai_display_name} is unavailable, AI cleanup is "
            f"disabled for this run: {reason}",
            file=sys.stderr,
        )
        if len(reason) > 200:
            reason = reason[:197] + "…"
        self.overlay.show_error_signal.emit("AI offline, cleanup off")
        self.tray.notify(
            "FlowClone: AI cleanup disabled",
            f"{config.ai_display_name} is not reachable: {reason}\n"
            "Dictation still works without cleanup until the next start or "
            "until Settings are saved.",
        )

    @pyqtSlot()
    def _on_whisper_gpu_status(self):
        error = whispercpp.server.gpu_error
        if error:
            print(f"FlowClone: {error}", file=sys.stderr)
        self.tray.set_error(error)
        if self._settings_dialog is not None:
            self._settings_dialog.set_whisper_gpu_error(error)

    def _apply_whisper_server(self):
        """Keep the selected local model resident without opening the microphone."""
        if not config.is_local:
            whispercpp.server.stop()
            whisper_stream.worker.stop()
            return
        model = config.get("whisper_model", "base")
        if model not in whispercpp.MODELS or not whispercpp.is_downloaded(model):
            whispercpp.server.stop()
            whisper_stream.worker.stop()
            self.overlay.show_error_signal.emit(f"Model {model} not downloaded")
            return
        if config.is_whisper_stream:
            whispercpp.server.stop()
            whisper_stream.worker.prepare(model, config.get("language", "en"))
            return
        whisper_stream.worker.stop()
        try:
            whispercpp.server.start(model)  # restarts if the model changed
        except whispercpp.WhisperServerError as e:
            self.overlay.show_error_signal.emit(str(e))

    def _apply_llama_server(self):
        """Run llama-server with the selected model iff the local llama.cpp AI provider is active."""
        if config.ai_provider != PROVIDER_LOCAL_LLAMA:
            llamacpp.server.stop()
            return
        model = config.get("llama_model", "")
        if model not in llamacpp.MODELS or not llamacpp.is_downloaded(model):
            llamacpp.server.stop()
            self.overlay.show_error_signal.emit(f"Model {model} not downloaded")
            return
        try:
            llamacpp.server.start(model)  # restarts if the model changed
        except llamacpp.LlamaServerError as e:
            self.overlay.show_error_signal.emit(str(e))

    def _apply_hotkeys(self):
        self.hotkeys.apply(
            ptt=config.get("push_to_talk_hotkey", "right alt"),
            command=config.get("command_mode_hotkey", "ctrl+shift+space"),
            settings=config.get("settings_hotkey", "ctrl+shift+f"),
            transform=config.get("selection_transform_hotkey", ""),
        )

    def _quit(self):
        try:
            self.hotkeys.shutdown()
        except Exception:
            pass
        try:
            self.tray.stop()
        except Exception:
            pass
        with self._ptt_lock:
            if self._ptt_stream is not None:
                self._ptt_stream.cancel()
        whispercpp.server.stop()
        whisper_stream.worker.stop()
        llamacpp.server.stop()
        self._qt_app.quit()

    def _restart(self):
        """Developer mode: quit, then main() starts a fresh process."""
        self.restart_requested = True
        self._quit()

    def _copy_last_result(self):
        """Tray: copy the newest logged result (AI output, else transcription)."""
        threading.Thread(target=self._copy_last_result_worker, daemon=True).start()

    def _copy_last_result_worker(self):
        entries = transcript_log.load_entries()
        if not entries:
            self.overlay.show_error_signal.emit("No result yet")
            return
        last = entries[0]
        text = (
            last.ai_processed if last.ai_processed is not None else last.transcription
        )
        try:
            pyperclip.copy(text)
        except Exception as e:
            self.overlay.show_error_signal.emit(f"Copy failed: {e}")

    # --- Push-to-talk pipeline ------------------------------------------

    def _start_recording(self, mode: str) -> bool:
        """Keyboard thread. Start the shared recorder unless it's busy."""
        with self._ptt_lock:
            if self._ptt_active:
                return False
            stream = None
            try:
                stream = transcription.start_stream()
                self.recorder.start(
                    on_chunk=stream.feed if stream is not None else None
                )
            except MicNotFoundError:
                if stream is not None:
                    stream.cancel()
                self.overlay.show_error_signal.emit("No microphone detected")
                return False
            except Exception as e:
                if stream is not None:
                    stream.cancel()
                self.overlay.show_error_signal.emit(str(e))
                return False
            self._ptt_stream = stream
            self._ptt_active = True
            self._ptt_mode = mode
        return True

    def _stop_recording(
        self, mode: str
    ) -> tuple[bytes, transcription.Session | None] | None:
        """Return the WAV and stream for `mode`, unless the recording was too short."""
        with self._ptt_lock:
            if not self._ptt_active or self._ptt_mode != mode:
                return None
            self._ptt_active = False
            self._ptt_mode = None
            stream, self._ptt_stream = self._ptt_stream, None
            try:
                wav_bytes, duration = self.recorder.stop()
            except Exception as e:
                if stream is not None:
                    stream.cancel()
                self.overlay.show_error_signal.emit(str(e))
                return None

        min_dur = float(config.get("min_recording_seconds", 0.5))
        if duration < min_dur or not wav_bytes:
            if stream is not None:
                stream.cancel()
            self.overlay.hide_signal.emit()
            return None
        if stream is not None:
            stream.close()
        return wav_bytes, stream

    def _on_ptt_press(self):
        """Keyboard thread. Start recording, flash overlay."""
        if config.missing_api_key:
            self.overlay.show_error_signal.emit("No API key — open Settings")
            return
        if self._start_recording("dictation"):
            self.overlay.show_recording_signal.emit()

    def _on_ptt_release(self):
        """Keyboard thread. Stop recording, spawn worker to transcribe/process/inject."""
        recording = self._stop_recording("dictation")
        if recording is None:
            return

        self.overlay.show_processing_signal.emit("Transcribing")
        worker = threading.Thread(
            target=self._process_recording, args=recording, daemon=True
        )
        worker.start()

    def _on_transform_press(self):
        """Keyboard thread. Selection Transform: record the spoken instruction."""
        if config.missing_transcription_key or config.missing_ai_key:
            self.overlay.show_error_signal.emit("No API key — open Settings")
            return
        if self._start_recording("transform"):
            self.overlay.show_transform_signal.emit()

    def _on_transform_release(self):
        recording = self._stop_recording("transform")
        if recording is None:
            return
        wav_bytes, stream = recording

        self.overlay.show_processing_signal.emit("Transcribing")
        worker = threading.Thread(
            target=selection_transform.run,
            args=(wav_bytes, self.overlay, stream),
            daemon=True,
        )
        worker.start()

    def _process_recording(
        self, wav_bytes: bytes, stream: transcription.Session | None = None
    ):
        start = time.perf_counter()
        try:
            raw = transcribe(wav_bytes, stream)
        except TranscriptionError as e:
            self.overlay.show_error_signal.emit(f"Transcription failed: {e}")
            return
        except Exception as e:
            self.overlay.show_error_signal.emit(str(e))
            return
        metrics = transcript_log.Metrics(
            transcription_ms=transcription.latency_ms(start, stream),
            transcription_model=transcription.model_name(stream),
        )

        if not raw.strip():
            self.overlay.hide_signal.emit()
            return

        ai_enabled = ai_processor.cleanup_active()
        if ai_enabled:
            self.overlay.show_processing_signal.emit("AI processing")
            metrics.ai_model = ai_processor.model_name()
        start = time.perf_counter()
        ai_error: AIError | None = None
        try:
            cleaned = cleanup(raw, streaming=stream is not None and stream.used)
        except AIError as e:
            cleaned, ai_error = "", e
        if ai_enabled:
            metrics.ai_ms = transcript_log.elapsed_ms(start)

        transcript_log.record(
            raw, cleaned if ai_enabled and ai_error is None else None, metrics=metrics
        )
        if ai_error is not None:
            self.overlay.show_error_signal.emit(f"AI failed: {ai_error}")
            return

        if not cleaned.strip():
            self.overlay.hide_signal.emit()
            return

        try:
            inject_text(clipboard_keywords.expand(cleaned))
        except ElevationRequired:
            self.overlay.show_error_signal.emit(
                "Target window is elevated — right-click tray → Run as admin"
            )
            return
        except Exception as e:
            self.overlay.show_error_signal.emit(f"Inject failed: {e}")
            return

        self.overlay.show_done_signal.emit()

    # --- Settings -------------------------------------------------------

    def _request_open_settings(self):
        # Can be called from any thread. Route to main thread via signal.
        self.open_settings_signal.emit()

    @pyqtSlot()
    def _open_settings(self):
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        self._settings_dialog = SettingsDialog()
        self._settings_dialog.saved.connect(self._on_settings_saved)
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    @pyqtSlot()
    def _on_settings_saved(self):
        self._apply_hotkeys()
        self.recorder.set_device(config.get("input_device") or None)
        self.tray.refresh_menu()
        self.tray.refresh_icon()
        self._apply_whisper_server()
        self._apply_llama_server()
        self._check_ai_service()

    # --- Errors ---------------------------------------------------------

    def _show_error(self, msg: str):
        self.overlay.show_error_signal.emit(msg)

    # --- Audio level bridge --------------------------------------------

    def _emit_level(self, rms: float):
        # Called from the sounddevice audio thread. Qt signals are thread-safe
        # across threads as long as receivers live on the main thread.
        self.overlay.amplitude_signal.emit(rms)


def _excepthook(exc_type, exc, tb):
    traceback.print_exception(exc_type, exc, tb)


def _relaunch():
    """Start FlowClone again with the same interpreter and arguments."""
    if getattr(sys, "frozen", False):
        args = [sys.executable, *sys.argv[1:]]
    else:
        args = [sys.executable, *sys.orig_argv[1:]]
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        # os.execv on Windows spawns anyway and mangles quoting.
        subprocess.Popen(args)
    else:
        # Same PID, so the terminal / service manager keeps tracking it.
        os.execv(args[0], args)


def main():
    sys.excepthook = _excepthook

    if (
        sys.platform.startswith("linux")
        and os.environ.get("WAYLAND_DISPLAY")
        and os.environ.get("DISPLAY")
    ):
        # Native Wayland doesn't let clients position their own windows or
        # keep them above others, so the overlay would land at a random spot.
        # Run Qt through XWayland instead (overridable via QT_QPA_PLATFORM).
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(False)
    qt_app.setAttribute(Qt.ApplicationAttribute.AA_DontShowIconsInMenus, False)

    controller = App(qt_app)
    controller.start()

    if not _is_admin():
        # Non-fatal: surface via overlay after a moment so users know.
        # Many apps still work without admin; games/UAC-elevated apps won't.
        pass

    # Ctrl+C / SIGTERM: quit cleanly instead of raising KeyboardInterrupt in
    # whatever slot happens to run. A second Ctrl+C kills immediately.
    def _on_signal(signum, _frame):
        signal.signal(signum, signal.SIG_DFL)
        reason = (
            "Interrupted" if signum == signal.SIGINT else signal.Signals(signum).name
        )
        print(f"\nFlowClone: {reason}, shutting down.", file=sys.stderr, flush=True)
        controller._quit()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    # Python only runs signal handlers between bytecodes; the Qt event loop is
    # native code, so wake the interpreter periodically.
    signal_timer = QTimer()
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start(200)

    rc = qt_app.exec()
    try:
        controller._quit()
    except Exception:
        pass
    if controller.restart_requested:
        print("FlowClone: restarting.", file=sys.stderr)
        _relaunch()
    sys.exit(rc)


if __name__ == "__main__":
    main()
