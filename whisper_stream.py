"""Run local Whisper windows concurrently with capture, keeping the final tail."""

from __future__ import annotations

import atexit
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import BinaryIO

import numpy as np

import debug_log
import whispercpp
from audio import SAMPLE_RATE
from whisper_stream_text import merge_blocks

WINDOW = 5 * SAMPLE_RATE
OVERLAP = SAMPLE_RATE
FINAL_TIMEOUT = 30.0


def worker_binary() -> Path:
    suffix = ".exe" if sys.platform == "win32" else ""
    return whispercpp.server_binary().with_name(f"flowclone-whisper-stream{suffix}")


def _read_backend_log(stderr: BinaryIO, pid: int) -> None:
    """Drain stderr, keeping only native backend selection and device messages."""
    try:
        for raw in stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith(("ggml_vulkan:", "whisper_backend_init_gpu:")):
                debug_log.log("whisper_stream.backend", pid=pid, detail=line)
    except (OSError, ValueError):
        pass  # The worker may have been cancelled and the pipe closed.


class Worker:
    """One model process; the native worker blocks on stdin when idle."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._settings: tuple[str, str] | None = None
        self._configured: tuple[str, str] | None = None
        self._generation = 0
        self._owner: Session | None = None

    def _stop_locked(self, *, exiting: bool = False) -> None:
        proc, self._process = self._process, None
        self._owner = None
        self._settings = None
        if proc is None:
            return
        try:
            proc.kill()
        except OSError:
            pass
        if exiting:
            proc.wait()
            return
        # Closing pipes can block while another thread is reading a response.
        threading.Thread(target=self._reap, args=(proc,), daemon=True).start()

    def _reap(self, proc: subprocess.Popen[bytes]) -> None:
        proc.wait()
        with self._io_lock:
            with proc:
                pass

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            self._configured = None
            self._stop_locked()

    def _at_exit(self) -> None:
        with self._lock:
            self._generation += 1
            self._stop_locked(exiting=True)

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def abort(self, owner: Session) -> None:
        with self._lock:
            if self._owner is owner:
                self._stop_locked()

    def _ensure_locked(self, settings: tuple[str, str]) -> subprocess.Popen[bytes]:
        proc = self._process
        if proc is not None and self._settings == settings and proc.poll() is None:
            return proc
        self._stop_locked()
        model, language = settings
        debug = debug_log.is_enabled()
        # A dictionary prompt can trigger runaway decoding on short windows.
        # Keep the native worker's prompt argument empty, even on restart.
        proc = subprocess.Popen(
            [str(worker_binary()), str(whispercpp.model_path(model)), language, ""],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if debug else subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self._process = proc
        self._settings = settings
        if proc.stderr is not None:
            debug_log.log(
                "whisper_stream.start", pid=proc.pid, model=model, language=language
            )
            threading.Thread(
                target=_read_backend_log, args=(proc.stderr, proc.pid), daemon=True
            ).start()
        return proc

    def prepare(self, model: str, language: str) -> None:
        # Popen returns before the native process finishes loading the model.
        settings = (model, language or "auto")
        with self._lock:
            if self._configured is not None and settings != self._configured:
                self._generation += 1
            self._configured = settings
            try:
                self._ensure_locked(settings)
            except OSError as error:
                debug_log.log("whisper_stream.failed", error=type(error).__name__)

    def decode(self, owner: Session, pcm: np.ndarray) -> tuple[str, int]:
        settings = (owner.model, owner.language)
        with self._io_lock:
            with self._lock:
                if (
                    owner._cancelled
                    or owner._generation != self._generation
                    or (self._configured is not None and settings != self._configured)
                ):
                    raise ValueError("WhisperStream session cancelled")
                proc = self._ensure_locked(settings)
                self._owner = owner
            try:
                assert proc.stdin is not None and proc.stdout is not None
                return owner._decode(proc.stdin, proc.stdout, pcm), proc.pid
            except (OSError, ValueError):
                # The next recording can start a fresh process after broken IPC.
                self.abort(owner)
                raise
            finally:
                with self._lock:
                    if self._owner is owner:
                        self._owner = None


worker = Worker()
atexit.register(worker._at_exit)


class Session:
    def __init__(self, model: str, language: str, batch_prompt: str | None):
        self.model = model
        self.language = language or "auto"
        self.batch_prompt = batch_prompt
        self.used = False
        self._worker = worker
        self._generation = self._worker.generation()
        self._queue: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._closed_at: float | None = None
        self._completed_at: float | None = None
        self._cancelled = False
        self._text: str | None = None
        threading.Thread(target=self._run, daemon=True).start()

    def feed(self, chunk: np.ndarray) -> None:
        # The recorder owns this immutable copy; never run inference or wait here.
        if not self._done.is_set():
            self._queue.put(chunk)

    def close(self) -> None:
        """Signal end of audio without waiting for inference."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._closed_at = time.perf_counter()
                self._queue.put(None)

    def cancel(self) -> None:
        self._cancelled = True
        self.close()

    def finish(self) -> str | None:
        self.close()
        if not self._done.wait(FINAL_TIMEOUT):
            debug_log.log("whisper_stream.timeout", timeout_s=FINAL_TIMEOUT)
            self.cancel()
            self._worker.abort(self)
            return None
        return self._text

    @property
    def finalize_ms(self) -> int | None:
        if self._closed_at is None or self._completed_at is None:
            return None
        return round((self._completed_at - self._closed_at) * 1000)

    @staticmethod
    def _decode(stdin: BinaryIO, stdout: BinaryIO, pcm: np.ndarray) -> str:
        stdin.write(f"{pcm.size}\n".encode("ascii"))
        stdin.write(pcm.astype(np.float32, copy=False).tobytes())
        stdin.flush()
        size = int(stdout.readline(32))
        if not 0 <= size <= 1_000_000:
            raise ValueError("Invalid WhisperStream response size")
        data = stdout.read(size)
        if len(data) != size:
            raise ValueError("Incomplete WhisperStream response")
        return data.decode("utf-8", errors="replace")

    def _run(self) -> None:
        debug = debug_log.is_enabled()
        buffer = np.empty(WINDOW, dtype=np.float32)
        used = 0
        retained = 0
        blocks: list[str] = []

        def decode_window(pcm: np.ndarray, *, tail: bool = False) -> None:
            started = time.perf_counter() if debug else 0.0
            text, pid = self._worker.decode(self, pcm)
            blocks.append(text)
            if debug:
                debug_log.log(
                    "whisper_stream.window",
                    pid=pid,
                    index=len(blocks),
                    samples=pcm.size,
                    tail=tail,
                    elapsed_ms=round((time.perf_counter() - started) * 1000),
                )

        try:
            while (chunk := self._queue.get()) is not None:
                if self._cancelled:
                    return
                chunk = chunk.reshape(-1)
                pos = 0
                while pos < chunk.size:
                    count = min(WINDOW - used, chunk.size - pos)
                    buffer[used : used + count] = chunk[pos : pos + count]
                    used += count
                    pos += count
                    if used == WINDOW:
                        decode_window(buffer)
                        buffer[:OVERLAP] = buffer[-OVERLAP:]
                        used = retained = OVERLAP
            if self._cancelled:
                return
            if used > retained:
                decode_window(buffer[:used], tail=True)
            self._text = merge_blocks(blocks)
            self._completed_at = time.perf_counter()
            if debug:
                debug_log.log(
                    "whisper_stream.finish",
                    windows=len(blocks),
                    finalize_ms=self.finalize_ms,
                )
        except (OSError, ValueError) as error:
            # Missing worker, failed inference, or malformed reply: batch WAV fallback.
            debug_log.log("whisper_stream.failed", error=type(error).__name__)
        finally:
            self._done.set()
