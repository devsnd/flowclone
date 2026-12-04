import io
import subprocess
import threading
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np

import ai_processor
import transcription
import whisper_stream
from whisper_stream_text import clean_output, merge_blocks


class TextTests(unittest.TestCase):
    def test_rolling_revisions(self):
        capture = (
            "[Start speaking]\n\x1b[2K\rOld revision\x1b[2K\rHello world\n"
            "\x1b[2K\rWorld, again\rWorld, again now"
        )
        self.assertEqual(clean_output(capture), "Hello world again now")

    def test_vad_metadata_and_boundary(self):
        capture = (
            "### Transcription 0 START | t0 = 0 ms | t1 = 5000 ms\n"
            "[00:00:00.000 --> 00:00:02.000] Very very nice\n"
            "[00:00:02.000 --> 00:00:04.000] to meet [SPEAKER_TURN]\n"
            "### Transcription 0 END\n"
            "### Transcription 1 START | t0 = 4000 ms | t1 = 9000 ms\n"
            "[00:00:00.000 --> 00:00:03.000] To meet you.\n"
            "### Transcription 1 END\n"
        )
        self.assertEqual(clean_output(capture), "Very very nice to meet you.")
        self.assertEqual(
            merge_blocks(["One two", "TWO three", "Three four"]), "One two three four"
        )


class _Process:
    def __init__(self):
        self.pid = 123
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO()
        self.stderr = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def wait(self):
        return 0

    def poll(self):
        return None

    def kill(self):
        pass


class StreamTests(unittest.TestCase):
    def setUp(self):
        worker = whisper_stream.Worker()
        self.addCleanup(worker.stop)
        self.enterContext(patch.object(whisper_stream, "worker", worker))

    def test_preloaded_worker_reused_between_recordings(self):
        proc = _Process()
        audio = np.zeros(8000, dtype=np.float32)
        with (
            patch.object(
                whisper_stream.subprocess, "Popen", return_value=proc
            ) as spawn,
            patch.object(
                whisper_stream.Session, "_decode", side_effect=["first", "second"]
            ) as decode,
        ):
            worker = whisper_stream.worker
            worker.prepare("base", "en")
            decode.assert_not_called()
            for expected in ("first", "second"):
                session = whisper_stream.Session("base", "en", f"dictionary {expected}")
                session.feed(audio)
                self.assertEqual(session.finish(), expected)
            self.assertEqual(decode.call_count, 2)
            spawn.assert_called_once()
            self.assertEqual(spawn.call_args.args[0][-2:], ["en", ""])
            self.assertIs(worker._process, proc)
            self.assertFalse(proc.stdin.closed)

    def test_stop_prevents_existing_sessions_from_respawning(self):
        with patch.object(
            whisper_stream.subprocess, "Popen", return_value=_Process()
        ) as spawn:
            session = whisper_stream.Session("base", "en", None)
            whisper_stream.worker.stop()
            session.feed(np.zeros(8000, dtype=np.float32))
            self.assertIsNone(session.finish())
            spawn.assert_not_called()

    def test_settings_change_replaces_worker_and_rejects_stale_session(self):
        previous, current = _Process(), _Process()
        with patch.object(
            whisper_stream.subprocess, "Popen", side_effect=[previous, current]
        ) as spawn:
            worker = whisper_stream.worker
            worker.prepare("base", "en")
            stale = whisper_stream.Session("base", "en", None)
            worker.prepare("base", "de")
            stale.feed(np.zeros(8000, dtype=np.float32))
            self.assertIsNone(stale.finish())
            self.assertIs(worker._process, current)
            self.assertEqual(spawn.call_count, 2)

    def test_worker_stderr_is_discarded_by_default(self):
        with (
            patch.object(whisper_stream.debug_log, "is_enabled", return_value=False),
            patch.object(
                whisper_stream.subprocess, "Popen", return_value=_Process()
            ) as spawn,
        ):
            whisper_stream.worker.prepare("base", "en")
            self.assertEqual(spawn.call_args.kwargs["stderr"], subprocess.DEVNULL)

    def test_debug_logs_backend_and_timing_without_transcript(self):
        proc = _Process()
        proc.stderr = io.BytesIO(
            b"whisper_backend_init_gpu: using Vulkan0 backend\n"
            b"discard this unrelated message\n"
        )
        with (
            patch.object(whisper_stream.debug_log, "is_enabled", return_value=True),
            patch.object(whisper_stream.debug_log, "log") as log,
            patch.object(
                whisper_stream.subprocess, "Popen", return_value=proc
            ) as spawn,
            patch.object(
                whisper_stream.Session, "_decode", return_value="private text"
            ),
        ):
            session = whisper_stream.Session("base", "en", "dictionary for batch")
            session.feed(np.zeros(8000, dtype=np.float32))
            self.assertEqual(session.finish(), "private text")
            self.assertEqual(spawn.call_args.args[0][-2:], ["en", ""])
        calls = str(log.call_args_list)
        self.assertIn("using Vulkan0 backend", calls)
        self.assertIn("whisper_stream.window", calls)
        self.assertIn("whisper_stream.finish", calls)
        self.assertNotIn("unrelated message", calls)
        self.assertNotIn("private text", calls)

    def test_live_window_then_flush_with_overlap(self):
        decoded = threading.Event()
        windows = []

        def decode(_stdin, _stdout, pcm):
            windows.append(pcm.copy())
            decoded.set()
            return "hello there" if len(windows) == 1 else "there friend"

        with (
            patch.object(whisper_stream.subprocess, "Popen", return_value=_Process()),
            patch.object(whisper_stream.Session, "_decode", side_effect=decode),
        ):
            session = whisper_stream.Session("base", "en", None)
            audio = np.arange(whisper_stream.WINDOW + 99, dtype=np.float32)
            try:
                session.feed(audio[: whisper_stream.WINDOW])
                self.assertTrue(decoded.wait(2), "decode should run before release")
                session.feed(audio[whisper_stream.WINDOW :])
                self.assertEqual(session.finish(), "hello there friend")
                self.assertIsNotNone(session.finalize_ms)
            finally:
                session.cancel()
        self.assertEqual(len(windows), 2)
        np.testing.assert_array_equal(
            windows[1], audio[whisper_stream.WINDOW - whisper_stream.OVERLAP :]
        )

    def test_exact_window_does_not_decode_overlap_twice(self):
        with (
            patch.object(whisper_stream.subprocess, "Popen", return_value=_Process()),
            patch.object(
                whisper_stream.Session, "_decode", return_value="hello"
            ) as decode,
        ):
            stream = whisper_stream.Session("base", "en", None)
            stream.feed(np.zeros(whisper_stream.WINDOW, dtype=np.float32))
            self.assertEqual(stream.finish(), "hello")
            self.assertEqual(decode.call_count, 1)

    def test_missing_worker_falls_back_to_batch_and_logs_batch(self):
        with (
            patch.object(
                whisper_stream.subprocess, "Popen", side_effect=FileNotFoundError
            ),
            patch.object(transcription.whispercpp.server, "start") as start,
            patch.object(
                transcription.whispercpp.server, "transcribe", return_value="batch"
            ) as transcribe,
        ):
            stream = whisper_stream.Session("base", "en", "dictionary for batch")
            stream.feed(np.zeros(8000, dtype=np.float32))
            self.assertEqual(transcription.transcribe(b"wav", stream), "batch")
            self.assertFalse(stream.used)
            self.assertEqual(
                transcription.model_name(stream), "Local whisper.cpp: base"
            )
            start.assert_called_once_with("base")
            transcribe.assert_called_once_with(b"wav", "en", "dictionary for batch")

    def test_streaming_ai_prompts_target_only_the_spoken_input(self):
        with (
            patch.object(ai_processor, "_chat", return_value="result") as chat,
            patch.object(ai_processor, "cleanup_active", return_value=True),
        ):
            ai_processor.cleanup("dictation", streaming=True)
            self.assertIn(
                "overlapping audio windows", chat.call_args.args[0][0]["content"]
            )
            ai_processor.apply_command("selected", "command", streaming=True)
            self.assertIn(
                "only to COMMAND, not TEXT", chat.call_args.args[0][0]["content"]
            )
            ai_processor.transform_selection("selected", "instruction", streaming=True)
            self.assertIn(
                "only to INSTRUCTION, not TEXT", chat.call_args.args[0][0]["content"]
            )
            ai_processor.cleanup("dictation")
            self.assertNotIn(
                "overlapping audio windows", chat.call_args.args[0][0]["content"]
            )

    def test_streaming_cleanup_respects_disabled_ai(self):
        with (
            patch.object(ai_processor, "_chat") as chat,
            patch.object(ai_processor, "cleanup_active", return_value=False),
        ):
            self.assertEqual(
                ai_processor.cleanup("spoken words", streaming=True), "spoken words"
            )
            chat.assert_not_called()

    def test_streaming_ai_cleanup_keeps_custom_dictionary(self):
        with (
            patch.object(ai_processor, "_chat", return_value="result") as chat,
            patch.object(ai_processor, "cleanup_active", return_value=True),
            patch.object(
                type(ai_processor.config),
                "is_local",
                new_callable=PropertyMock,
                return_value=True,
            ),
            patch.object(
                ai_processor.config, "dictionary_words", return_value=["FlowClone"]
            ),
        ):
            ai_processor.cleanup("flow clone", streaming=True)
        self.assertIn("FlowClone", chat.call_args.args[0][0]["content"])


if __name__ == "__main__":
    unittest.main()
