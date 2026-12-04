"""Whisper API transcription."""

import io
import sys
import time

from openai import OpenAI, APIConnectionError, APITimeoutError

from config import (
    PROVIDER_LOCAL,
    PROVIDER_SPEC,
    PROVIDER_WHISPER_STREAM,
    config,
    scrub_secrets,
)
import whispercpp
from whisper_stream import Session


class TranscriptionError(RuntimeError):
    pass


def start_stream() -> Session | None:
    if not config.is_whisper_stream:
        return None
    model = config.get("whisper_model", "base")
    if model not in whispercpp.MODELS:
        return None
    return Session(model, config.get("language", "en"), config.whisper_prompt())


def model_name(stream: Session | None = None) -> str:
    """Provider and model transcribe() uses, e.g. for the transcription log."""
    if stream is not None:
        provider = PROVIDER_WHISPER_STREAM if stream.used else PROVIDER_LOCAL
        return f"{PROVIDER_SPEC[provider]['display']}: {stream.model}"
    if config.is_local:
        model = config.get("whisper_model", "base")
        return f"{PROVIDER_SPEC[PROVIDER_LOCAL]['display']}: {model}"
    return f"{config.provider_display_name}: {config.whisper_model}"


def latency_ms(start: float, stream: Session | None) -> int:
    if stream is not None and stream.used:
        elapsed = stream.finalize_ms
        if elapsed is not None:
            return elapsed
    return round((time.perf_counter() - start) * 1000)


def _transcribe_local(wav_bytes: bytes, stream: Session | None = None) -> str:
    model = stream.model if stream is not None else config.get("whisper_model", "base")
    language = stream.language if stream is not None else config.get("language", "en")
    prompt = stream.batch_prompt if stream is not None else config.whisper_prompt()
    if model not in whispercpp.MODELS:
        raise TranscriptionError(f"Unknown Whisper model: {model}")
    try:
        whispercpp.server.start(model)  # no-op if already running this model
        return whispercpp.server.transcribe(wav_bytes, language, prompt)
    except whispercpp.WhisperServerError as e:
        raise TranscriptionError(str(e)) from e


def _client() -> OpenAI:
    api_key = config.provider_api_key
    if not api_key:
        raise TranscriptionError(f"No API key for {config.provider_display_name}")
    kwargs = {"api_key": api_key, "timeout": 30.0}
    if config.provider_base_url:
        kwargs["base_url"] = config.provider_base_url
    return OpenAI(**kwargs)


def transcribe(wav_bytes: bytes, stream: Session | None = None) -> str:
    """Send WAV bytes to Whisper, return raw transcript. Retries once on network errors."""
    if not wav_bytes:
        return ""
    if stream is not None:
        text = stream.finish()
        if text is not None:
            stream.used = True
            return text
        print(
            "FlowClone: WhisperStream unavailable; using batch Whisper",
            file=sys.stderr,
        )
        return _transcribe_local(wav_bytes, stream)
    if config.is_local:
        return _transcribe_local(wav_bytes)

    client = _client()
    language = config.get("language", "en")
    prompt = config.whisper_prompt()
    model = config.whisper_model

    last_err: Exception | None = None
    for attempt in range(2):
        try:
            buf = io.BytesIO(wav_bytes)
            buf.name = "audio.wav"
            kwargs = {
                "model": model,
                "file": buf,
                "response_format": "text",
            }
            if language and language != "auto":
                kwargs["language"] = language
            if prompt:
                kwargs["prompt"] = prompt

            result = client.audio.transcriptions.create(**kwargs)
            text = result if isinstance(result, str) else getattr(result, "text", "")
            return (text or "").strip()
        except (APIConnectionError, APITimeoutError) as e:
            last_err = e
            if attempt == 0:
                time.sleep(0.5)
                continue
            raise TranscriptionError(f"Network error: {scrub_secrets(e)}") from e
        except Exception as e:
            raise TranscriptionError(scrub_secrets(e)) from e

    raise TranscriptionError(scrub_secrets(last_err) if last_err else "Unknown error")
