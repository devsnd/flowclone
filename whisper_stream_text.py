"""Clean stock whisper-stream stdout: pass a capture path or pipe it via stdin."""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections.abc import Iterable
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_MARKER = re.compile(r"^### Transcription \d+ (START|END)\b")
_STAMP = r"\d{2,}:\d{2}:\d{2}[.,]\d{3}"
_TIMES = re.compile(rf"^\[?{_STAMP}\s*-->\s*{_STAMP}\]?\s*")
_DIAGNOSTIC = re.compile(
    r"^(?:\[Start speaking\]|\[BLANK_AUDIO\]|\[Silence\]|"
    r"(?:whisper_[\w]+|ggml_[\w]+|main|system_info):.*)$", re.IGNORECASE
)


def _key(word: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFC", word).casefold() if c.isalnum()
    )


def merge_blocks(blocks: Iterable[str]) -> str:
    """Remove matching suffix/prefix words only at adjacent window boundaries."""
    result: list[str] = []
    previous: list[str] = []
    for block in blocks:
        words = block.split()
        if not words:
            previous = []
            continue
        keys = [_key(word) for word in words]
        overlap = 0
        for size in range(min(len(previous), len(keys)), 0, -1):
            if all(keys[:size]) and previous[-size:] == keys[:size]:
                overlap = size
                break
        result.extend(words[overlap:])
        previous = keys
    return " ".join(result)


def clean_output(output: str) -> str:
    """Keep the last revision of a rolling line and group timestamped VAD lines."""
    blocks: list[str] = []
    vad: list[str] | None = None
    for line in _ANSI.sub("", output).replace("\r\n", "\n").split("\n"):
        line = next(
            (part.strip() for part in reversed(line.split("\r")) if part.strip()), ""
        )
        marker = _MARKER.match(line)
        if marker:
            if vad is not None:
                blocks.append(" ".join(vad))
            vad = [] if marker[1] == "START" else None
            continue
        text = _TIMES.sub("", line).replace("[SPEAKER_TURN]", "").strip()
        if not text or _DIAGNOSTIC.fullmatch(text):
            continue
        if vad is None:
            blocks.append(text)
        else:
            vad.append(text)
    if vad is not None:
        blocks.append(" ".join(vad))
    return merge_blocks(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "capture", nargs="?", type=Path, help="whisper-stream stdout capture"
    )
    args = parser.parse_args()
    data = args.capture.read_bytes() if args.capture else sys.stdin.buffer.read()
    print(clean_output(data.decode("utf-8", errors="replace")))


if __name__ == "__main__":
    main()