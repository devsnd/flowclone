"""Replace the spoken clipboard key words with the clipboard contents."""

import re

import pyperclip

from config import config


def expand(text: str) -> str:
    keywords = str(config.get("clipboard_keywords") or "").strip()
    if not keywords:
        return text
    pattern = re.compile(rf"(?<!\w){re.escape(keywords)}(?!\w)", re.IGNORECASE)
    if not pattern.search(text):
        return text
    contents = pyperclip.paste()
    # A function, so backslashes in the clipboard aren't read as regex escapes.
    return pattern.sub(lambda _: contents, text)
