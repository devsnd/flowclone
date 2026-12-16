import unittest
from unittest.mock import patch

import clipboard_keywords
from config import DEFAULTS, config


class ClipboardKeywordsTests(unittest.TestCase):
    def expand(self, text, clipboard="", **settings):
        with (
            patch.object(config, "_data", dict(DEFAULTS, **settings)),
            patch.object(
                clipboard_keywords.pyperclip, "paste", return_value=clipboard
            ) as self.paste,
        ):
            return clipboard_keywords.expand(text)

    def test_replaces_every_occurrence_ignoring_case(self):
        self.assertEqual(
            self.expand("See paste clipboard. PASTE CLIPBOARD!", r"C:\new\1"),
            r"See C:\new\1. C:\new\1!",
        )

    def test_custom_keywords_match_literally_and_as_whole_words(self):
        self.assertEqual(
            self.expand("clip (x) clipboard", "URL", clipboard_keywords="clip"),
            "URL (x) clipboard",
        )
        self.assertEqual(
            self.expand("clip (x) clipboard", "URL", clipboard_keywords="(X)"),
            "clip URL clipboard",
        )

    def test_clipboard_is_not_read_without_a_match_or_keywords(self):
        self.assertEqual(self.expand("hello", "secret"), "hello")
        self.paste.assert_not_called()
        text = "paste clipboard"
        self.assertEqual(self.expand(text, "secret", clipboard_keywords=" "), text)
        self.paste.assert_not_called()


if __name__ == "__main__":
    unittest.main()
