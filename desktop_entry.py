"""App-menu launcher (XDG desktop entry) for running FlowClone from this checkout on Linux.

Writes $XDG_DATA_HOME/applications/flowclone.desktop (default
~/.local/share) plus a PNG icon converted from assets/flowclone.ico.
Re-install after moving the checkout; delete both files to uninstall.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
DATA_HOME = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
DESKTOP_FILE = DATA_HOME / "applications" / "flowclone.desktop"
ICON_FILE = DATA_HOME / "icons" / "hicolor" / "256x256" / "apps" / "flowclone.png"


def _quote(arg: str) -> str:
    # Desktop Entry spec: quote, escaping ", `, $ and \ with a backslash.
    escaped = "".join("\\" + c if c in '"`$\\' else c for c in arg)
    return f'"{escaped}"'


def _exec_line() -> str:
    main_py = str(REPO_ROOT / "main.py")
    uv = shutil.which("uv")
    if uv:
        args = [uv, "run", "--project", str(REPO_ROOT), main_py]
    else:
        venv_python = REPO_ROOT / ".venv" / "bin" / "python"
        if not venv_python.exists():
            raise RuntimeError(
                "Neither uv nor .venv/bin/python found; set up the project first."
            )
        args = [str(venv_python), main_py]
    return " ".join(_quote(a) for a in args)


def is_installed() -> bool:
    return DESKTOP_FILE.exists()


def install() -> None:
    """Write the desktop entry and icon. Raises OSError/RuntimeError on failure."""
    exec_line = _exec_line()

    ICON_FILE.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(REPO_ROOT / "assets" / "flowclone.ico") as ico:
        ico.save(ICON_FILE, format="PNG")  # PIL opens the largest ICO frame

    DESKTOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    DESKTOP_FILE.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=FlowClone\n"
        "Comment=Push-to-talk voice dictation\n"
        f"Exec={exec_line}\n"
        f"Path={REPO_ROOT}\n"
        "Icon=flowclone\n"
        "Terminal=false\n"
        "Categories=Utility;Accessibility;\n"
        "Keywords=dictation;voice;speech;whisper;\n",
        encoding="utf-8",
    )
