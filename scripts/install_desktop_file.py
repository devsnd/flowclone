"""Install a FlowClone launcher for Linux desktops (KDE, GNOME, ...).

Same as the "Add to app menu" button in Settings; see desktop_entry.py.

    uv run scripts/install_desktop_file.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import desktop_entry  # noqa: E402


def main():
    if sys.platform == "win32":
        sys.exit("Desktop files are for Linux only.")
    try:
        desktop_entry.install()
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"Wrote {desktop_entry.DESKTOP_FILE}")
    print(f"Wrote {desktop_entry.ICON_FILE}")


if __name__ == "__main__":
    main()
