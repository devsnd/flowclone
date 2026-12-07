"""System tray icon.

Windows: pystray on a daemon thread; emits Qt signals on click.
Linux: Qt's QSystemTrayIcon (StatusNotifierItem on KDE/GNOME), which needs
no extra system packages and supports menus under Wayland.
"""

from __future__ import annotations

import sys
import threading
from typing import Callable

from PIL import Image, ImageDraw

if sys.platform == "win32":
    import pystray

from config import config
import elevation
import theme

# Glyph colours: light mic for dark themes (assets/flowclone.ico), dark mic
# for light themes (assets/flowclone-dark.ico).
GLYPH_LIGHT = (240, 240, 244, 255)
GLYPH_DARK = (29, 29, 31, 255)
BADGE_RED = (255, 59, 48, 255)
BADGE_MARK = (255, 255, 255, 255)


def _draw_error_badge(img: Image.Image) -> None:
    """Red circle with a white exclamation mark in the bottom-right corner."""
    S = img.width
    draw = ImageDraw.Draw(img)
    r = S * 0.25
    cx = cy = S - r
    # Clear a ring around the badge so it stands apart from the glyph.
    gap = S * 0.04
    draw.ellipse((cx - r - gap, cy - r - gap, cx + r + gap, cy + r + gap), fill=(0, 0, 0, 0))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BADGE_RED)
    w = r * 0.3
    draw.rounded_rectangle(
        (cx - w / 2, cy - r * 0.62, cx + w / 2, cy + r * 0.2),
        radius=w / 2,
        fill=BADGE_MARK,
    )
    dot = w * 0.6
    dot_cy = cy + r * 0.5
    draw.ellipse((cx - dot, dot_cy - dot, cx + dot, dot_cy + dot), fill=BADGE_MARK)


def _build_icon_image(size: int = 64, color=GLYPH_LIGHT, error: bool = False) -> Image.Image:
    """Render a clean, thin-stroke mic glyph on a transparent background.

    Transparent background reads better than a filled circle in both light
    and dark Windows tray themes. Strokes are widened to stay legible at 16×16.
    """
    # Draw at 4x then downsample — gives us antialiased strokes at any tray size.
    scale = 4
    S = size * scale
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    white = color
    stroke = max(2, int(S * 0.07))
    half = stroke / 2

    cx = S / 2
    # Capsule body
    body_w = S * 0.36
    body_top = S * 0.18
    body_bot = S * 0.60
    draw.rounded_rectangle(
        (cx - body_w / 2, body_top, cx + body_w / 2, body_bot),
        radius=body_w / 2,
        outline=white,
        width=stroke,
    )

    # U-shaped stand
    stand_w = S * 0.56
    stand_top = S * 0.42
    stand_bot = S * 0.74
    # left vertical
    draw.line(
        (cx - stand_w / 2, stand_top, cx - stand_w / 2, stand_bot - stand_w / 2 * 0.45),
        fill=white,
        width=stroke,
    )
    # right vertical
    draw.line(
        (cx + stand_w / 2, stand_top, cx + stand_w / 2, stand_bot - stand_w / 2 * 0.45),
        fill=white,
        width=stroke,
    )
    # bottom arc
    arc_box = (
        cx - stand_w / 2,
        stand_bot - stand_w / 2,
        cx + stand_w / 2,
        stand_bot + stand_w / 2,
    )
    draw.arc(arc_box, start=0, end=180, fill=white, width=stroke)

    # stem
    stem_top = stand_bot + stand_w / 4
    stem_bot = S * 0.88
    draw.line((cx, stem_top, cx, stem_bot), fill=white, width=stroke)

    # base
    base_half = S * 0.13
    draw.line(
        (cx - base_half, stem_bot, cx + base_half, stem_bot),
        fill=white,
        width=stroke,
    )

    if error:
        _draw_error_badge(img)

    return img.resize((size, size), Image.LANCZOS)


def _icon_image(size: int = 64, error: bool = False) -> Image.Image:
    """Tray glyph for the current colour scheme."""
    light = theme.effective_scheme() == theme.SCHEME_LIGHT
    return _build_icon_image(size, GLYPH_DARK if light else GLYPH_LIGHT, error)


class Tray:
    def __init__(
        self,
        on_open_settings: Callable[[], None],
        on_quit: Callable[[], None],
        on_relaunch_admin: Callable[[], None] | None = None,
        on_restart: Callable[[], None] | None = None,
        on_copy_last_result: Callable[[], None] | None = None,
    ):
        self._on_open_settings = on_open_settings
        self._on_quit = on_quit
        self._on_relaunch_admin = on_relaunch_admin or elevation.relaunch_as_admin
        self._on_restart = on_restart
        self._on_copy_last_result = on_copy_last_result
        self._icon: pystray.Icon | None = None
        self._thread: threading.Thread | None = None
        self._error = ""

    def _menu(self) -> pystray.Menu:
        def open_settings(_icon, _item):
            self._on_open_settings()

        def copy_last_result(_icon, _item):
            self._on_copy_last_result()

        def quit_app(_icon, _item):
            self._on_quit()
            if self._icon is not None:
                self._icon.stop()

        def restart_app(_icon, _item):
            self._on_restart()
            if self._icon is not None:
                self._icon.stop()

        def run_as_admin(_icon, _item):
            # Launch elevated, then exit this non-elevated instance so the
            # user doesn't end up with two tray icons.
            if self._on_relaunch_admin():
                self._on_quit()
                if self._icon is not None:
                    self._icon.stop()

        is_admin = elevation.is_elevated()
        header = "FlowClone (admin)" if is_admin else "FlowClone"

        items = [
            pystray.MenuItem(header, None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Settings", open_settings, default=True),
        ]
        if self._on_copy_last_result:
            items.append(
                pystray.MenuItem("Copy last result to clipboard", copy_last_result)
            )
        if not is_admin:
            # Only show when non-admin — the option to re-elevate is only
            # meaningful when we currently can't inject into elevated targets.
            items.append(pystray.Menu.SEPARATOR)
            items.append(pystray.MenuItem("Run as administrator", run_as_admin))
        items.append(pystray.Menu.SEPARATOR)
        if self._on_restart and config.get("developer_mode", False):
            items.append(pystray.MenuItem("Restart", restart_app))
        items.append(pystray.MenuItem("Quit", quit_app))

        return pystray.Menu(*items)

    def start(self):
        image = _icon_image(error=bool(self._error))
        self._icon = pystray.Icon(
            "FlowClone",
            image,
            self._title(),
            self._menu(),
        )
        self._thread = threading.Thread(target=self._icon.run, daemon=True)
        self._thread.start()

    def stop(self):
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
        self._icon = None

    def refresh_menu(self):
        if self._icon is not None:
            self._icon.menu = self._menu()
            try:
                self._icon.update_menu()
            except Exception:
                pass

    def refresh_icon(self):
        if self._icon is not None:
            self._icon.icon = _icon_image(error=bool(self._error))

    def _title(self) -> str:
        return f"FlowClone\n{self._error}" if self._error else "FlowClone"

    def set_error(self, message: str):
        """Show a red exclamation mark (and `message` as tooltip); "" clears it."""
        self._error = message
        self.refresh_icon()
        if self._icon is not None:
            self._icon.title = self._title()

    def notify(self, title: str, message: str):
        if self._icon is not None:
            try:
                self._icon.notify(message, title)
            except Exception:
                pass


class _QtTray:
    """Linux tray built on QSystemTrayIcon. Same interface as Tray. Must be
    created/started on the Qt main thread; menu callbacks run there too."""

    def __init__(
        self,
        on_open_settings: Callable[[], None],
        on_quit: Callable[[], None],
        on_relaunch_admin: Callable[[], None] | None = None,
        on_restart: Callable[[], None] | None = None,
        on_copy_last_result: Callable[[], None] | None = None,
    ):
        self._on_open_settings = on_open_settings
        self._on_quit = on_quit
        self._on_restart = on_restart
        self._on_copy_last_result = on_copy_last_result
        self._icon = None
        self._menu = None
        self._restart_action = None
        self._error = ""

    def _on_activated(self, reason):
        from PyQt6.QtWidgets import QSystemTrayIcon

        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self._on_open_settings()

    def start(self):
        from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

        header = "FlowClone (root)" if elevation.is_elevated() else "FlowClone"
        self._menu = QMenu()
        title = self._menu.addAction(header)
        title.setEnabled(False)
        self._menu.addSeparator()
        self._menu.addAction("Settings").triggered.connect(
            lambda _checked=False: self._on_open_settings()
        )
        if self._on_copy_last_result:
            self._menu.addAction("Copy last result to clipboard").triggered.connect(
                lambda _checked=False: self._on_copy_last_result()
            )
        self._menu.addSeparator()
        if self._on_restart:
            self._restart_action = self._menu.addAction("Restart")
            self._restart_action.triggered.connect(
                lambda _checked=False: self._on_restart()
            )
        self._menu.addAction("Quit").triggered.connect(
            lambda _checked=False: self._on_quit()
        )
        self._menu.aboutToShow.connect(self.refresh_menu)
        self.refresh_menu()

        self._icon = QSystemTrayIcon(self._qicon())
        self._icon.setToolTip(self._tooltip())
        self._icon.setContextMenu(self._menu)
        self._icon.activated.connect(self._on_activated)
        self._icon.show()

    def stop(self):
        if self._icon is not None:
            self._icon.hide()
        self._icon = None

    def _qicon(self):
        from PIL.ImageQt import ImageQt
        from PyQt6.QtGui import QIcon, QPixmap

        return QIcon(QPixmap.fromImage(ImageQt(_icon_image(error=bool(self._error)))))

    def _tooltip(self) -> str:
        return f"FlowClone\n{self._error}" if self._error else "FlowClone"

    def refresh_icon(self):
        if self._icon is not None:
            self._icon.setIcon(self._qicon())

    def set_error(self, message: str):
        """Show a red exclamation mark (and `message` as tooltip); "" clears it."""
        self._error = message
        if self._icon is not None:
            self._icon.setIcon(self._qicon())
            self._icon.setToolTip(self._tooltip())

    def notify(self, title: str, message: str):
        from PyQt6.QtWidgets import QSystemTrayIcon

        if self._icon is not None:
            self._icon.showMessage(
                title, message, QSystemTrayIcon.MessageIcon.Warning, 10000
            )

    def refresh_menu(self):
        if self._restart_action is not None:
            self._restart_action.setVisible(bool(config.get("developer_mode", False)))


if sys.platform != "win32":
    Tray = _QtTray  # noqa: F811
