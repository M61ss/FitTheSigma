"""Redoes the pictures of the README from the examples:  python docs/make_screenshots.py

Nothing appears on screen: the window is drawn with the fonts of the system but never shown.
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["PLOTESSA_CONFIG_DIR"] = tempfile.mkdtemp()  # not the preferences of the installed app
os.environ["QT_SCALE_FACTOR"] = "2"  # sharp on high-resolution screens

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from plotessa.app import Application  # noqa: E402
from plotessa.ui.settings import Settings  # noqa: E402

SHOTS = [("pendulum", 0, "light", "fit_panel", "en"), ("spectrum", 2, "dark", "fit_panel", "en"),
         ("diffraction", 3, "dark", "properties", "en"), ("pendolo", 0, "light", "fit_panel", "it")]


def main() -> None:
    qt = QApplication([])
    settings = Settings()
    settings["language"], settings["theme"] = "en", "light"
    application = Application(qt, settings)
    for name, example, theme, tool, language in SHOTS:
        settings["theme"], settings["language"] = theme, language
        application._configure()
        window = application._window()
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.resize(1360, 820)
        window.show()
        window.example(example)
        window.show_tool(getattr(window, tool))
        for _ in range(5):
            application.ctx.flush()
            qt.processEvents()
        window.grab().save(str(ROOT / "docs" / "images" / f"{name}.png"))
        application.ctx.project.dirty = False
        window.close()
    from PIL import Image

    for name, *_ in SHOTS:  # a palette makes the files four times smaller, without visible loss
        path = ROOT / "docs" / "images" / f"{name}.png"
        Image.open(path).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
        print(path.name, path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
