"""Preferences and recovery files, kept in the user's configuration folder."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

DEFAULTS = {
    "language": "", "theme": "system", "figure_follows_theme": True, "recent": [], "geometry": "", "state": "",
    "export_dpi": 300, "decimal": ".", "last_folder": "", "welcome": True, "instrument": {},
}


def config_dir() -> Path:
    if override := os.environ.get("FITTHESIGMA_CONFIG_DIR"):
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home())) / "FitTheSigma"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "FitTheSigma"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "fitthesigma"
    base.mkdir(parents=True, exist_ok=True)
    return base


class Settings:
    def __init__(self):
        self.values = dict(DEFAULTS)
        with contextlib.suppress(OSError, ValueError):
            stored = json.loads((config_dir() / "settings.json").read_text("utf-8"))
            self.values |= {k: v for k, v in stored.items() if k in DEFAULTS and type(v) is type(DEFAULTS[k])}

    def __getitem__(self, key: str):
        return self.values[key]

    def __setitem__(self, key: str, value) -> None:
        self.values[key] = value
        self.write()

    def write(self) -> None:
        with contextlib.suppress(OSError):  # a read-only profile must not stop the app
            path = config_dir() / "settings.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.values, indent=1), "utf-8")
            temporary.replace(path)

    def add_recent(self, path: Path) -> None:
        text = str(Path(path).resolve())
        self["recent"] = [text] + [p for p in self["recent"] if p != text][:9]
