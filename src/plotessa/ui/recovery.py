"""Copies of unsaved work, so a crash or a power cut loses at most a minute."""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

from plotessa.core.project import Project
from plotessa.ui.settings import config_dir


def folder() -> Path:
    path = config_dir() / "recovery"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def write(project: Project) -> None:
    base = folder() / str(os.getpid())
    project.save(base.with_suffix(".plotessa"), remember=False)
    base.with_suffix(".json").write_text(
        json.dumps({"path": str(project.path) if project.path else "", "time": time.time()}), "utf-8")


def discard(copy: Path | None = None) -> None:
    base = copy or folder() / f"{os.getpid()}.plotessa"
    for suffix in (".plotessa", ".json"):
        with contextlib.suppress(OSError):
            base.with_suffix(suffix).unlink(missing_ok=True)


def abandoned() -> list[tuple[Path, str, float]]:
    """Copies left by sessions that did not end normally: file, original path, time."""
    out = []
    for copy in folder().glob("*.plotessa"):
        if not copy.stem.isdigit() or _alive(int(copy.stem)):
            continue
        info = {"path": "", "time": copy.stat().st_mtime}
        with contextlib.suppress(OSError, ValueError):
            info |= json.loads(copy.with_suffix(".json").read_text("utf-8"))
        out.append((copy, info["path"], info["time"]))
    return sorted(out, key=lambda r: -r[2])
