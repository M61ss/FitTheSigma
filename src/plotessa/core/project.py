"""The open project: contents, change notification, undo and saving."""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from plotessa import __version__
from plotessa.core.errors import PlotessaError
from plotessa.core.model import (
    Fit,
    Graph,
    Matrix,
    Note,
    Script,
    Table,
    from_dict,
    to_dict,
    unique_name,
)

FORMAT_VERSION = 1
SECTIONS = {
    "tables": Table, "matrices": Matrix, "graphs": Graph,
    "fits": Fit, "notes": Note, "scripts": Script,
}
UNDO_LIMIT = 100


class Project:
    def __init__(self):
        self.tables: list[Table] = []
        self.matrices: list[Matrix] = []
        self.graphs: list[Graph] = []
        self.fits: list[Fit] = []
        self.notes: list[Note] = []
        self.scripts: list[Script] = []
        self.path: Path | None = None
        self.dirty = False
        self._listeners: list[Callable[[], None]] = []
        self._undo: list[tuple[str, dict]] = []
        self._redo: list[tuple[str, dict]] = []
        self._depth = 0

    # contents

    def items(self):
        for section in SECTIONS:
            yield from getattr(self, section)

    def get(self, item_id: str):
        return next((i for i in self.items() if i.id == item_id), None)

    def section_of(self, item) -> list:
        return next(getattr(self, s) for s, cls in SECTIONS.items() if isinstance(item, cls))

    def by_name(self, section: str, key: str):
        items = getattr(self, section)
        for item in items:
            if item.name == key:
                return item
        for item in items:
            if item.id == key:
                return item
        kind = {"tables": "table", "matrices": "matrix", "graphs": "graph", "fits": "fit",
                "notes": "note", "scripts": "script"}[section]
        raise PlotessaError(f'There is no {kind} called "{key}"')

    def unique_name(self, base: str) -> str:
        return unique_name(base, {i.name for i in self.items()})

    def fits_of(self, table_id: str) -> list[Fit]:
        return [f for f in self.fits if f.table == table_id]

    # change notification

    def subscribe(self, listener: Callable[[], None]) -> None:
        self._listeners.append(listener)

    def unsubscribe(self, listener: Callable[[], None]) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def notify(self) -> None:
        for listener in list(self._listeners):
            listener()

    # undo: whole-document snapshots that share the arrays

    def snapshot(self) -> dict:
        return {s: [to_dict(i) for i in getattr(self, s)] for s in SECTIONS}

    def restore(self, state: dict) -> None:
        for section, cls in SECTIONS.items():
            setattr(self, section, [from_dict(cls, d) for d in state.get(section, [])])

    @contextmanager
    def edit(self, label: str):
        """Group changes into one undo step. If the block fails, nothing changes."""
        if self._depth:  # part of a larger step
            self._depth += 1
            try:
                yield self
            finally:
                self._depth -= 1
            return
        before = self.snapshot()
        self._depth = 1
        try:
            yield self
            for table in self.tables:
                table.recalculate()
        except BaseException:
            self.restore(before)
            self._depth = 0
            self.notify()
            raise
        self._depth = 0
        self._undo.append((label, before))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self.dirty = True
        self.notify()

    @property
    def undo_label(self) -> str | None:
        return self._undo[-1][0] if self._undo else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1][0] if self._redo else None

    def undo(self) -> None:
        self._swap(self._undo, self._redo)

    def redo(self) -> None:
        self._swap(self._redo, self._undo)

    def _swap(self, source, target) -> None:
        if self._depth or not source:
            return
        label, state = source.pop()
        target.append((label, self.snapshot()))
        self.restore(state)
        self.dirty = True
        self.notify()

    # files

    def save(self, path: str | os.PathLike, remember: bool = True) -> Path:
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(".plotessa")
        arrays: dict[str, np.ndarray] = {}

        def extract(value):
            if isinstance(value, np.ndarray):
                if value.dtype.kind in "OU":
                    return {"$text": [str(v) for v in value]}
                key = f"a{len(arrays)}"
                arrays[key] = value
                return {"$array": key}
            if isinstance(value, dict):
                return {k: extract(v) for k, v in value.items()}
            if isinstance(value, list):
                return [extract(v) for v in value]
            if isinstance(value, np.generic):
                return value.item()
            return value

        document = {"format": "plotessa", "version": FORMAT_VERSION, "app": __version__,
                    **extract(self.snapshot())}
        # Write next to the target and swap in one step: a crash cannot leave half a file.
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".plotessa-", suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as stream, zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED,
                                                                     compresslevel=3) as archive:
                archive.writestr("project.json", json.dumps(document, ensure_ascii=False, indent=1))
                for key, array in arrays.items():
                    buffer = io.BytesIO()
                    np.save(buffer, array, allow_pickle=False)
                    archive.writestr(f"arrays/{key}.npy", buffer.getvalue())
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        if remember:
            self.path, self.dirty = path, False
        return path

    def load(self, path: str | os.PathLike) -> None:
        path = Path(path)
        state = read_state(path)
        self.restore(state)
        for table in self.tables:
            table.recalculate()
        self.path, self.dirty = path, False
        self._undo.clear()
        self._redo.clear()
        self.notify()

    def clear(self) -> None:
        self.restore({})
        self.path, self.dirty = None, False
        self._undo.clear()
        self._redo.clear()
        self.notify()


def read_state(path: Path) -> dict:
    try:
        with zipfile.ZipFile(path) as archive:
            document = json.loads(archive.read("project.json").decode("utf-8"))
            if not isinstance(document, dict) or document.get("format") != "plotessa":
                raise PlotessaError(f"{path.name} is not a Plotessa project")
            if document.get("version", 0) > FORMAT_VERSION:
                raise PlotessaError(f"{path.name} was saved by a newer version. Update Plotessa to open it.")

            def inject(value):
                if isinstance(value, dict):
                    if "$array" in value:
                        data = archive.read(f"arrays/{value['$array']}.npy")
                        return np.load(io.BytesIO(data), allow_pickle=False)
                    if "$text" in value:
                        return np.array(value["$text"], dtype=object)
                    return {k: inject(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [inject(v) for v in value]
                return value

            state = {s: inject(document.get(s, [])) for s in SECTIONS}
            for section, cls in SECTIONS.items():  # validate before touching the open project
                for item in state[section]:
                    from_dict(cls, item)
            return state
    except PlotessaError:
        raise
    except FileNotFoundError:
        raise PlotessaError(f"File not found: {path}") from None
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError, AttributeError, EOFError) as exc:
        raise PlotessaError(f"{path.name} is damaged or is not a Plotessa project") from exc
