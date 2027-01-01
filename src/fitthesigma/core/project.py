"""The open project: contents, change notification, undo and saving."""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
import zipfile
import zlib
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fitthesigma import __version__
from fitthesigma.core.checks import damaged
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import (
    Fit,
    Graph,
    Matrix,
    Note,
    Script,
    Table,
    from_dict,
    frozen,
    to_dict,
    unique_name,
)

FORMAT_VERSION = 1
SECTIONS = {
    "tables": Table, "matrices": Matrix, "graphs": Graph,
    "fits": Fit, "notes": Note, "scripts": Script,
}
UNDO_LIMIT = 100
MAX_BYTES = 8 * 1024**3  # a project that unpacks to more than this is refused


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
        self._calculated: dict[str, tuple[tuple, list]] = {}  # state of each table after its last calculation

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
        raise FitTheSigmaError(f'There is no {kind} called "{key}"')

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
            self._recalculate()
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

    def _recalculate(self) -> None:
        """Update the calculated columns of the tables that changed."""
        old, self._calculated = self._calculated, {}
        for table in self.tables:
            state = table.state()
            if table.id not in old or old[table.id][0] != state[0]:
                table.recalculate()
                state = table.state()
            table.excluded = sorted({r for r in table.excluded if 0 <= r < table.rows})
            self._calculated[table.id] = state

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
        cursors = {g.id: g.cursors for g in self.graphs}
        target.append((label, self.snapshot()))
        self.restore(state)
        for graph in self.graphs:  # moving a cursor is not a step, so no step moves it back
            graph.cursors = cursors.get(graph.id, graph.cursors)
        self._recalculate()  # the state may have received rows since it was stored
        self.dirty = True
        self.notify()

    # data that arrive by themselves

    @property
    def busy(self) -> bool:
        """True in the middle of a command."""
        return self._depth > 0

    def extend(self, table: Table, new: dict[str, np.ndarray]) -> None:
        """Add rows at the end of a table, without an undo step. ``new`` maps ids of columns to values.

        The states that undo and redo go back to receive them too: undoing a change of colour must not
        throw away what an instrument measured in the meantime.
        """
        states = [] if self._depth else [t for _, state in (*self._undo, *self._redo) for t in state.get("tables", ())
                                         if t["id"] == table.id]
        made: dict[tuple, tuple] = {}  # the states share their arrays: so will the longer ones
        count = max(len(v) for v in new.values())

        def longer(key: str, old: np.ndarray, rows: int) -> np.ndarray:
            place = id(old), key, rows
            if place not in made:
                text = old.dtype.kind in "OU"
                out = np.full(rows + count, "" if text else np.nan, dtype=object if text else float)
                out[: len(old)] = old
                if key in new:
                    out[rows : rows + len(new[key])] = [f"{v:g}" for v in new[key]] if text else new[key]
                made[place] = frozen(out), old  # the old one is kept, so that its id is not used again
            return made[place][0]

        rows = table.rows
        for c in table.columns:
            if not c.formula:
                c.values = longer(c.id, c.values, rows)
        for t in states:
            rows = max((len(c["values"]) for c in t["columns"]), default=0)
            for c in t["columns"]:
                if not c["formula"]:
                    c["values"] = longer(c["id"], c["values"], rows)
        if not self._depth:
            self._recalculate()
            self.dirty = True
            self.notify()

    # files

    def save(self, path: str | os.PathLike, remember: bool = True) -> Path:
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(".sigma")
        write_state(self.snapshot(), path)
        if remember:
            self.path, self.dirty = path, False
        return path

    def load(self, path: str | os.PathLike) -> None:
        path = Path(path)
        state = read_state(path)
        self.restore(state)
        self._recalculate()
        self.path, self.dirty = path, False
        self._undo.clear()
        self._redo.clear()
        self.notify()

    def clear(self) -> None:
        self._calculated = {}
        self.restore({})
        self.path, self.dirty = None, False
        self._undo.clear()
        self._redo.clear()
        self.notify()


def write_state(state: dict, path: Path) -> None:
    """Write a snapshot to a file. It does not touch the open project, so it can run in another thread."""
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

    document = {"format": "fitthesigma", "version": FORMAT_VERSION, "app": __version__,
                **extract(state)}
    # Write next to the target and swap in one step: a crash cannot leave half a file.
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".sigma-", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream, zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED,
                                                                 compresslevel=3) as archive:
            archive.writestr("project.json", json.dumps(document, ensure_ascii=False, indent=1).encode("utf-8", "replace"))
            for key, array in arrays.items():
                buffer = io.BytesIO()
                np.save(buffer, array, allow_pickle=False)
                archive.writestr(f"arrays/{key}.npy", buffer.getvalue())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def read_state(path: Path) -> dict:
    try:
        with zipfile.ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
                raise FitTheSigmaError(f"{path.name} is too large to open")
            document = json.loads(archive.read("project.json").decode("utf-8"))
            if not isinstance(document, dict) or document.get("format") != "fitthesigma":
                raise FitTheSigmaError(f"{path.name} is not a FitTheSigma project")
            if document.get("version", 0) > FORMAT_VERSION:
                raise FitTheSigmaError(f"{path.name} was saved by a newer version. Update FitTheSigma to open it.")

            arrays: dict[str, np.ndarray] = {}

            def inject(value):
                if isinstance(value, dict):
                    if "$array" in value:
                        key = str(value["$array"])
                        if key not in arrays:  # read once, however many times it is used
                            arrays[key] = _read_array(archive, f"arrays/{key}.npy")
                        return arrays[key]
                    if "$text" in value:
                        return np.array([v if type(v) is str else str(v) for v in value["$text"]], dtype=object)
                    return {k: inject(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [inject(v) for v in value]
                return value

            state = {s: inject(document.get(s, [])) for s in SECTIONS}
            for section, cls in SECTIONS.items():  # validate before touching the open project
                for item in state[section]:
                    if name := damaged(from_dict(cls, item)):
                        raise ValueError(name)
            return state
    except FitTheSigmaError:
        raise
    except FileNotFoundError:
        raise FitTheSigmaError(f"File not found: {path}") from None
    except (zipfile.BadZipFile, zlib.error, LookupError, ValueError, TypeError, AttributeError, EOFError, ArithmeticError,
            MemoryError, RecursionError, NotImplementedError, RuntimeError) as exc:
        raise FitTheSigmaError(f"{path.name} is damaged or is not a FitTheSigma project") from exc


def _read_array(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    """An array of the project. The size it declares must be the size of its data."""
    data = io.BytesIO(archive.read(name))
    version = np.lib.format.read_magic(data)
    shape, _, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(data)
    if dtype.hasobject or math.prod(shape) * dtype.itemsize != len(data.getbuffer()) - data.tell():
        raise ValueError(name)
    data.seek(0)
    return np.load(data, allow_pickle=False)
