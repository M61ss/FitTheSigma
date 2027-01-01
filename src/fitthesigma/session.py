"""Everything the app can do, as plain method calls.

The interface and user scripts share this class (scripts know it as ``sp``). Each public
command is one undo step and is announced as a line of Python, so the history of a session
is a script that repeats it.
"""

from __future__ import annotations

import datetime
import functools
import inspect
import re
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import numpy as np

from fitthesigma.analysis import fitting, models, report
from fitthesigma.analysis.matrices import MATRIX_OPERATIONS, gridded, line_profile, mean
from fitthesigma.analysis.operations import OPERATIONS, Data, Grid, Output, with_unit
from fitthesigma.core import times
from fitthesigma.core.checks import damaged, out_of_range
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import (
    Annotation,
    Axis,
    Column,
    Cursor,
    Fit,
    FitParameter,
    Graph,
    Matrix,
    Note,
    Panel,
    Script,
    Table,
    Trace,
    Uncertainty,
    frozen,
    new_id,
    to_dict,
)
from fitthesigma.core.project import Project
from fitthesigma.io import readers, writers
from fitthesigma.io.instruments import Instrument
from fitthesigma.plotting.export import export
from fitthesigma.plotting.source import Source

STYLES = {
    "points": {"marker": "circle", "line": "none", "shape": "line"},
    "line": {"marker": "none", "line": "solid", "shape": "line"},
    "both": {"marker": "circle", "line": "solid", "shape": "line"},
    "bars": {"marker": "none", "line": "none", "shape": "bars"},
    "step": {"marker": "none", "line": "solid", "shape": "step"},
    "stems": {"marker": "circle", "line": "none", "shape": "stems"},
    "box": {"marker": "circle", "line": "none", "shape": "box", "marker_size": 3.0, "marker_open": True},
}
CHOICES = {
    "line": ("none", "solid", "dash", "dot", "dashdot"),
    "shape": ("line", "step", "bars", "stems", "box"),
    "marker": ("none", "circle", "square", "triangle", "diamond", "plus", "cross", "star", "dot"),
    "axis": ("left", "right"), "band": ("none", "confidence", "prediction"), "scale": ("linear", "log"),
    "ticks": ("in", "out", "both", "none"), "coords": ("panel", "data"),
    "display": times.KINDS,
    "legend": ("auto", "none", "custom", "top-left", "top-right", "bottom-left", "bottom-right"),
}


def _show(value) -> str:
    """The value as Python source. Long data are cut to "...": the history is meant to be read."""
    if isinstance(value, np.ndarray):
        return f"np.array({_show(list(value) if value.dtype.kind in 'mM' else value.tolist())})" if value.size <= 200 else "..."
    if isinstance(value, Path):
        return repr(str(value))
    if isinstance(value, (datetime.date, np.datetime64)):
        return f"np.datetime64('{np.datetime64(value)}')"
    if isinstance(value, (datetime.timedelta, np.timedelta64)):
        return f"np.timedelta64({np.timedelta64(value, 'us').astype(int)}, 'us')"
    if isinstance(value, np.generic):
        return _show(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return "np.nan" if np.isnan(value) else "np.inf" if value > 0 else "-np.inf"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k!r}: {_show(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        if len(value) > 200:
            return "..."
        inside = ", ".join(map(_show, value)) + ("," if isinstance(value, tuple) and len(value) == 1 else "")
        return f"[{inside}]" if isinstance(value, list) else f"({inside})"
    return repr(value)


def command(label: str):
    """Make a method an undo step that is written to the history."""
    def wrap(method):
        positional = [p.name for p in list(inspect.signature(method).parameters.values())[1:]
                      if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and p.default is inspect.Parameter.empty]

        @functools.wraps(method)
        def run(self, *args, **kwargs):
            outer = self._level == 0
            self._level += 1
            try:
                with self.project.edit(label):
                    result = method(self, *args, **kwargs)
            finally:
                self._level -= 1
            if outer:
                shown = [_show(a) for a in args]
                rest = dict(kwargs)
                for name in positional[len(args) :]:
                    if name in rest:
                        shown.append(_show(rest.pop(name)))
                    else:
                        break
                shown += [f"{k}={_show(v)}" if k.isidentifier() else f"**{{{k!r}: {_show(v)}}}" for k, v in rest.items()]
                self._announce(f"sp.{method.__name__}({', '.join(shown)})")
            return result
        return run
    return wrap


class TableView:
    """A table as scripts see it: ``t["V"]`` reads a column and ``t["V"] = values`` writes it."""

    def __init__(self, session: Session, table_id: str):
        self._session, self._id = session, table_id

    @property
    def _table(self) -> Table:
        table = self._session.project.get(self._id)
        if table is None:
            raise FitTheSigmaError("This table no longer exists")
        return table

    @property
    def name(self) -> str:
        return self._table.name

    @property
    def columns(self) -> list[str]:
        return [c.name for c in self._table.columns]

    def __getitem__(self, column: str) -> np.ndarray:
        return self._table.column(column).values.copy()

    def __setitem__(self, column: str, values) -> None:
        self._session.set_column(self.name, column, values)

    def __len__(self) -> int:
        return self._table.rows

    def sigma(self, column: str) -> np.ndarray | None:
        return self._table.sigma(self._table.column(column))

    def __repr__(self) -> str:
        return f"<table {self.name!r}: {len(self)} rows, columns {', '.join(self.columns)}>"


class FitView:
    """The outcome of ``sp.fit``: ``f["m"]``, ``f.errors["m"]``, ``f.stats``, ``f(x)``."""

    def __init__(self, fit: Fit):
        self.name = fit.name
        self.values = {p.name: p.value for p in fit.parameters}
        self.errors = {p.name: p.stderr for p in fit.parameters}
        self.covariance = np.array(fit.covariance)
        self.stats, self.warnings = dict(fit.stats), list(fit.warnings)
        self._fit = fit

    def __getitem__(self, name: str) -> float:
        return self.values[name]

    def __call__(self, x):
        return models.build(self._fit.model)(np.asarray(x, float) - self._fit.x_origin, *self._fit.values())

    def __repr__(self) -> str:
        return report.as_text(self._fit)


class Session:
    def __init__(self, translate: Callable[[str], str] = lambda text: text):
        self.project = Project()
        self.translate = translate
        self.source = Source(self.project, translate)
        self.project.subscribe(self.source.invalidate)
        self.history: list[str] = []
        self.on_command: Callable[[str], None] | None = None
        self._level = 0
        self._held: list[str] | None = None  # commands of the group being run

    @contextmanager
    def group(self, label: str):
        """Several commands as one undo step. If one fails, all are undone and none is recorded."""
        if self._held is not None:  # already inside a group
            yield
            return
        self._held = held = []
        try:
            with self.project.edit(label):
                yield
        except BaseException:
            self._held = None
            raise
        self._held = None
        for text in held:
            self._announce(text)

    def _announce(self, text: str) -> None:
        if self._held is not None:
            self._held.append(text)
            return
        self.history.append(text)
        if self.on_command:
            self.on_command(text)

    # --- lookups ----------------------------------------------------------------------

    def _table(self, key: str) -> Table:
        return self.project.by_name("tables", key)

    def _graph(self, key: str) -> Graph:
        return self.project.by_name("graphs", key)

    def _panel(self, graph: Graph, panel: int) -> Panel:
        if not 0 <= panel < len(graph.panels):
            raise FitTheSigmaError(f'Graph "{graph.name}" has no panel {panel}')
        return graph.panels[panel]

    def _trace(self, graph: str, trace: int, panel: int) -> Trace:
        p = self._panel(self._graph(graph), panel)
        if not 0 <= trace < len(p.traces):
            raise FitTheSigmaError(f"This panel has no trace {trace}")
        return p.traces[trace]

    def _uncertainty(self, table: Table, value) -> Uncertainty:
        """0.1 is absolute, "5%" relative, "auto" propagated, a name is a column, None is none."""
        if isinstance(value, Uncertainty):
            return value
        if value is None or value == "" or value == 0:
            return Uncertainty()
        if isinstance(value, (int, float, np.number)):
            return Uncertainty("constant", abs(float(value)))
        text = str(value).strip()
        if any(c.name == text for c in table.columns):
            return Uncertainty("column", column=table.column(text).id)
        if text == "auto":
            return Uncertainty("auto")
        number = readers.parse_number(text.rstrip("%"))
        if number is None:
            raise FitTheSigmaError(f'"{text}" is not an uncertainty. Use a number, a percentage such as 5%, or a column name.')
        return Uncertainty("percent" if text.endswith("%") else "constant", abs(number))

    @staticmethod
    def _assign(target, values: dict, allowed: Iterable[str] | None = None) -> None:
        names = {f.name for f in fields(target)} - {"id", "values", "columns", "panels", "traces", "annotations", "cursors"}
        for key, value in values.items():
            if key not in names or (allowed is not None and key not in allowed):
                raise FitTheSigmaError(f"Unknown property: {key}")
            if key in CHOICES and isinstance(getattr(target, key), str) and value not in CHOICES[key]:
                raise FitTheSigmaError(f"{key}: choose one of {', '.join(CHOICES[key])}")
            current = getattr(target, key)
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, float) and value is not None:
                value = float(value)
            setattr(target, key, value)
        if name := out_of_range(target):
            raise FitTheSigmaError(f"{name}: {getattr(target, name)} is out of range")

    # --- project ----------------------------------------------------------------------

    def new(self) -> None:
        self.project.clear()
        self._announce("sp.new()")

    def open(self, path: str | Path) -> None:
        self.project.load(path)
        self._announce(f"sp.open({str(path)!r})")

    def save(self, path: str | Path | None = None) -> Path:
        path = path or self.project.path
        if path is None:
            raise FitTheSigmaError("Choose a file name for the project")
        saved = self.project.save(path)
        self._announce(f"sp.save({str(saved)!r})")
        return saved

    def undo(self) -> None:
        self.project.undo()

    def redo(self) -> None:
        self.project.redo()

    @command("Rename")
    def rename(self, name: str, new: str) -> None:
        item = self._any(name)
        new = new.strip()
        if not new:
            raise FitTheSigmaError("The name cannot be empty")
        if any(i.name == new and i is not item for i in self.project.items()):
            raise FitTheSigmaError(f'There is already something called "{new}"')
        item.name = new

    @command("Delete")
    def delete(self, name: str) -> None:
        item = self._any(name)
        self.project.section_of(item).remove(item)
        if isinstance(item, Table):
            for fit in self.project.fits_of(item.id):
                self.project.fits.remove(fit)
        gone = {item.id}
        alive = {f.id for f in self.project.fits}
        for graph in self.project.graphs:
            for panel in graph.panels:
                panel.traces = [t for t in panel.traces if t.table not in gone and t.matrix not in gone
                                and (not t.fit or t.fit in alive)]

    @command("Duplicate")
    def duplicate(self, name: str) -> str:
        from fitthesigma.core.model import from_dict

        item = self._any(name)
        data = to_dict(item)
        data["id"], data["name"] = new_id(), self.project.unique_name(item.name)
        copy = from_dict(type(item), data)
        self.project.section_of(item).append(copy)
        return copy.name

    def _any(self, name: str):
        for match in (lambda i: i.name == name, lambda i: i.id == name):
            for item in self.project.items():
                if match(item):
                    return item
        raise FitTheSigmaError(f'There is nothing called "{name}"')

    # --- tables -----------------------------------------------------------------------

    def table(self, name: str) -> TableView:
        return TableView(self, self._table(name).id)

    @command("Import")
    def load(self, path: str | Path) -> list[str]:
        """Read a data file into new tables and matrices. Returns their names."""
        return self._add_loaded(readers.read(path))

    @command("Import")
    def load_text(self, path: str | Path, delimiter: str = ",", decimal: str = ".", header_row: int = -1,
                  unit_row: int = -1, first_row: int = 0) -> list[str]:
        """Read a text file with explicit settings instead of automatic detection."""
        path = Path(path)
        try:
            text, _ = readers.decode(path.read_bytes())
        except OSError:
            raise FitTheSigmaError(f"File not found: {path}") from None
        fmt = readers.TextFormat(delimiter, decimal, header_row, unit_row, first_row)
        return self._add_loaded([readers.parse_text(text, fmt, path.stem)])

    def _add_loaded(self, items: list[readers.Loaded]) -> list[str]:
        names = []
        for item in items:
            name = self.project.unique_name(item.name)
            if item.matrix is not None:
                self.project.matrices.append(Matrix(name, frozen(item.matrix), *item.x_scale, *item.y_scale))
            else:
                self.project.tables.append(Table(name, [self._new_column(n, v, u) for n, u, v in item.columns]))
            names.append(name)
        return names

    @command("New table")
    def new_table(self, name: str = "Table", columns: dict | None = None, rows: int = 0) -> str:
        """``columns`` maps names to values. Without it, the table has two empty columns."""
        table = Table(self.project.unique_name(name))
        if columns is None:
            blank = frozen(np.full(max(rows, 1), np.nan))
            table.columns = [Column("x", blank), Column("y", blank)]
        for key, values in (columns or {}).items():
            label, unit = readers.split_unit(key)
            table.columns.append(self._new_column(table.unique_column_name(label), values, unit))
        self.project.tables.append(table)
        return table.name

    def _new_column(self, name: str, values, unit: str = "") -> Column:
        values, display = self._timed(values)
        return Column(name, self._values(values), unit, display=display)

    @staticmethod
    def _timed(values) -> tuple[object, str]:
        """Dates and durations of Python or NumPy as seconds, and how to show them."""
        array = np.asarray(values)
        if array.dtype.kind == "O" and array.size and all(isinstance(v, (datetime.date, datetime.timedelta)) for v in array.flat):
            try:
                array = array.astype("datetime64[us]" if isinstance(array.flat[0], datetime.date) else "timedelta64[us]")
            except (TypeError, ValueError) as exc:
                raise FitTheSigmaError("Dates and durations cannot be mixed in a column") from exc
        if array.dtype.kind in "mM":
            display, seconds = times.from_numpy(array)
            return seconds, display
        return values, "number"

    @staticmethod
    def _values(values) -> np.ndarray:
        array = np.atleast_1d(np.asarray(values))
        if array.ndim != 1:
            raise FitTheSigmaError("A column needs a one-dimensional list of values")
        if array.dtype.kind in "biuf":
            return frozen(array.astype(float))  # always a copy, so later changes to the caller's array do not leak in
        if array.dtype.kind in "OU":
            try:
                return frozen(array.astype(float))
            except (TypeError, ValueError):
                return frozen(np.array([str(v) for v in array], dtype=object))
        raise FitTheSigmaError("These values cannot be stored in a column")

    @command("Add column")
    def add_column(self, table: str, name: str = "", values=None, unit: str = "", formula: str = "",
                   uncertainty=None, position: int | None = None) -> str:
        t = self._table(table)
        if not name:
            used = {c.name for c in t.columns}
            name = next(n for n in map(readers.default_name, range(10_000)) if n not in used)
        column = Column(t.unique_column_name(name), unit=unit, formula=formula)
        if values is not None:
            values, column.display = self._timed(values)
        column.values = self._values(values) if values is not None else frozen(np.full(t.rows, np.nan))
        column.uncertainty = Uncertainty("auto") if formula and uncertainty is None else self._uncertainty(t, uncertainty)
        t.columns.insert(len(t.columns) if position is None else position, column)
        return column.name

    @command("Change column")
    def set_column(self, table: str, column: str, values) -> None:
        """Replace all values, creating the column if needed. A new name can end with the unit: "V (mV)"."""
        t = self._table(table)
        units = {c.name: c.unit for c in t.columns}
        if column not in units:
            label, unit = readers.split_unit(column)
            if label not in units:
                self.add_column(table, label, values, unit)
                return
            if units[label] != unit:  # the same quantity in another unit is another column
                self.add_column(table, column, values)
                return
            column = label
        c = t.column(column)
        values, display = self._timed(values)
        if display != "number":
            c.display = display
        c.values, c.formula = self._values(values), ""

    @command("Column settings")
    def column(self, table: str, column: str, **settings) -> None:
        """Set name, unit, formula, uncertainty, comment, decimals or display.

        display  "number", "date" or "time" (h:mm:ss). The last two show a number of seconds;
                 a column of text is read
        """
        t = self._table(table)
        c = t.column(column)
        if "uncertainty" in settings:
            c.uncertainty = self._uncertainty(t, settings.pop("uncertainty"))
            if c.uncertainty.column == c.id:
                raise FitTheSigmaError("A column cannot be its own uncertainty")
        if "formula" in settings:
            formula = (settings.pop("formula") or "").strip()
            if formula:
                from fitthesigma.core.expressions import parse

                parse(formula)
                if not c.formula and c.uncertainty.kind == "none":
                    c.uncertainty = Uncertainty("auto")
            elif c.uncertainty.kind == "auto":
                c.uncertainty = Uncertainty()
            c.formula = formula
        if "name" in settings:
            t.rename_column(c, settings.pop("name"))
        kind = settings.get("display", "number")
        if c.is_text and kind in ("date", "time"):
            found = times.read_column(list(c.values), readers.MISSING)
            if found is None or found[0] != kind:
                raise FitTheSigmaError(f'Column "{c.name}" contains text that is not a date or a time')
            c.values = frozen(found[1])
        self._assign(c, settings, ("unit", "comment", "decimals", "display"))

    @command("Edit cells")
    def set_cells(self, table: str, row: int, column: int, cells: Sequence[Sequence[str]]) -> None:
        """Write a block of texts, as typed or pasted, starting at (row, column)."""
        t = self._table(table)
        width = max((len(r) for r in cells), default=0)
        while len(t.columns) < column + width:
            self.add_column(table)
        for j in range(width):
            c = t.columns[column + j]
            if c.formula:
                raise FitTheSigmaError(f'Column "{c.name}" is calculated by a formula. Remove the formula to edit it.')
            texts = [r[j] if j < len(r) else "" for r in cells]
            size = max(len(c.values), row + len(texts))
            if not c.is_text and not np.isfinite(c.values).any() and any(v.strip() for v in texts):
                found = times.read_column(texts)  # an empty column takes the kind of what is typed first
                c.display = found[0] if found else "number"
                numbers = [None if np.isnan(v) else v for v in found[1]] if found else [readers.parse_number(v) for v in texts]
            elif c.display != "number" and not c.is_text:
                numbers = [times.parse(v, c.display) for v in texts]
            else:
                numbers = [readers.parse_number(v) for v in texts]
            if any(n is None and v.strip() for n, v in zip(numbers, texts)) and not c.is_text:
                if np.isfinite(c.values).any():
                    bad = next(v for n, v in zip(numbers, texts) if n is None and v.strip())
                    if c.display == "date":
                        raise FitTheSigmaError(f'"{bad}" is not a date')
                    if c.display == "time":
                        raise FitTheSigmaError(f'"{bad}" is not a time, h:mm:ss')
                    raise FitTheSigmaError(f'"{bad}" is not a number')
                c.display = "number"
                c.values = frozen(np.full(len(c.values), "", dtype=object))
            if c.is_text:
                new = np.full(size, "", dtype=object)
                new[: len(c.values)] = c.values
                new[row : row + len(texts)] = texts
            else:
                new = np.full(size, np.nan)
                new[: len(c.values)] = c.values
                new[row : row + len(texts)] = [np.nan if n is None else n for n in numbers]
            c.values = frozen(new)

    def append(self, table: str, values: dict) -> None:
        """Add rows at the end of a table, as an instrument measures them: ``sp.append("Run", {"t": 1.5, "V": 0.2})``.

        It is not an undo step, and undoing something else does not take the new rows away.
        """
        t = self._table(table)
        new = {}
        for name, v in values.items():
            c = t.column(name)
            if c.formula:
                raise FitTheSigmaError(f'Column "{c.name}" is calculated by a formula. Remove the formula to edit it.')
            new[c.id] = self._values(v)
            if new[c.id].dtype.kind != "f":
                raise FitTheSigmaError("Only numbers can be added while measuring")
        if new:
            self.project.extend(t, new)

    @staticmethod
    def instrument(address: str, baud: int = 9600, ending: str = "\n", timeout: float = 2.0) -> Instrument:
        """Talk to an instrument in lines of text: ``with sp.instrument("COM3") as dmm: print(dmm.ask("MEAS:VOLT?"))``.

        The address is a serial port or a VISA address, such as "TCPIP::192.168.1.5::INSTR". ``read()`` and ``ask()``
        return None if nothing arrives within ``timeout`` seconds.
        """
        return Instrument(address, baud, ending, timeout)

    @command("Insert rows")
    def insert_rows(self, table: str, row: int, count: int = 1) -> None:
        t = self._table(table)
        for c in t.columns:
            if not c.formula:
                c.values = frozen(np.insert(c.values, min(row, len(c.values)), ["" if c.is_text else np.nan] * count))
        t.excluded = [r + count if r >= row else r for r in t.excluded]

    @command("Delete rows")
    def delete_rows(self, table: str, rows: Sequence[int]) -> None:
        t = self._table(table)
        gone = {r for r in rows if 0 <= r < t.rows}
        for c in t.columns:
            c.values = frozen(np.delete(c.values, sorted(gone)))
        t.excluded = [r - sum(g < r for g in gone) for r in t.excluded if r not in gone]

    @command("Delete columns")
    def delete_columns(self, table: str, columns: Sequence[str]) -> None:
        t = self._table(table)
        gone = {t.column(c).id for c in columns}
        t.columns = [c for c in t.columns if c.id not in gone]
        for c in t.columns:
            if c.uncertainty.column in gone:
                c.uncertainty = Uncertainty()
        for graph in self.project.graphs:
            for panel in graph.panels:
                panel.traces = [tr for tr in panel.traces if not {tr.x, tr.y} & gone]

    @command("Move column")
    def move_column(self, table: str, column: str, position: int) -> None:
        t = self._table(table)
        c = t.column(column)
        t.columns.remove(c)
        t.columns.insert(position, c)

    @command("Sort")
    def sort(self, table: str, by: str, descending: bool = False) -> None:
        t = self._table(table)
        key = t.column(by).values
        if t.column(by).is_text:
            order = np.array(sorted(range(len(key)), key=lambda i: key[i], reverse=descending))
        else:
            order = np.argsort(-key if descending else key, kind="stable")  # missing values go last either way
        for c in t.columns:
            c.values = frozen(c.values[order])
        excluded = set(t.excluded)
        t.excluded = [i for i, old in enumerate(order.tolist()) if old in excluded]

    @command("Exclude points")
    def exclude(self, table: str, rows: Sequence[int], excluded: bool = True) -> None:
        """Leave rows out of fits and analysis, without deleting them."""
        t = self._table(table)
        t.excluded = sorted(set(t.excluded) | set(rows) if excluded else set(t.excluded) - set(rows))

    # --- matrices ---------------------------------------------------------------------

    @command("New matrix")
    def new_matrix(self, name: str, values, x0: float = 0.0, dx: float = 1.0, y0: float = 0.0, dy: float = 1.0) -> str:
        array = np.array(values, float)
        if array.ndim != 2 or not array.size:
            raise FitTheSigmaError("A matrix needs rows and columns")
        self.project.matrices.append(Matrix(self.project.unique_name(name), frozen(array), x0, dx, y0, dy))
        return self.project.matrices[-1].name

    @command("Matrix settings")
    def matrix(self, name: str, **settings) -> None:
        m = self.project.by_name("matrices", name)
        self._assign(m, settings, ("x0", "dx", "y0", "dy", "x_label", "y_label", "z_label"))
        if not (m.dx and m.dy and np.isfinite([m.x0, m.dx, m.y0, m.dy]).all()):
            raise FitTheSigmaError("The steps of a matrix cannot be zero")

    @command("Extract profile")
    def profile(self, matrix: str, along: str = "x", at: float | None = None) -> str:
        """One line of a matrix as a table; without ``at``, the average of all lines."""
        m = self.project.by_name("matrices", matrix)
        if along not in ("x", "y"):
            raise FitTheSigmaError("Profiles run along x or y")
        axis, other = (m.x, m.y) if along == "x" else (m.y, m.x)
        data = m.values if along == "x" else m.values.T
        values = mean(data, axis=0) if at is None else data[int(np.argmin(np.abs(other - at)))]
        label, unit = readers.split_unit(m.x_label if along == "x" else m.y_label)
        z_label, z_unit = readers.split_unit(m.z_label)
        name = self.project.unique_name(f"{m.name} {along}")
        self.project.tables.append(Table(name, [Column(label or along, frozen(axis), unit),
                                                Column(z_label or "z", frozen(values.copy()), z_unit)]))
        return name

    @staticmethod
    def _as_grid(m: Matrix) -> Grid:
        return Grid(m.values, m.x0, m.dx, m.y0, m.dy, m.x_label, m.y_label, m.z_label)

    def _add_grid(self, name: str, grid: Grid) -> str:
        m = Matrix(self.project.unique_name(name), frozen(grid.values), *map(float, (grid.x0, grid.dx, grid.y0, grid.dy)),
                   grid.x_label, grid.y_label, grid.z_label)
        if damaged(m):
            raise FitTheSigmaError("The result has numbers that are too large")
        self.project.matrices.append(m)
        return m.name

    @command("Matrix from columns")
    def to_matrix(self, table: str, x: str, y: str, z: str, columns: int = 0, rows: int = 0, method: str = "linear",
                  name: str | None = None) -> str:
        """Turn points (x, y, z) into a matrix.

        Points already on a regular grid keep it, unless sizes are given. The others are interpolated
        ("linear", "cubic", "nearest") or averaged in each cell ("mean").
        """
        t = self._table(table)
        chosen = [t.column(c) for c in (x, y, z)]
        for c in chosen:
            if c.is_text:
                raise FitTheSigmaError(f'Column "{c.name}" contains text')
        keep = t.included()
        grid = gridded(*(c.values[keep] for c in chosen), int(columns), int(rows), method)
        grid.x_label, grid.y_label, grid.z_label = (with_unit(c.name, c.measured_in) for c in chosen)
        return self._add_grid(name or chosen[2].name, grid)

    @command("Matrix operation")
    def transform(self, matrix: str, operation: str, name: str | None = None, **options) -> str:
        """Run an operation on a matrix ("smooth", "background", "fft", "formula"...). The result is a new matrix."""
        m = self.project.by_name("matrices", matrix)
        op = MATRIX_OPERATIONS.get(operation)
        if op is None:
            raise FitTheSigmaError(f"Unknown operation: {operation}")
        others = {other.name: other.values for other in self.project.matrices}
        return self._add_grid(name or f"{self.translate(op.label)} {m.name}", op.run(self._as_grid(m), others, **options))

    @command("Extract profile")
    def line_profile(self, matrix: str, start: Sequence[float], end: Sequence[float], width: float = 1.0,
                     replace: str | None = None) -> str:
        """Values of a matrix along the segment from ``start`` to ``end``, as a table.

        ``width`` averages that many cells across the segment. ``replace`` is the table of an earlier
        profile to use again. The distance is given if x and y have the same unit.
        """
        m = self.project.by_name("matrices", matrix)
        x, y, z = line_profile(self._as_grid(m), tuple(start), tuple(end), width)
        (x_name, x_unit), (y_name, y_unit), (z_name, z_unit) = map(readers.split_unit, (m.x_label, m.y_label, m.z_label))
        columns = [(x_name or "x", x_unit, x), (y_name or "y", y_unit, y), (z_name or "z", z_unit, z)]
        if x_unit == y_unit:
            columns.insert(0, (self.translate("Distance"), x_unit, np.hypot(x - x[0], y - y[0])))
        if replace is not None:
            t = self._table(replace)
            if len(t.columns) < len(columns):
                raise FitTheSigmaError(f'Table "{t.name}" does not hold a profile')
            t.excluded = []
            t.columns = t.columns[: len(columns)]
            for c, (_, _, values) in zip(t.columns, columns):
                c.values, c.formula = frozen(values), ""
            return t.name
        t = Table(self.project.unique_name(f"{self.translate('Profile')} {m.name}"))
        for name, unit, values in columns:
            t.columns.append(Column(t.unique_column_name(name), frozen(values), unit))
        self.project.tables.append(t)
        return t.name

    # --- graphs -----------------------------------------------------------------------

    def _next_color(self, panel: Panel) -> str:
        used = [t.color for t in panel.traces if t.kind != "image"]
        return next((f"c{i}" for i in range(1, 9) if f"c{i}" not in used), "c1")

    @command("Plot")
    def plot(self, table: str, x: str | None, y: str | Sequence[str], style: str = "points", graph: str | None = None,
             panel: int = 0, axis: str = "left") -> str:
        """Plot columns against ``x`` (None: row number). Adds to ``graph`` if given.

        ``x`` may be a column of text: its names stand along the axis. With style "box", ``x`` groups
        the values, and None gives one box for each column.
        """
        t = self._table(table)
        if style not in STYLES:
            raise FitTheSigmaError(f"Unknown style: {style}. Use one of {', '.join(STYLES)}.")
        x_column = t.column(x) if x else None
        names = [y] if isinstance(y, str) else list(y)
        if not names:
            raise FitTheSigmaError("Choose at least one column to plot")
        for column in map(t.column, names):
            if column.is_text:
                raise FitTheSigmaError(f'Column "{column.name}" contains text')
        g = self._new_graph(names[0]) if graph is None else self._graph(graph)
        p = self._panel(g, panel)
        for name in names:
            look = dict(STYLES[style])
            if style == "points" and t.rows > 2000:
                look["marker_size"] = 2.5
            alone = style == "box" and x_column is None  # its name is on the axis: no need of a colour or of the legend
            p.traces.append(Trace(table=t.id, x=x_column.id if x_column else "", y=t.column(name).id, axis=axis,
                                  color="c1" if alone else self._next_color(p), in_legend=not alone, **look))
        return g.name

    @command("Change x")
    def against(self, graph: str, table: str, x: str | None, panel: int = 0) -> None:
        """Draw the curves of a table against another of its columns (None: row number).

        Their fits were made with the old x: they are hidden, not deleted.
        """
        g, t = self._graph(graph), self._table(table)
        column, p = t.column(x) if x else None, self._panel(g, panel)
        panels = g.x_group(p)
        curves = [c for q in panels for c in q.traces if c.kind == "xy" and c.table == t.id]
        if not curves:
            raise FitTheSigmaError(f'This panel has no curve of table "{t.name}"')
        new = column.id if column else ""
        drawn = {c.y for c in curves if c.x != new}
        old = {f.id for f in self.project.fits if f.table == t.id and f.y in drawn and f.x != new}
        for c in curves:
            c.x = new
        for q in panels:
            for c in q.traces:
                if c.kind in ("fit", "residuals") and c.fit in old:
                    c.visible = False
            q.x.label, q.x.min, q.x.max = "", None, None  # they were those of the old quantity

    def _new_graph(self, name: str) -> Graph:
        g = Graph(self.project.unique_name(f"{self.translate('Graph')} {name}"))
        self.project.graphs.append(g)
        return g

    @command("Plot matrix")
    def plot_matrix(self, matrix: str, contours: int = 0, image: bool = True, colormap: str = "viridis",
                    surface: bool = False) -> str:
        """Draw a matrix as an image, as contour lines, or as a surface in space."""
        m = self.project.by_name("matrices", matrix)
        g = self._new_graph(m.name)
        trace = Trace(kind="image", matrix=m.id, colormap=colormap, marker="none")
        self._assign(trace, {"contours": contours, "show_image": image, "surface": surface, "line": "solid" if surface else "none"})
        g.panels[0].traces.append(trace)
        return g.name

    @command("Plot function")
    def plot_function(self, expression: str, graph: str | None = None, panel: int = 0) -> str:
        """Draw a formula in x, on its own or over data."""
        from fitthesigma.core.expressions import ExpressionError, free_parameters, parse

        expr = parse(expression)
        if unknown := free_parameters(expr):
            raise ExpressionError(f"Unknown name in formula: {unknown[0]}")
        g = self._new_graph("f(x)") if graph is None else self._graph(graph)
        p = self._panel(g, panel)
        p.traces.append(Trace(kind="function", expression=expr.text, line="solid", marker="none",
                              color=self._next_color(p)))
        return g.name

    @command("Trace style")
    def style(self, graph: str, trace: int = 0, panel: int = 0, **settings) -> None:
        """Change how a trace looks, e.g. ``sp.style("Graph", 0, color="c2", marker="square")``."""
        if expression := settings.get("expression"):
            from fitthesigma.core.expressions import parse

            parse(expression)
        if settings.get("factor") == 0:
            raise FitTheSigmaError("A curve cannot be multiplied by zero")
        target = self._trace(graph, trace, panel)
        self._assign(target, settings)
        if target.kind == "xy" and {"factor", "offset"} & set(settings):
            for curve in self._fits_of(self._graph(graph).panels[panel], target):
                curve.factor, curve.offset = target.factor, target.offset

    def _fits_of(self, panel: Panel, data: Trace) -> list[Trace]:
        """The fits of a curve that are drawn with it."""
        mine = {f.id for f in self.project.fits if (f.table, f.x, f.y) == (data.table, data.x, data.y)}
        return [t for t in panel.traces if t.kind == "fit" and t.fit in mine]

    @command("Stack curves")
    def stack(self, graph: str, step: float | None = None, panel: int = 0) -> float:
        """Draw each curve above the one before, to compare them without overlaps.

        ``step`` is the distance between curves, chosen by itself if missing; 0 puts them back.
        On a logarithmic axis each curve is multiplied by ``step`` once more than the one before.
        Only the drawing changes. Returns the step.
        """
        p = self._panel(self._graph(graph), panel)
        curves = [t for t in p.traces if t.kind == "xy" and t.visible and t.shape != "box"]
        if len(curves) < 2:
            raise FitTheSigmaError("Stacking needs at least two curves on the same panel")
        for t in curves:
            t.factor, t.offset = 1.0, 0.0
        self.source.invalidate()
        if step is None:
            step = self._stack_step([s for t in curves if (s := self.source.series(t))], p.left.scale == "log")
        step = float(step)
        if p.left.scale == "log" and step < 0:
            raise FitTheSigmaError("On a logarithmic axis the step must be positive")
        for i, t in enumerate(curves):
            if p.left.scale == "log":
                t.factor = step**i if step else 1.0
            else:
                t.offset = step * i
            for curve in self._fits_of(p, t):
                curve.factor, curve.offset = t.factor, t.offset
        return step

    @staticmethod
    def _stack_step(series, log: bool) -> float:
        """Smallest step that keeps every curve above the one before, plus some air."""
        lines = []
        for s in series:
            good = np.isfinite(s.x) & np.isfinite(s.y) & ((s.y > 0) if log else True)
            if good.any():
                order = np.argsort(s.x[good], kind="stable")
                lines.append((s.x[good][order], np.log10(s.y[good][order]) if log else s.y[good][order]))
        gaps = [0.0]
        for (x0, y0), (x1, y1) in zip(lines, lines[1:]):
            shared = (x0 >= x1[0]) & (x0 <= x1[-1])
            if shared.any():
                gaps.append(float(np.max(y0[shared] - np.interp(x0[shared], x1, y1))))
        air = 0.1 * max((float(np.ptp(y)) for _, y in lines), default=0.0)
        step = max(gaps) + (air or 1.0)
        return float(f"{10**step if log else step:.2g}")

    @command("Remove trace")
    def remove_trace(self, graph: str, trace: int, panel: int = 0) -> None:
        self._trace(graph, trace, panel)
        self._graph(graph).panels[panel].traces.pop(trace)

    @command("Reorder traces")
    def move_trace(self, graph: str, trace: int, position: int, panel: int = 0) -> None:
        item = self._trace(graph, trace, panel)
        traces = self._graph(graph).panels[panel].traces
        traces.remove(item)
        traces.insert(max(0, position), item)

    @command("Axis settings")
    def axis(self, graph: str, axis: str = "x", panel: int = 0, **settings) -> None:
        """Set label, scale ("linear"/"log"), min, max, reversed, grid, ticks or mirror."""
        if axis not in ("x", "left", "right"):
            raise FitTheSigmaError("Axes are called x, left and right")
        target: Axis = self._panel(self._graph(graph), panel).axis(axis)
        self._assign(target, settings)
        if target.scale == "log":
            target.min = target.min if target.min is None or target.min > 0 else None
            target.max = target.max if target.max is None or target.max > 0 else None

    def view(self, graph: str, panel: int = 0, x: tuple | None = None, left: tuple | None = None,
             right: tuple | None = None, turn: tuple[float, float] | None = None) -> None:
        """Zoom: set visible ranges without adding an undo step. (None, None) is automatic.

        ``turn`` is the azimuth and elevation, in degrees, from which a surface is seen.
        """
        p = self._panel(self._graph(graph), panel)
        for axis, limits in ((p.x, x), (p.left, left), (p.right, right)):
            if limits is not None:
                axis.min, axis.max = (None if v is None else float(v) for v in limits)
        if turn is not None:
            p.azimuth, p.elevation = (float(turn[0]) + 180) % 360 - 180, min(max(float(turn[1]), -90.0), 90.0)
        self.project.dirty = True

    def cursor(self, graph: str, letter: str = "A", trace: int | None = 0, x: float = 0.0, row: int = -1, panel: int = 0) -> None:
        """Put cursor "A" or "B" on a trace, without adding an undo step. ``trace=None`` takes it away.

        It stands at ``x``, or on a row of the data if ``row`` is given.
        """
        g = self._graph(graph)
        if letter not in ("A", "B"):
            raise FitTheSigmaError("Cursors are called A and B")
        others = [c for c in g.cursors if c.letter != letter]
        if trace is not None:
            target = self._trace(graph, trace, panel)
            place = self.source.stand(target, float(x), int(row))
            if place is None:
                raise FitTheSigmaError("Cursors need a curve or points to stand on")
            others.append(Cursor(letter, target.id, *place))
        g.cursors = sorted(others, key=lambda c: c.letter)
        self.project.dirty = True

    @command("Graph settings")
    def graph(self, graph: str, **settings) -> None:
        """Set width and height (mm), font, font_size, axis_width, share_x or row_weights."""
        g = self._graph(graph)
        self._assign(g, settings, ("width", "height", "font", "font_size", "axis_width", "share_x", "row_weights"))
        if not (10 <= g.width <= 2000 and 10 <= g.height <= 2000 and 2 <= g.font_size <= 100):
            raise FitTheSigmaError("Figures can be 10 to 2000 mm wide and high, with text of 2 to 100 points")

    @command("Panel settings")
    def panel(self, graph: str, panel: int = 0, **settings) -> None:
        """Set title, letter, legend, legend_frame, legend_x or legend_y; for surfaces, azimuth and elevation in degrees."""
        self._assign(self._panel(self._graph(graph), panel), settings,
                     ("title", "letter", "legend", "legend_frame", "legend_x", "legend_y", "azimuth", "elevation"))

    @command("Panel layout")
    def layout(self, graph: str, rows: int, columns: int) -> None:
        """Arrange the figure as a grid. Panels that no longer fit are removed only if empty."""
        g = self._graph(graph)
        if not (1 <= rows <= 8 and 1 <= columns <= 8):
            raise FitTheSigmaError("A figure can have 1 to 8 rows and columns")
        filled = sorted((p for p in g.panels if p.traces or p.annotations), key=lambda p: (p.row, p.column))
        if len(filled) > rows * columns:
            raise FitTheSigmaError("The grid is too small for the panels that contain data")
        inside = all(p.row < rows and p.column < columns for p in filled)
        cells = [(r, c) for r in range(rows) for c in range(columns)]
        if not inside:
            for p, (r, c) in zip(filled, cells):
                p.row, p.column = r, c
        used = {(p.row, p.column) for p in filled}
        g.panels = sorted(filled + [Panel(row=r, column=c) for r, c in cells if (r, c) not in used],
                          key=lambda p: (p.row, p.column))
        g.row_weights = (g.row_weights + [1.0] * rows)[:rows]
        g.rows, g.columns = rows, columns

    @command("Annotation")
    def annotate(self, graph: str, text: str, x: float = 0.05, y: float = 0.95, panel: int = 0, **settings) -> int:
        """Place text. ``x`` and ``y`` are fractions of the panel unless ``coords="data"``."""
        p = self._panel(self._graph(graph), panel)
        note = Annotation(text, float(x), float(y))
        self._assign(note, settings)
        p.annotations.append(note)
        return len(p.annotations) - 1

    @command("Annotation")
    def edit_annotation(self, graph: str, index: int, panel: int = 0, **settings) -> None:
        notes = self._panel(self._graph(graph), panel).annotations
        if not 0 <= index < len(notes):
            raise FitTheSigmaError(f"This panel has no annotation {index}")
        self._assign(notes[index], settings)

    @command("Remove annotation")
    def remove_annotation(self, graph: str, index: int, panel: int = 0) -> None:
        notes = self._panel(self._graph(graph), panel).annotations
        if not 0 <= index < len(notes):
            raise FitTheSigmaError(f"This panel has no annotation {index}")
        notes.pop(index)

    def export(self, name: str, path: str | Path, dpi: float = 300, transparent: bool = False, decimal: str = ".") -> Path:
        """Save a graph as a figure, or a table or matrix as data."""
        item = self._any(name)
        if isinstance(item, Graph):
            out = export(item, self.source, path, dpi, transparent)
        elif isinstance(item, Table):
            out = writers.write_table(item, path, decimal)
        elif isinstance(item, Matrix):
            out = writers.write_matrix(item, path)
        else:
            try:
                Path(path).write_text(item.text if isinstance(item, Note) else item.code, encoding="utf-8")
            except OSError as exc:
                raise FitTheSigmaError(f"{Path(path).name} cannot be written") from exc
            out = Path(path)
        extra = f", dpi={dpi:g}" if isinstance(item, Graph) and dpi != 300 else ""
        extra += ", transparent=True" if transparent else ""
        extra += f", decimal={decimal!r}" if decimal != "." else ""
        self._announce(f"sp.export({item.name!r}, {str(out)!r}{extra})")
        return out

    # --- analysis ---------------------------------------------------------------------

    def fit_data(self, table: Table, x: Column | None, y: Column, x_min=None, x_max=None):
        """The points a fit would use: x, y, sigma_y, sigma_x."""
        for c in (x, y):
            if c is not None and c.is_text:
                raise FitTheSigmaError(f'Column "{c.name}" contains text')
        xs = x.values if x is not None else np.arange(table.rows, dtype=float)
        keep = table.included() & np.isfinite(xs) & np.isfinite(y.values)
        if x_min is not None:
            keep &= xs >= x_min
        if x_max is not None:
            keep &= xs <= x_max
        sy, sx = table.sigma(y), table.sigma(x) if x is not None else None
        return xs[keep], y.values[keep], None if sy is None else sy[keep], None if sx is None else sx[keep]

    @command("Fit")
    def fit(self, table: str, x: str | None, y: str, model: str = "line", name: str | None = None,
            start: dict | None = None, hold: dict | None = None, limits: dict | None = None,
            x_min: float | None = None, x_max: float | None = None, use_sigma_y: bool = True, use_sigma_x: bool = True,
            graph: str | None = None, panel: int = 0, band: str = "none", residuals: bool = False,
            simulate: int = 0, **options) -> FitView:
        """Fit a function to two columns.

        model    name of a built-in function ("line", "gauss", "poly" with degree=3,
                 "multi_peak" with shape="gauss", count=2, baseline=0) or a formula in x
        start    starting values, e.g. {"tau": 2}; the others are guessed
        hold     parameters kept fixed, e.g. {"q": 0}
        limits   allowed ranges, e.g. {"tau": (0, None)}
        name     refitting with the name of an existing fit updates it
        graph    draw the curve there; with residuals=True add a panel of residuals
        simulate how many data sets to simulate for the errors, e.g. 500; 0 uses the standard errors
        """
        t = self._table(table)
        m = self._model(model, options, start, hold, limits)
        data = self._fit_input(t, x, y, x_min, x_max, use_sigma_y, use_sigma_x)
        initial, fixed, bounds = self._fit_settings(m, data, start, hold, limits)
        result = fitting.fit(m, *data, initial, fixed, bounds)
        if simulate:
            result = fitting.simulate(m, *data, result, fixed, bounds, int(simulate))
        settings = {"x_min": x_min, "x_max": x_max, "use_sigma_y": use_sigma_y, "use_sigma_x": use_sigma_x}
        fit = self._store_fit(name or self.translate(m.label), name is not None, m, t, x, y, result, fixed, bounds, settings)
        if graph is not None:
            self._draw_fit(self._graph(graph), panel, fit, band, residuals)
        return FitView(fit)

    @command("Fit several curves")
    def fit_many(self, table: str, x: str | None, y: Sequence[str], model: str = "line", shared: Sequence[str] = (),
                 start: dict | None = None, hold: dict | None = None, limits: dict | None = None,
                 x_min: float | None = None, x_max: float | None = None, use_sigma_y: bool = True, use_sigma_x: bool = True,
                 graph: str | None = None, panel: int = 0, band: str = "none", summary: bool = False,
                 simulate: int = 0, **options) -> list[FitView]:
        """Fit the same function to several columns.

        shared   parameters with one value for all the curves, found by fitting them together,
                 e.g. ["tau"]. Without it each curve is fitted on its own
        summary  also make a table with the parameters of every curve, one row each

        The other arguments are those of ``fit``. Repeating it updates the same fits.
        """
        t = self._table(table)
        if not y:
            raise FitTheSigmaError("Choose at least one column to plot")
        if simulate and shared:
            raise FitTheSigmaError("Errors by simulation are not available for curves with shared parameters")
        m = self._model(model, options, start, hold, limits, shared)
        settings = {"x_min": x_min, "x_max": x_max, "use_sigma_y": use_sigma_y, "use_sigma_x": use_sigma_x}
        data, results, fits = [], [], []
        for name in y:
            try:
                points = self._fit_input(t, x, name, **settings)
                data.append((points, *self._fit_settings(m, points, start, hold, limits)))
                if not shared:
                    results.append(fitting.fit(m, *points, *data[-1][1:]))
                    if simulate:
                        results[-1] = fitting.simulate(m, *points, results[-1], *data[-1][2:], int(simulate))
            except FitTheSigmaError as exc:
                raise FitTheSigmaError(f'The fit of "{name}" failed: {exc}') from exc
        if shared:
            results = fitting.fit_together(m, [d[0] for d in data], list(shared), [d[1] for d in data], *data[0][2:])
        for name, (_, _, fixed, bounds), result in zip(y, data, results):
            fits.append(self._store_fit(f"{self.translate(m.label)}, {t.column(name).name}", True, m, t, x, name, result, fixed,
                                        bounds, settings))
            if graph is not None:
                self._draw_fit(self._graph(graph), panel, fits[-1], band, False, same_color=True)
        if summary:
            self._fit_summary(t, y, fits)
        return [FitView(f) for f in fits]

    @staticmethod
    def _model(model: str, options: dict, start, hold, limits, shared=()) -> models.Model:
        known = {m.key for m in models.CATALOGUE} | {"poly", "multi_peak"}
        m = models.build({"key": model, **options} if model in known else {"key": "custom", "expression": model, **options})
        for group in (start, hold, limits, shared):
            for key in group or {}:
                if key not in m.parameters:
                    raise FitTheSigmaError(f'"{m.label}" has no parameter "{key}"')
        return m

    def _fit_input(self, t: Table, x: str | None, y: str, x_min, x_max, use_sigma_y: bool, use_sigma_x: bool):
        xs, ys, sy, sx = self.fit_data(t, t.column(x) if x else None, t.column(y), x_min, x_max)
        if len(xs) == 0:
            raise fitting.FitError("There are no points to fit in this range")
        return xs - (t.column(x).origin if x else 0), ys, sy if use_sigma_y else None, sx if use_sigma_x else None

    @staticmethod
    def _fit_settings(m: models.Model, data, start, hold, limits) -> tuple[list, list, list]:
        """Starting values, fixed parameters and limits, in the order of the parameters."""
        guess = [float(v) for v in m.guess(*data[:2])]
        given = {**(start or {}), **(hold or {})}
        return ([given.get(n, abs(g) if n in m.positive else g) for n, g in zip(m.parameters, guess)],
                [n in (hold or {}) for n in m.parameters], [(limits or {}).get(n, (None, None)) for n in m.parameters])

    def _store_fit(self, name: str, replace: bool, m: models.Model, t: Table, x: str | None, y: str, result, fixed, bounds,
                   settings: dict) -> Fit:
        x_column, y_column = t.column(x) if x else None, t.column(y)
        fit = next((f for f in self.project.fits if f.name == name), None) if replace else None
        if fit is None:
            fit = Fit(self.project.unique_name(name))
            self.project.fits.append(fit)
        fit.model, fit.table = dict(m.spec), t.id
        fit.x, fit.y = x_column.id if x_column else "", y_column.id
        for key, value in settings.items():
            setattr(fit, key, value)
        fit.x_origin = x_column.origin if x_column else 0.0
        units = (x_column.measured_in if x_column else "", y_column.measured_in)
        fit.parameters = [
            FitParameter(n, float(v), None if f else float(e), f, *b, models.parameter_unit(m, n, *units))
            for n, v, e, f, b in zip(m.parameters, result.values, result.stderr, fixed, bounds)]
        fit.covariance = result.covariance.tolist()
        fit.stats, fit.warnings = result.stats, result.warnings
        points = self.fit_data(t, x_column, y_column, fit.x_min, fit.x_max)
        fit.data_range = [float(points[0].min()), float(points[0].max())]
        fit.fingerprint = fitting.fingerprint(*points)
        return fit

    def _fit_summary(self, t: Table, names: Sequence[str], fits: list[Fit]) -> None:
        """One row for each curve: its name, the number in the name if there is one, and the parameters."""
        title = f"{self.translate('Parameters')}, {t.name}"
        table = next((k for k in self.project.tables if k.name == title), None)
        if table is None:
            table = Table(self.project.unique_name(title))
            self.project.tables.append(table)
        old = {c.name: c for c in table.columns}
        table.columns = []

        def add(name: str, values, unit: str = "") -> Column:
            column = old.get(name) or Column(name)  # the same column, so graphs of the summary stay
            column.values, column.unit = self._values(values), unit
            table.columns.append(column)
            return column

        add(self.translate("Curve"), [t.column(n).name for n in names])
        found = [re.findall(r"[-+]?\d+(?:[.,]\d+)?", n) for n in names]
        numbers = [float(f[-1].replace(",", ".")) for f in found if f]
        if len(set(numbers)) == len(names) > 1:  # "V 300 K", "V 350 K": the condition of each curve
            add(self.translate("Number"), numbers)
        for i, p in enumerate(fits[0].parameters):
            column = add(p.name, [f.parameters[i].value for f in fits], p.unit)
            if not p.fixed:
                sigma = add(f"σ {p.name}", [f.parameters[i].stderr for f in fits], p.unit)
                column.uncertainty = Uncertainty("column", column=sigma.id)

    def _draw_fit(self, g: Graph, panel: int, fit: Fit, band: str, residuals: bool,
                  same_color: bool = False) -> None:
        p = self._panel(g, panel)
        data = next((t for t in p.traces if t.kind == "xy" and t.y == fit.y), None)
        curve = next((t for t in p.traces if t.kind == "fit" and t.fit == fit.id), None)
        if curve is None:
            color = data.color if data and same_color else self._next_color(p)
            curve = Trace(kind="fit", fit=fit.id, color=color, in_legend=not (data and same_color), line="solid", marker="none", line_width=1.4,
                          axis=data.axis if data else "left")
            p.traces.append(curve)
        curve.band = band
        if data:
            curve.factor, curve.offset = data.factor, data.offset
        below = next((q for q in g.panels if any(t.kind == "residuals" and t.fit == fit.id for t in q.traces)), None)
        if residuals and below is None:
            self._residual_panel(g, p, fit, data)

    def _residual_panel(self, g: Graph, p: Panel, fit: Fit, data: Trace | None) -> None:
        for q in g.panels:
            if q.row > p.row:
                q.row += 1
        weights = (g.row_weights + [1.0] * g.rows)[: g.rows]
        weights.insert(p.row + 1, weights[p.row] * 0.32)
        g.row_weights = weights
        g.rows += 1
        g.height = min(g.height * (1 + 0.22 / (g.rows - 1)), 2000)
        g.share_x = True
        lower = Panel(row=p.row + 1, column=p.column, legend="none")
        lower.x = Axis(p.x.label, p.x.scale, p.x.min, p.x.max, p.x.reversed, p.x.grid, p.x.ticks, p.x.mirror)
        color = data.color if data else "c1"
        lower.traces.append(Trace(kind="residuals", fit=fit.id, color=color, marker=data.marker if data else "circle",
                                  marker_size=min(data.marker_size, 3.5) if data else 3.5, line="none"))
        g.panels.append(lower)
        for column in range(g.columns):
            if column != p.column:
                g.panels.append(Panel(row=p.row + 1, column=column))
        g.panels.sort(key=lambda q: (q.row, q.column))

    def outdated(self, fit: Fit) -> bool:
        """True if the data changed after the fit was made."""
        t = self.project.get(fit.table)
        if t is None:
            return True
        x, y = t.find(fit.x) if fit.x else None, t.find(fit.y)
        if y is None or (fit.x and x is None):
            return True
        try:
            return fitting.fingerprint(*self.fit_data(t, x, y, fit.x_min, fit.x_max)) != fit.fingerprint
        except FitTheSigmaError:
            return True

    def input_data(self, table: str, x: str | None, y: str, second: str | None = None,
                   x_min: float | None = None, x_max: float | None = None) -> Data:
        t = self._table(table)
        cx, cy, c2 = t.column(x) if x else None, t.column(y), t.column(second) if second else None
        for c in (cx, cy, c2):
            if c is not None and c.is_text:
                raise FitTheSigmaError(f'Column "{c.name}" contains text')
        xs = cx.values if cx else np.arange(t.rows, dtype=float)
        keep = t.included() & np.isfinite(xs) & np.isfinite(cy.values)
        if c2 is not None:
            keep &= np.isfinite(c2.values)
        if x_min is not None:
            keep &= xs >= x_min
        if x_max is not None:
            keep &= xs <= x_max
        sigma = t.sigma(cy)
        return Data(xs[keep] - (cx.origin if cx else 0), cy.values[keep], cx.name if cx else self.translate("Row"), cy.name, cx.measured_in if cx else "",
                    cy.measured_in, None if sigma is None else sigma[keep], None if c2 is None else c2.values[keep],
                    c2.name if c2 else "")

    def grouped_data(self, table: str, x: str | None, y: str | Sequence[str]) -> Data:
        """Values with the group of each: named in column ``x``, or one group for each column of ``y``."""
        t = self._table(table)
        columns = [t.column(name) for name in ([y] if isinstance(y, str) else y)]
        if not columns:
            raise FitTheSigmaError("Choose at least one column")
        for c in columns:
            if c.is_text:
                raise FitTheSigmaError(f'Column "{c.name}" contains text')
        if x is None:
            kept = [c.values[t.included() & np.isfinite(c.values)] for c in columns]
            units = {c.measured_in for c in columns}
            return Data(np.repeat(np.arange(len(kept), dtype=float), [len(v) for v in kept]), np.concatenate(kept), "", columns[0].name, "",
                        units.pop() if len(units) == 1 else "", groups=np.repeat(np.arange(len(kept)), [len(v) for v in kept]),
                        group_names=tuple(c.name for c in columns))
        if len(columns) > 1:
            raise FitTheSigmaError("With a column of groups, choose one column of values")
        value, by = columns[0], t.column(x)
        keep = t.included() & np.isfinite(value.values)
        if by.is_text:
            labels = np.array([str(v).strip() for v in by.values], object)
            keep &= labels != ""
            names = list(dict.fromkeys(labels[keep]))
            place = {name: i for i, name in enumerate(names)}
            codes = np.array([place[v] for v in labels[keep]], int)
        else:
            keep &= np.isfinite(by.values)
            levels, codes = np.unique(by.values[keep], return_inverse=True)
            names = [f"{v:g}" if by.display == "number" else times.write(float(v), by.display) for v in levels]
        return Data(codes.astype(float), value.values[keep], by.name, value.name, "", value.measured_in, groups=codes, group_names=tuple(names))

    @command("Analysis")
    def analyze(self, operation: str, table: str, x: str | None, y: str | Sequence[str], second: str | None = None,
                name: str | None = None, plot: bool = False, x_min: float | None = None, x_max: float | None = None,
                **options) -> Output:
        """Run an operation ("smooth", "fft", "peaks", ...). Columns go to a new table, images to a new matrix.

        "anova" compares groups: ``x`` is the column with the group of each value, or None if ``y`` is a
        list of columns, one for each group.
        """
        op = OPERATIONS.get(operation)
        if op is None:
            raise FitTheSigmaError(f"Unknown operation: {operation}")
        if op.needs_groups:
            if x_min is not None or x_max is not None:
                raise FitTheSigmaError("Groups have no range of x")
            out = op.run(self.grouped_data(table, x, y), **options)
            y = y if isinstance(y, str) else ", ".join(y[:3]) + ("…" if len(y) > 3 else "")
        elif isinstance(y, str):
            out = op.run(self.input_data(table, x, y, second, x_min, x_max), **options)
        else:
            raise FitTheSigmaError(f'"{op.label}" works on one column at a time')
        source = self._table(table)
        if out.matrix:
            for key in ("x_label", "y_label", "z_label"):
                label, unit = readers.split_unit(getattr(out.matrix, key))
                setattr(out.matrix, key, with_unit(self.translate(label), unit))
            out.table = self._add_grid(name or f"{self.translate(op.label)} {y}", out.matrix)
            if plot:
                out.graph = self.plot_matrix(out.table)
        if out.columns:
            title = name or f"{self.translate(op.label)} {y}"
            result = Table(self.project.unique_name(title))
            for label, unit, values in out.columns:
                if values.dtype == object:  # names
                    result.columns.append(Column(result.unique_column_name(self.translate(label)), frozen(values)))
                    continue
                like = next((c for n, c in ((n, source.column(n)) for n in (x, y) if n and not op.needs_groups) if n == label and c.display != "number"), None)
                values = np.array(values, float) + (like.origin if like and like.name == x else 0)
                result.columns.append(Column(result.unique_column_name(self.translate(label)), frozen(values),
                                             "" if like else unit, display=like.display if like else "number"))
            if operation in ("histogram", "average"):  # the last column is the uncertainty of the second
                result.columns[1].uncertainty = Uncertainty("column", column=result.columns[2].id)
            self.project.tables.append(result)
            out.table = result.name
            if plot and len(result.columns) > 1:
                style = {"line": "line", "bars": "bars"}.get(out.plot, "points")
                out.graph = self.plot(result.name, result.columns[0].name, result.columns[1].name, style)
        return out

    # --- text -------------------------------------------------------------------------

    @command("New note")
    def new_note(self, name: str = "Note", text: str = "") -> str:
        self.project.notes.append(Note(self.project.unique_name(name), text))
        return self.project.notes[-1].name

    @command("New script")
    def new_script(self, name: str = "Script", code: str = "") -> str:
        self.project.scripts.append(Script(self.project.unique_name(name), code))
        return self.project.scripts[-1].name

    @command("Add to note")
    def append_note(self, name: str, text: str) -> None:
        note = self.project.by_name("notes", name)
        note.text = f"{note.text.rstrip()}\n\n{text}\n" if note.text.strip() else f"{text}\n"

    def write_text(self, item_id: str, text: str) -> None:
        """Typing in a note or script: saved with the project but not an undo step."""
        item = self.project.get(item_id)
        if isinstance(item, Note) and item.text != text:
            item.text, self.project.dirty = text, True
        elif isinstance(item, Script) and item.code != text:
            item.code, self.project.dirty = text, True

