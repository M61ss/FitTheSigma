"""The project document: tables, matrices, graphs, fits, notes and scripts.

Everything here is plain data. Arrays are treated as immutable: an edit replaces the
array, which lets undo snapshots share them instead of copying.
"""

from __future__ import annotations

import types
import typing
import uuid
from dataclasses import dataclass, field, fields, is_dataclass

import numpy as np

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.expressions import (
    ExpressionError,
    parse,
    propagate,
    rename_in_formula,
)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def frozen(values) -> np.ndarray:
    array = np.asarray(values)
    if array.flags.writeable:
        array = array.view()
        array.flags.writeable = False
    return array


# --- data -----------------------------------------------------------------------------


@dataclass
class Uncertainty:
    """Where the uncertainty of a column comes from.

    kind: "none", "column" (another column), "constant" (same units), "percent",
    or "auto" (formula columns: propagated from the columns they use).
    """

    kind: str = "none"
    value: float = 0.0
    column: str = ""


@dataclass
class Column:
    name: str
    values: np.ndarray = field(default_factory=lambda: frozen(np.array([], float)))
    unit: str = ""
    formula: str = ""
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    comment: str = ""
    decimals: int = -1
    display: str = "number"  # number | date | time: the last two hold seconds, see core/times.py
    id: str = field(default_factory=new_id)
    error: str = ""  # why the formula could not be calculated

    @property
    def is_text(self) -> bool:
        return self.values.dtype.kind in "OU"

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name

    @property
    def measured_in(self) -> str:
        """Unit of the values as numbers."""
        return self.unit if self.display == "number" else "s"

    @property
    def origin(self) -> float:
        """Zero of x for fits. Functions of the seconds since 1970 would be useless, so dates start at the first one."""
        good = self.values[np.isfinite(self.values)] if self.display == "date" and not self.is_text else ()
        return float(good.min()) if len(good) else 0.0


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)
    excluded: list[int] = field(default_factory=list)  # rows left out of fits and analysis
    comment: str = ""
    id: str = field(default_factory=new_id)

    @property
    def rows(self) -> int:
        return max((len(c.values) for c in self.columns), default=0)

    def column(self, key: str) -> Column:
        """Find a column by name, or by id."""
        for c in self.columns:
            if c.name == key:
                return c
        for c in self.columns:
            if c.id == key:
                return c
        raise FitTheSigmaError(f'Table "{self.name}" has no column "{key}"')

    def find(self, column_id: str) -> Column | None:
        return next((c for c in self.columns if c.id == column_id), None)

    def included(self) -> np.ndarray:
        mask = np.ones(self.rows, bool)
        rows = [r for r in self.excluded if r < self.rows]
        mask[rows] = False
        return mask

    def sigma(self, column: Column, _seen: frozenset[str] = frozenset()) -> np.ndarray | None:
        """Standard uncertainty of every row, or None if the column has none."""
        u = column.uncertainty
        if column.is_text or u.kind == "none":
            return None
        if u.kind == "constant":
            return np.full(len(column.values), abs(u.value))
        if u.kind == "percent":
            return np.abs(column.values) * abs(u.value) / 100
        if u.kind == "column":
            source = self.find(u.column)
            if source is None or source.is_text:
                return None
            return np.abs(source.values)
        if u.kind == "auto" and column.formula and column.id not in _seen:
            return self._propagated(column, _seen | {column.id})
        return None

    def _propagated(self, column: Column, seen: frozenset[str]) -> np.ndarray | None:
        """Propagate from the measured columns, following chains of formulas.

        Going back to the measured columns keeps correlations right: with a = x + y and
        b = x - y, the uncertainty of a * b accounts for x and y appearing in both.
        """
        base: dict[str, np.ndarray] = {}

        def collect(col: Column, path: frozenset[str]) -> bool:
            expr = parse(col.formula)
            if not expr.is_elementwise:
                return False
            for name in expr.names:
                source = next((c for c in self.columns if c.name == name), None)
                if source is None or source.is_text:
                    continue
                if source.formula and source.uncertainty.kind == "auto":
                    if source.id in path or not collect(source, path | {source.id}):
                        return False
                else:
                    sigma = self.sigma(source, seen)
                    if sigma is not None:
                        base[name] = sigma
            return True

        def evaluate(variables, col: Column = column):
            expr = parse(col.formula)
            env = {}
            for name in expr.names:
                source = next((c for c in self.columns if c.name == name), None)
                if source is None:
                    continue
                if source.formula and source.uncertainty.kind == "auto":
                    env[name] = evaluate(variables, source)
                else:
                    env[name] = variables[name] if name in variables else source.values
            env.setdefault("i", np.arange(self.rows, dtype=float))
            return np.broadcast_to(np.asarray(expr.evaluate(env), float), (self.rows,))

        try:
            if not collect(column, frozenset({column.id})) or not base:
                return None
            values = {n: self.column(n).values for n in base}
            return propagate(evaluate, values, base)[1]
        except ExpressionError:
            return None

    def recalculate(self) -> None:
        """Bring formula columns up to date, in dependency order, and even out lengths."""
        measured = [len(c.values) for c in self.columns if not c.formula]
        rows = max(measured, default=self.rows)
        for c in self.columns:
            if not c.formula and len(c.values) < rows:
                c.values = _padded(c.values, rows)
        by_name = {c.name: c for c in self.columns}
        done: dict[str, bool] = {}

        def compute(c: Column) -> None:
            if done.get(c.id) or not c.formula:
                return
            if c.id in done:
                raise ExpressionError("The formula depends on itself")
            done[c.id] = False
            try:
                expr = parse(c.formula)
                env: dict[str, object] = {}
                if "i" not in by_name:
                    env["i"] = np.arange(rows, dtype=float)
                for name in expr.names:
                    source = by_name.get(name)
                    if source is None:
                        continue
                    compute(source)
                    if source.error:
                        raise ExpressionError(f'Column "{source.name}" has an error')
                    if source.is_text:
                        raise ExpressionError(f'Column "{source.name}" contains text')
                    env[name] = source.values
                result = np.asarray(expr.evaluate(env), float)
                if result.ndim and result.shape != (rows,):
                    raise ExpressionError("The formula does not give one value per row")
                c.values = frozen(np.array(np.broadcast_to(result, (rows,))))
                c.error = ""
            except ExpressionError as exc:
                c.values = frozen(np.full(rows, np.nan))
                c.error = str(exc)
            done[c.id] = True

        for c in self.columns:
            compute(c)

    def state(self) -> tuple[tuple, list]:
        """Everything the calculated values and uncertainties depend on, and the arrays it refers to.

        Arrays are never changed in place, so the same array means the same values. The caller
        keeps the arrays: otherwise another one could later get the same ``id``.
        """
        arrays = [c.values for c in self.columns]
        return tuple((c.id, c.name, c.formula, c.error, c.uncertainty.kind, c.uncertainty.value, c.uncertainty.column, id(a))
                     for c, a in zip(self.columns, arrays)), arrays

    def rename_column(self, column: Column, name: str) -> None:
        name = name.strip()
        if not name or any(ch in name for ch in "[]"):
            raise FitTheSigmaError("Column names cannot be empty or contain [ ]")
        if any(c.name == name and c is not column for c in self.columns):
            raise FitTheSigmaError(f'There is already a column "{name}"')
        old, column.name = column.name, name
        for c in self.columns:
            if c.formula:
                c.formula = rename_in_formula(c.formula, old, name)

    def unique_column_name(self, base: str) -> str:
        return unique_name(base, {c.name for c in self.columns})


def _padded(values: np.ndarray, rows: int) -> np.ndarray:
    if values.dtype.kind in "OU":
        out = np.full(rows, "", dtype=object)
    else:
        out = np.full(rows, np.nan)
    out[: len(values)] = values
    return frozen(out)


@dataclass
class Matrix:
    """A 2D grid of values: z[row, column] at x0 + column*dx, y0 + row*dy."""

    name: str
    values: np.ndarray = field(default_factory=lambda: frozen(np.zeros((1, 1))))
    x0: float = 0.0
    dx: float = 1.0
    y0: float = 0.0
    dy: float = 1.0
    x_label: str = "x"
    y_label: str = "y"
    z_label: str = ""
    id: str = field(default_factory=new_id)

    @property
    def x(self) -> np.ndarray:
        return self.x0 + self.dx * np.arange(self.values.shape[1])

    @property
    def y(self) -> np.ndarray:
        return self.y0 + self.dy * np.arange(self.values.shape[0])


# --- graphs ---------------------------------------------------------------------------


@dataclass
class Axis:
    label: str = ""
    scale: str = "linear"  # linear | log
    min: float | None = None  # None: fit the data
    max: float | None = None
    reversed: bool = False
    grid: bool = False
    ticks: str = "in"  # in | out | both | none
    mirror: bool = True
    numbers: bool = True


@dataclass
class Trace:
    """One thing drawn on a panel.

    kind: "xy" (columns of a table; x may be text), "fit" (curve of a fit), "residuals" (of a fit),
    "function" (a formula in x) or "image" (a matrix).
    """

    kind: str = "xy"
    table: str = ""
    x: str = ""  # column id; empty means the row number
    y: str = ""
    fit: str = ""
    matrix: str = ""
    expression: str = ""
    label: str = ""  # empty: taken from the data
    axis: str = "left"  # left | right
    factor: float = 1.0  # drawn as y * factor + offset; the data and the fits do not change
    offset: float = 0.0
    visible: bool = True
    in_legend: bool = True
    color: str = "c1"  # c1..c8 from the palette, "ink", or #rrggbb
    line: str = "none"  # none | solid | dash | dot | dashdot
    line_width: float = 1.2
    shape: str = "line"  # line | step | bars | stems | box (without x, one box for the whole column)
    fill: bool = False
    marker: str = "circle"  # none | circle | square | triangle | diamond | plus | cross | star | dot
    marker_size: float = 4.5
    marker_open: bool = False
    x_errors: bool = True
    y_errors: bool = True
    error_cap: float = 2.5
    band: str = "none"  # fits: none | confidence | prediction
    band_level: float = 0.6827
    fit_range_only: bool = False
    colormap: str = "viridis"
    z_min: float | None = None
    z_max: float | None = None
    z_log: bool = False
    show_image: bool = True
    surface: bool = False  # matrices: in space, seen from the azimuth and elevation of the panel
    contours: int = 0
    colorbar: bool = True
    id: str = field(default_factory=new_id)


@dataclass
class Annotation:
    """Text placed on a panel, in panel fractions (0,0 bottom left) or in data units."""

    text: str = ""
    x: float = 0.05
    y: float = 0.95
    coords: str = "panel"  # panel | data
    arrow: bool = False
    arrow_x: float = 0.0  # data units
    arrow_y: float = 0.0
    frame: bool = False
    size: float = 0.0  # 0: figure size
    color: str = "ink"
    source: str = ""  # the fit whose results this text shows
    id: str = field(default_factory=new_id)


@dataclass
class Panel:
    title: str = ""
    x: Axis = field(default_factory=Axis)
    left: Axis = field(default_factory=Axis)
    right: Axis = field(default_factory=Axis)
    traces: list[Trace] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    legend: str = "auto"  # auto | none | custom | top-left | top-right | bottom-left | bottom-right
    legend_x: float = 0.03  # top-left corner in panel fractions, for "custom"
    legend_y: float = 0.97
    legend_frame: bool = False
    letter: str = ""
    azimuth: float = -60.0  # degrees: where a surface is seen from
    elevation: float = 30.0
    row: int = 0
    column: int = 0
    id: str = field(default_factory=new_id)

    def axis(self, name: str) -> Axis:
        return {"x": self.x, "left": self.left, "right": self.right}[name]

    @property
    def surface(self) -> Trace | None:
        """The matrix drawn in space, if there is one. It takes the whole panel."""
        return next((t for t in self.traces if t.kind == "image" and t.surface and t.visible), None)


@dataclass
class Cursor:
    """A mark that sits on a trace, to measure. It is never printed."""

    letter: str = "A"  # A | B
    trace: str = ""  # id
    row: int = -1  # of the data; -1 on fits and functions
    x: float = 0.0


@dataclass
class Graph:
    name: str
    panels: list[Panel] = field(default_factory=lambda: [Panel()])
    width: float = 150.0  # mm
    height: float = 105.0
    rows: int = 1
    columns: int = 1
    row_weights: list[float] = field(default_factory=lambda: [1.0])
    share_x: bool = False  # panels in a column share the x axis
    font: str = "Arial"
    font_size: float = 9.0  # points
    axis_width: float = 0.8
    cursors: list[Cursor] = field(default_factory=list)
    id: str = field(default_factory=new_id)

    def panel(self, panel_id: str) -> Panel | None:
        return next((p for p in self.panels if p.id == panel_id), None)

    def x_group(self, panel: Panel) -> list[Panel]:
        """The panels with the same x axis as this one, itself included."""
        if not self.share_x or panel.surface:
            return [panel]
        return [p for p in self.panels if p.column == panel.column and not p.surface]

    def x_owner(self, panel: Panel) -> Panel:
        """The panel whose settings of the x axis apply: the lowest of those that share it."""
        return max(self.x_group(panel), key=lambda p: p.row)

    def traces(self):
        for panel in self.panels:
            for trace in panel.traces:
                yield panel, trace


# --- analysis results and text --------------------------------------------------------


@dataclass
class FitParameter:
    name: str
    value: float = 1.0
    stderr: float | None = None
    fixed: bool = False
    min: float | None = None
    max: float | None = None
    unit: str = ""


@dataclass
class Fit:
    name: str
    model: dict = field(default_factory=dict)  # see analysis.models.build
    table: str = ""
    x: str = ""
    y: str = ""
    x_min: float | None = None
    x_max: float | None = None
    use_sigma_y: bool = True
    use_sigma_x: bool = True
    x_origin: float = 0.0  # the function is evaluated at x - x_origin
    parameters: list[FitParameter] = field(default_factory=list)
    covariance: list[list[float]] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    data_range: list[float] = field(default_factory=list)
    fingerprint: str = ""  # of the data used, to notice when a fit is out of date
    id: str = field(default_factory=new_id)

    def values(self) -> np.ndarray:
        return np.array([p.value for p in self.parameters], float)


@dataclass
class Note:
    name: str
    text: str = ""
    id: str = field(default_factory=new_id)


@dataclass
class Script:
    name: str
    code: str = ""
    id: str = field(default_factory=new_id)


# --- helpers --------------------------------------------------------------------------


def unique_name(base: str, taken: set[str]) -> str:
    base = base.strip() or "Untitled"
    if base not in taken:
        return base
    n = 2
    while f"{base} {n}" in taken:
        n += 1
    return f"{base} {n}"


def to_dict(obj):
    """Dataclasses to plain containers. Arrays are kept as arrays."""
    if is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def from_dict(cls, data: dict):
    """Rebuild a dataclass, ignoring unknown keys so newer files still open."""
    if not isinstance(data, dict):
        raise FitTheSigmaError("The project file is damaged")
    hints = _hints(cls)
    return cls(**{k: _convert(hints[k], v) for k, v in data.items() if k in hints})


_HINTS: dict[type, dict] = {}


def _hints(cls):
    if cls not in _HINTS:
        _HINTS[cls] = typing.get_type_hints(cls)
    return _HINTS[cls]


def _convert(hint, value):
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        hint = next(a for a in typing.get_args(hint) if a is not type(None))
        origin = typing.get_origin(hint)
    if is_dataclass(hint):
        return from_dict(hint, value)
    if origin is list:
        (item,) = typing.get_args(hint)
        return [_convert(item, v) for v in value]
    if hint is np.ndarray:
        return frozen(value)
    if hint is float:
        return float(value)
    if hint is int:
        return int(value)
    if hint is bool:
        return bool(value)
    if hint is str:
        return str(value)
    return value
