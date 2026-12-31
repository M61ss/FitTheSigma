"""Turns the traces of a graph into arrays ready to draw, with a cache between repaints."""

from __future__ import annotations

import os.path
from dataclasses import dataclass

import numpy as np

from plotessa.analysis import fitting, models
from plotessa.core.errors import PlotessaError
from plotessa.core.expressions import parse
from plotessa.core.model import Fit, Matrix, Table, Trace
from plotessa.core.project import Project
from plotessa.plotting.markup import escape


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    sx: np.ndarray | None = None
    sy: np.ndarray | None = None
    excluded: np.ndarray | None = None  # mask, only when some row is excluded
    increasing: bool = False


class Source:
    """Looks things up in a project. Call ``invalidate`` whenever the project changes."""

    def __init__(self, project: Project, translate=lambda text: text):
        self.project = project
        self.translate = translate  # for the few words that appear in figures by default
        self._series: dict[str, tuple[tuple, Series | None, object]] = {}  # what it was made from, the result, the arrays used
        self._sigmas: dict[tuple[str, str], tuple[tuple, np.ndarray | None, object]] = {}
        self._states: dict[str, tuple[tuple, object]] = {}
        self._current: set[str] = set()  # traces already compared with the project after its last change
        self._models: dict[str, models.Model] = {}
        self.limits: dict[tuple, tuple[float, float] | None] = {}  # filled by Figure

    def invalidate(self) -> None:
        """The project changed. What did not change is noticed and kept, so a new colour costs nothing."""
        self._current.clear()
        self._states.clear()
        self._models.clear()
        alive = {t.id for g in self.project.graphs for p in g.panels for t in p.traces}
        self._series = {k: v for k, v in self._series.items() if k in alive}
        self.limits = {k: v for k, v in self.limits.items() if k[0] in alive}
        tables = {t.id for t in self.project.tables}
        self._sigmas = {k: v for k, v in self._sigmas.items() if k[0] in tables}

    # data

    def series(self, trace: Trace) -> Series | None:
        if trace.id not in self._current:
            key, arrays = self._made_from(trace)
            if trace.id not in self._series or self._series[trace.id][0] != key:
                try:
                    found = self._load(trace)
                except PlotessaError:
                    found = None
                self._series[trace.id] = key, found, arrays
                self.limits = {k: v for k, v in self.limits.items() if k[0] != trace.id}
            self._current.add(trace.id)
        return self._series[trace.id][1]

    def _state(self, table: Table) -> tuple[tuple, object]:
        if table.id not in self._states:
            state, arrays = table.state()
            self._states[table.id] = (state, tuple(table.excluded)), arrays
        return self._states[table.id]

    def _made_from(self, trace: Trace) -> tuple[tuple, object]:
        """Everything the numbers of a trace depend on."""
        fit = self.fit(trace) if trace.kind == "residuals" else None
        table = self.project.get(fit.table if fit else trace.table)
        state, arrays = self._state(table) if isinstance(table, Table) else ((), None)
        settings = (trace.kind, trace.table, trace.x, trace.y, trace.factor, trace.offset)
        if fit:
            settings += (fit.id, fit.x, fit.y, repr(fit.model), fit.x_origin, fit.x_min, fit.x_max, fit.use_sigma_y,
                         tuple(p.value for p in fit.parameters))
        return (settings, state), arrays

    def sigma(self, table: Table, column) -> np.ndarray | None:
        """Uncertainties of a column, calculated again only if the table changed."""
        if column.uncertainty.kind != "auto":
            return table.sigma(column)
        (state, _), arrays = self._state(table)
        key = table.id, column.id
        if key not in self._sigmas or self._sigmas[key][0] != state:
            self._sigmas[key] = state, table.sigma(column), arrays
        return self._sigmas[key][1]

    def _load(self, trace: Trace) -> Series | None:
        if trace.kind == "xy":
            table = self.project.get(trace.table)
            if table is None:
                return None
            y = table.find(trace.y)
            x = table.find(trace.x) if trace.x else None
            if y is None or y.is_text or (trace.x and (x is None or x.is_text)):
                return None
            xs = x.values if x is not None else np.arange(len(y.values), dtype=float)
            out = Series(xs, y.values, self.sigma(table, x) if x is not None else None, self.sigma(table, y))
            if table.excluded:
                out.excluded = ~table.included()
        elif trace.kind == "residuals":
            fit = self.fit(trace)
            table = self.project.get(fit.table) if fit else None
            if table is None:
                return None
            x, y = table.find(fit.x), table.find(fit.y)
            if y is None or y.is_text or (fit.x and (x is None or x.is_text)):
                return None
            xs = x.values if x is not None else np.arange(len(y.values), dtype=float)
            keep = table.included() & np.isfinite(xs) & np.isfinite(y.values)
            if fit.x_min is not None:
                keep &= xs >= fit.x_min
            if fit.x_max is not None:
                keep &= xs <= fit.x_max
            residual = y.values[keep] - self.model(fit)(xs[keep] - fit.x_origin, *fit.values())
            sigma = self.sigma(table, y) if fit.use_sigma_y else None
            out = Series(xs[keep], residual, None, None if sigma is None else sigma[keep])
        else:
            return None
        if trace.kind == "xy" and (trace.factor != 1 or trace.offset):
            out.y = out.y * trace.factor + trace.offset
            out.sy = None if out.sy is None else out.sy * abs(trace.factor)
        with np.errstate(invalid="ignore"):
            out.increasing = bool(len(out.x) < 2 or np.all(np.diff(out.x) >= 0))
        return out

    def fit(self, trace: Trace) -> Fit | None:
        return next((f for f in self.project.fits if f.id == trace.fit), None)

    def model(self, fit: Fit) -> models.Model:
        if fit.id not in self._models:
            self._models[fit.id] = models.build(fit.model)
        return self._models[fit.id]

    def matrix(self, trace: Trace) -> Matrix | None:
        return next((m for m in self.project.matrices if m.id == trace.matrix), None)

    def curve(self, trace: Trace, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None] | None:
        """Fit or function evaluated at ``x``, with the half width of its band if it has one."""
        found = self._curve(trace, x)
        if found is None or (trace.factor == 1 and not trace.offset):
            return found
        y, half = found
        return y * trace.factor + trace.offset, None if half is None else half * abs(trace.factor)

    def _curve(self, trace: Trace, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None] | None:
        try:
            if trace.kind == "function":
                y = np.asarray(parse(trace.expression).evaluate({"x": x}), float)
                return np.broadcast_to(y, x.shape), None
            fit = self.fit(trace)
            if fit is None:
                return None
            model = self.model(fit)
            p = fit.values()
            x = x - fit.x_origin
            if len(p) != len(model.parameters):
                return None
            y = model(x, *p)
            half = None
            covariance = np.array(fit.covariance, float)
            if trace.band != "none" and covariance.shape == (len(p), len(p)) and np.isfinite(covariance).all():
                stats = fit.stats
                half = fitting.band(model, x, p, covariance, int(stats.get("dof", 0)),
                                    bool(stats.get("weighted")), trace.band_level,
                                    stats.get("residual_sd") if trace.band == "prediction" else None)
            return y, half
        except PlotessaError:
            return None

    # names

    def label(self, trace: Trace) -> str:
        """Legend text, in figure markup."""
        if trace.label:
            return trace.label
        if trace.kind == "xy":
            table = self.project.get(trace.table)
            column = table.find(trace.y) if table else None
            return escape(column.name) if column else ""
        if trace.kind == "function":
            return trace.expression
        if trace.kind == "image":
            matrix = self.matrix(trace)
            return escape(matrix.name) if matrix else ""
        fit = self.fit(trace)
        if fit is None:
            return ""
        return escape(fit.name)

    def axis_name(self, trace: Trace, which: str) -> tuple[str, str]:
        """What a trace puts on the "x" or "y" axis: name and unit."""
        def of(column):
            return (escape(column.name), column.unit or ("h:min:s" if column.display == "time" else "")) if column else ("", "")

        if trace.kind == "image":
            m = self.matrix(trace)
            return (m.x_label if which == "x" else m.y_label, "") if m else ("", "")
        if trace.kind == "function":
            return which, ""
        owner = trace if trace.kind == "xy" else self.fit(trace)
        table = self.project.get(owner.table) if owner else None
        if table is None:
            return "", ""
        if which == "x":
            x = table.find(owner.x)
            return of(x) if x else (self.translate("Row"), "")
        name, unit = of(table.find(owner.y))
        return (self.translate("Residuals"), unit) if trace.kind == "residuals" else (name, unit)

    def axis_kind(self, traces: list[Trace], which: str) -> str:
        """ "date" or "time" if everything measured on an axis is of that kind, else "number"."""
        kinds = set()
        for trace in traces:
            owner = trace if trace.kind == "xy" else self.fit(trace)
            table = self.project.get(owner.table) if owner else None
            if trace.kind == "image" or trace.kind == "residuals" and which == "y":
                return "number"
            if table is not None:
                column = table.find(owner.x if which == "x" else owner.y)
                kinds.add(column.display if column else "number")
        return kinds.pop() if len(kinds) == 1 else "number"

    def axis_label(self, traces: list[Trace], which: str) -> str:
        """Automatic label of an axis shared by some traces.

        One quantity gives "V (mV)". Several with the same unit give their common words
        ("V 300 K", "V 350 K": "V") or, if they have none, up to three names.
        """
        found = list(dict.fromkeys(n for n in (self.axis_name(t, which) for t in traces) if n[0]))
        if which == "x" or any(t.kind != "function" for t in traces):
            data = list(dict.fromkeys(n for n in (self.axis_name(t, which) for t in traces if t.kind != "function") if n[0]))
            found = data or found
        if not found:
            return ""
        if which == "x":
            found = found[:1]
        units = {unit for _, unit in found}
        tail = f" ({unit})" if len(units) == 1 and (unit := next(iter(units))) else ""
        names = [name for name, _ in found]
        if len(names) > 1:
            words = os.path.commonprefix([name.split() for name in names])
            if words:
                return " ".join(words) + tail
            if len(units) > 1:
                names = [n + (f" ({u})" if u else "") for n, u in found]
            if len(names) > 3:
                return tail.strip(" ()")
        return ", ".join(names) + tail
