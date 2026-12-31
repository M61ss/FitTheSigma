"""Turns the traces of a graph into arrays ready to draw, with a cache between repaints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plotessa.analysis import fitting, models
from plotessa.core.errors import PlotessaError
from plotessa.core.expressions import parse
from plotessa.core.model import Fit, Matrix, Trace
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
        self._series: dict[str, Series | None] = {}
        self._models: dict[str, models.Model] = {}
        self.limits: dict[tuple, tuple[float, float] | None] = {}  # filled by Figure

    def invalidate(self) -> None:
        self._series.clear()
        self._models.clear()
        self.limits.clear()

    # data

    def series(self, trace: Trace) -> Series | None:
        if trace.id not in self._series:
            try:
                self._series[trace.id] = self._load(trace)
            except PlotessaError:
                self._series[trace.id] = None
        return self._series[trace.id]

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
            out = Series(xs, y.values, table.sigma(x) if x is not None else None, table.sigma(y))
            if table.excluded:
                out.excluded = ~table.included()
        elif trace.kind == "residuals":
            fit = self.fit(trace)
            table = self.project.get(fit.table) if fit else None
            if table is None:
                return None
            x, y = table.find(fit.x), table.find(fit.y)
            if y is None or y.is_text:
                return None
            xs = x.values if x is not None else np.arange(len(y.values), dtype=float)
            keep = table.included() & np.isfinite(xs) & np.isfinite(y.values)
            if fit.x_min is not None:
                keep &= xs >= fit.x_min
            if fit.x_max is not None:
                keep &= xs <= fit.x_max
            residual = y.values[keep] - self.model(fit)(xs[keep], *fit.values())
            sigma = table.sigma(y) if fit.use_sigma_y else None
            out = Series(xs[keep], residual, None, None if sigma is None else sigma[keep])
        else:
            return None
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
        try:
            if trace.kind == "function":
                y = np.asarray(parse(trace.expression).evaluate({"x": x}), float)
                return np.broadcast_to(y, x.shape), None
            fit = self.fit(trace)
            if fit is None:
                return None
            model = self.model(fit)
            p = fit.values()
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

    def axis_labels(self, trace: Trace) -> tuple[str, str]:
        """Default labels of the x and y axes for a trace."""
        def of(column):
            if column is None:
                return ""
            return escape(column.name) + (f" ({column.unit})" if column.unit else "")

        if trace.kind == "image":
            m = self.matrix(trace)
            return (m.x_label, m.y_label) if m else ("", "")
        if trace.kind == "function":
            return "x", "y"
        owner = trace if trace.kind == "xy" else self.fit(trace)
        table = self.project.get(owner.table) if owner else None
        if table is None:
            return "", ""
        x, y = table.find(owner.x), table.find(owner.y)
        x_label = of(x) if x else self.translate("Row")
        if trace.kind == "residuals":
            return x_label, self.translate("Residuals") + (f" ({y.unit})" if y and y.unit else "")
        return x_label, of(y)
