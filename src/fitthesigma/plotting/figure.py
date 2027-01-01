"""Draws a graph with QPainter.

One routine serves the screen, PDF, SVG and bitmaps, so an exported figure is exactly what
was on screen. Everything is laid out in units of 1/20 point (U per point); the caller scales
the painter. ``pixel`` is the size of a device pixel in those units and only controls how
finely dense data are thinned out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF

from fitthesigma.core.model import Annotation, Axis, Graph, Panel, Trace
from fitthesigma.plotting import colors, markup, surface
from fitthesigma.plotting.source import Series, Source
from fitthesigma.plotting.ticks import Scale, Tick, make_scale, ticks

U = 20.0  # units per point
MM = 72 / 25.4 * U  # units per millimetre
SLANT = math.sqrt(0.5)  # labels that do not fit are written at 45 degrees
DENSE = 20_000  # above this many visible markers, draw them as a bitmap
MANY_LINES = 60_000  # a line that wanders more than this is a solid patch: a part of it looks the same


@dataclass
class PanelGeometry:
    panel: Panel
    plot: QRectF = field(default_factory=QRectF)
    x: Scale = None
    left: Scale = None
    right: Scale | None = None
    legend: QRectF | None = None
    annotations: dict[str, QRectF] = field(default_factory=dict)
    x_owner: Panel = None  # the panel whose x axis settings apply (shared axes)
    colorbar: QRectF | None = None
    view: surface.View | None = None  # for surfaces

    def to_data(self, point: QPointF, axis: str = "left") -> tuple[float, float]:
        scale = self.right if axis == "right" and self.right else self.left
        fx = (point.x() - self.plot.left()) / self.plot.width()
        fy = (self.plot.bottom() - point.y()) / self.plot.height()
        return float(self.x.value(fx)), float(scale.value(fy))

    def to_unit(self, x, y, axis: str = "left"):
        if self.view:  # a point of the floor
            fx, fy = np.broadcast_arrays(self.x.fraction(x), self.left.fraction(y))
            page = self.view.project(np.stack([fx, fy, np.zeros_like(fx)], -1))
            return page[..., 0], page[..., 1]
        scale = self.right if axis == "right" and self.right else self.left
        return (self.plot.left() + self.x.fraction(x) * self.plot.width(),
                self.plot.bottom() - scale.fraction(y) * self.plot.height())


@dataclass
class _Axes:
    """Ticks and texts of one panel while the layout is being worked out."""

    ticks: dict[str, tuple[list[Tick], list[float], int]] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    slanted: bool = False  # the numbers or names under the x axis


def size(graph: Graph) -> tuple[float, float]:
    return graph.width * MM, graph.height * MM


def polygon(x: np.ndarray, y: np.ndarray) -> QPolygonF:
    """QPolygonF from arrays, without a Python loop."""
    n = len(x)
    out = QPolygonF()
    out.resize(n)
    if n:
        import shiboken6

        memory = np.frombuffer(shiboken6.VoidPtr(out.data(), n * 16, True), dtype=np.float64).reshape(n, 2)
        memory[:, 0] = x
        memory[:, 1] = y
    return out


class Figure:
    def __init__(self, graph: Graph, source: Source, dark: bool = False):
        self.graph, self.source, self.dark = graph, source, dark
        self.pt = U
        self.font = graph.font_size * U

    # --- limits -----------------------------------------------------------------------

    def _limits(self, panel: Panel, which: str) -> tuple[float | None, float | None, bool]:
        """Smallest and largest value on an axis, and whether to leave some air around."""
        axis = panel.axis(which)
        log = axis.scale == "log"
        lows, highs, pad = [], [], True
        for trace in panel.traces:
            if not trace.visible or (which != "x" and trace.axis != which):
                continue
            if trace.kind == "image":
                m = self.source.matrix(trace)
                if m is not None:
                    origin, step, count = (m.x0, m.dx, m.values.shape[1]) if which == "x" else (
                        m.y0, m.dy, m.values.shape[0])
                    if panel.surface:  # its corners are the values; an image has cells around them
                        ends = sorted((origin, origin + step * (count - 1)))
                    else:
                        ends = sorted((origin - step / 2, origin + step * (count - 0.5)))
                    lows.append(ends[0])
                    highs.append(ends[1])
                    pad = False
                continue
            s = self.source.series(trace)
            if s is None or not len(s.x):
                continue
            key = (trace.id, which, log, trace.shape, trace.fill, trace.x_errors, trace.y_errors)
            if key not in self.source.limits:
                self.source.limits[key] = self._extent(trace, s, which, log)
            if self.source.limits[key] is None:
                continue
            low, high = self.source.limits[key]
            lows.append(low)
            highs.append(high)
        if not lows:
            if which != "x":
                return *self._curve_limits(panel, which), True
            fits = [f for t in panel.traces if (f := self.source.fit(t)) and f.data_range]
            if fits:
                return min(f.data_range[0] for f in fits), max(f.data_range[1] for f in fits), True
            return (0.0, 10.0, False) if any(t.kind == "function" for t in panel.traces) else (None, None, True)
        return min(lows), max(highs), pad

    def _extent(self, trace: Trace, s: Series, which: str, log: bool) -> tuple[float, float] | None:
        """Range covered by a trace on an axis, error bars included."""
        values, sigma = (s.x, s.sx if trace.x_errors else None) if which == "x" else (
            s.y, s.sy if trace.y_errors else None)
        good = np.isfinite(s.x) & np.isfinite(s.y)
        if log:
            good &= values > 0
        v = values[good]
        if not len(v):
            return None
        low, high = float(v.min()), float(v.max())
        if sigma is not None and len(v) < 200_000:
            e = np.nan_to_num(sigma[good])
            high = float((v + e).max())
            reach = v - e
            if log:
                reach = reach[reach > 0]
            low = min(low, float(reach.min())) if len(reach) else low
        if trace.shape == "bars":
            if which == "x":
                half = self.bar_width(v) / 2
                low, high = low - half, high + half
            elif not log:
                low, high = min(low, trace.offset), max(high, trace.offset)
        elif trace.shape == "box" and which == "x":
            half = self.bar_width(v) / 2
            low, high = low - half, high + half
        elif (trace.fill or trace.shape == "stems") and which != "x" and not log:
            low, high = min(low, trace.offset), max(high, trace.offset)
        return low, high

    def _curve_limits(self, panel: Panel, which: str):
        """Limits of a panel that only shows curves."""
        x_axis = panel.x
        low, high, pad = self._limits(panel, "x")
        scale = make_scale(x_axis, low, high, pad)
        grid = scale.value(np.linspace(0, 1, 400))
        values = [c[0] for t in panel.traces if t.visible and t.axis == which and t.kind in ("fit", "function")
                  and (c := self.source.curve(t, grid)) is not None]
        flat = np.concatenate(values) if values else np.array([])
        flat = flat[np.isfinite(flat)]
        if panel.axis(which).scale == "log":
            flat = flat[flat > 0]
        return (float(flat.min()), float(flat.max())) if len(flat) else (None, None)

    @staticmethod
    def bar_width(x: np.ndarray) -> float:
        steps = np.diff(np.unique(x))
        return float(steps.min()) if len(steps) else 1.0

    def _scales(self, panel: Panel) -> PanelGeometry:
        owner, members = self.graph.x_owner(panel), self.graph.x_group(panel)
        limits = [self._limits(p, "x") for p in members]
        known = [v for v in limits if v[0] is not None]
        low = min((v[0] for v in known), default=None)
        high = max((v[1] for v in known), default=None)
        pad = all(v[2] for v in known) if known else True
        g = PanelGeometry(panel, x_owner=owner)

        def shown(panels, which):
            return [t for p in panels for t in p.traces if t.visible and (which == "x" or t.axis == which)]

        traces = shown(members, "x")
        kind, names = self.source.axis_kind(traces, "x"), ()
        if kind == "name":
            names = self.source.axis_names(traces)
            low, high, pad = -0.5, max(len(names), 1) - 0.5, False
        g.x = make_scale(owner.x, low, high, pad, kind, names)
        g.left = make_scale(panel.left, *self._limits(panel, "left"), self.source.axis_kind(shown([panel], "left"), "y"))
        if any(t.axis == "right" and t.visible for t in panel.traces):
            g.right = make_scale(panel.right, *self._limits(panel, "right"), self.source.axis_kind(shown([panel], "right"), "y"))
        return g

    # --- layout -----------------------------------------------------------------------

    def _text(self, text: str, scale: float = 1.0, bold: bool = False) -> markup.TextBlock:
        return markup.layout(text, self.graph.font, self.font * scale, bold)

    def _axis_label(self, panel: Panel, which: str) -> str:
        axis = panel.axis(which)
        if axis.label:
            return axis.label if axis.label.strip() else ""
        traces = [t for t in panel.traces if t.visible and (which == "x" or t.axis == which)]
        return self.source.axis_label(traces, "x" if which == "x" else "y")

    def _measure(self, g: PanelGeometry, width: float, height: float) -> _Axes:
        a = _Axes()
        if g.panel.surface:  # its axes are inside the panel
            return a
        if g.x.kind == "name":
            a.ticks["x"], a.slanted = self._names(g.x, width)
        else:
            a.ticks["x"] = ticks(g.x, int(width / (self.font * (5.2 if g.x.kind == "number" else 7))))
        a.ticks["left"] = ticks(g.left, int(height / (self.font * 3.2)))
        if g.right:
            a.ticks["right"] = ticks(g.right, int(height / (self.font * 3.2)))
        for which in a.ticks:
            owner = g.x_owner if which == "x" else g.panel
            if not owner.axis(which).numbers:
                major, minor, _ = a.ticks[which]
                a.ticks[which] = [Tick(t.value, "") for t in major], minor, 0
            a.labels[which] = self._axis_label(owner, which) or (
                self._axis_label(g.panel, which) if which == "x" and not owner.x.label else "")
        return a

    def _names(self, scale: Scale, width: float) -> tuple[tuple, bool]:
        """Ticks with names: on one line if there is room, else on more lines, else slanted, and at last only some."""
        major = ticks(scale, 10**9)[0]
        room = width / (scale.high - scale.low) - 4 * U
        wrapped = [Tick(t.value, t.label if self._text(t.label).width <= room else t.label.replace(" ", "\n")) for t in major[:100]]
        if len(major) <= 100 and all(self._text(t.label).width <= room for t in wrapped):
            return (wrapped, [], 0), False
        return ticks(scale, max(1, int(width / (self._text("0").height * 1.15)))), True

    def _x_labels_height(self, a: _Axes) -> float:
        blocks = [self._text(t.label) for t in a.ticks["x"][0]] or [self._text("0")]
        return max((b.width + b.height) * SLANT if a.slanted else b.height for b in blocks)

    def _tick_length(self, axis: Axis) -> float:
        return 3.5 * U if axis.ticks in ("out", "both") else 0.0

    def layout(self) -> list[PanelGeometry]:
        graph = self.graph
        total_w, total_h = size(graph)
        geometry = [self._scales(p) for p in graph.panels]
        rows, cols = max(graph.rows, 1), max(graph.columns, 1)
        weights = np.array([graph.row_weights[r] if r < len(graph.row_weights) else 1.0 for r in range(rows)])
        weights = np.where(weights > 0, weights, 1.0)
        outer = 6 * U
        w, h = total_w / cols, total_h / rows
        line = self._text("0").height
        self._axes: dict[str, _Axes] = {}
        for _ in range(2):  # tick labels depend on the size, and the size on tick labels
            left, right = np.zeros(cols), np.zeros(cols)
            top, bottom = np.zeros(rows), np.zeros(rows)
            for g in geometry:
                p = g.panel
                if p.row >= rows or p.column >= cols:
                    continue
                known = g.plot.width() > 0
                a = self._measure(g, g.plot.width() if known else w * 0.8, g.plot.height() if known else h * 0.8)
                self._axes[p.id] = a
                lowest = g.x_owner is p
                for which, side in (("left", left), ("right", right)):
                    if which not in a.ticks:
                        continue
                    labels = max((self._text(t.label).width for t in a.ticks[which][0]), default=0)
                    need = self._tick_length(p.axis(which)) + 3 * U + labels
                    if a.labels[which]:
                        need += self._text(a.labels[which]).height + 3 * U
                    side[p.column] = max(side[p.column], need)
                if a.slanted and lowest:  # a slanted name begins to the left of its tick
                    begins = max((self._text(t.label).width * SLANT - float(g.x.fraction(t.value)) * g.plot.width()
                                  for t in a.ticks["x"][0]), default=0)
                    left[p.column] = max(left[p.column], min(begins, total_w / 4))
                if self._colorbar(p) is not None:
                    side_need = self.font * 1.3 + self._colorbar_text_width(p) + 14 * U
                    right[p.column] = max(right[p.column], side_need + (right[p.column] if g.right else 0))
                if lowest and not p.surface:
                    need = self._tick_length(p.x) + 3 * U + min(self._x_labels_height(a), total_h / 3)
                    if a.labels["x"] or a.ticks["x"][2]:
                        need += self._text(a.labels["x"] or "0").height + 1.5 * U
                    bottom[p.row] = max(bottom[p.row], need)
                need = 0.0
                if p.title:
                    need += self._text(p.title, 1.1, True).height + 3 * U
                if any(a.ticks[k][2] for k in ("left", "right") if k in a.ticks):
                    need = max(need, line * 1.25)
                top[p.row] = max(top[p.row], need)
            gap_x, gap_y = 10 * U, (5 if graph.share_x else 10) * U
            # Half a label may stick out past the last tick.
            right = np.maximum(right, 6 * U)
            top = np.maximum(top, np.where(np.arange(rows) == 0, 3 * U, 0))
            free_w = total_w - 2 * outer - left.sum() - right.sum() - gap_x * (cols - 1)
            free_h = total_h - 2 * outer - top.sum() - bottom.sum() - gap_y * (rows - 1)
            w = max(free_w / cols, 10 * U)
            heights = np.maximum(max(free_h, 10 * U) * weights / weights.sum(), 6 * U)
            for g in geometry:
                r, c = min(g.panel.row, rows - 1), min(g.panel.column, cols - 1)
                x = outer + left[: c + 1].sum() + right[:c].sum() + c * (w + gap_x)
                y = outer + top[: r + 1].sum() + bottom[:r].sum() + heights[:r].sum() + r * gap_y
                g.plot = QRectF(x, y, w, heights[r])
        return geometry

    # --- painting ---------------------------------------------------------------------

    def _color(self, name: str, alpha: float = 1.0) -> QColor:
        c = QColor(colors.resolve(name, self.dark))
        if alpha < 1:
            c.setAlphaF(alpha)
        return c

    def _pen(self, color: QColor, width: float, style: str = "solid") -> QPen:
        pen = QPen(color, width * U)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pattern = {"dash": [4, 2.5], "dot": [1.2, 1.8], "dashdot": [4, 2, 1.2, 2]}.get(style)
        if pattern:
            pen.setDashPattern(pattern)
        return pen

    def paint(self, painter: QPainter, pixel: float = 1.0, background: bool = True) -> list[PanelGeometry]:
        """Draw everything. The painter must already map figure units to the device."""
        self.pixel = max(pixel, 1e-6)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        w, h = size(self.graph)
        if background:
            painter.fillRect(QRectF(0, 0, w, h), QColor(colors.PAPER[self.dark]))
        geometry = self.layout()
        for g in geometry:
            if g.plot.width() > 0 and g.plot.height() > 0:
                self._panel(painter, g)
        return geometry

    def _panel(self, painter: QPainter, g: PanelGeometry) -> None:
        p, plot, axes = g.panel, g.plot, self._axes[g.panel.id]
        if p.surface:
            self._surface(painter, g)
            self._texts(painter, g, axes)
            return
        painter.save()
        painter.setClipRect(plot)
        for trace in p.traces:
            if trace.kind == "image" and trace.visible:
                self._image(painter, g, trace)
        self._grid(painter, g, axes)
        for trace in p.traces:
            if trace.visible and trace.kind != "image" and (trace.axis != "right" or g.right):
                self._trace(painter, g, trace)
        painter.restore()
        self._frame(painter, g, axes)
        self._texts(painter, g, axes)

    def _texts(self, painter: QPainter, g: PanelGeometry, axes: _Axes) -> None:
        """What lies around and over the curves of a panel."""
        p, plot = g.panel, g.plot
        if p.title:
            block = self._text(p.title, 1.1, True)
            painter.setPen(self._color("ink"))
            offset = self._text("0").height * 1.1 if any(axes.ticks[k][2] for k in ("left", "right") if k in axes.ticks
                                                          ) and block.width > plot.width() * 0.6 else 0
            block.draw(painter, plot.center().x() - block.width / 2, plot.top() - block.height - 3 * U - offset)
        if p.letter:
            block = self._text(p.letter, 1.1, True)
            painter.setPen(self._color("ink"))
            block.draw(painter, plot.left() + 5 * U, plot.top() + 4 * U)
        if not p.surface:
            self._legend(painter, g)
        for annotation in p.annotations:
            self._annotation(painter, g, annotation)
        bar = self._colorbar(p)
        if bar is not None:
            self._paint_colorbar(painter, g, bar)

    def _grid(self, painter, g, axes) -> None:
        lines = []
        plot = g.plot
        if g.x_owner.x.grid:
            for t in axes.ticks["x"][0]:
                x = plot.left() + float(g.x.fraction(t.value)) * plot.width()
                lines.append(QLineF(x, plot.top(), x, plot.bottom()))
        if g.panel.left.grid:
            for t in axes.ticks["left"][0]:
                y = plot.bottom() - float(g.left.fraction(t.value)) * plot.height()
                lines.append(QLineF(plot.left(), y, plot.right(), y))
        if lines:
            painter.setPen(self._pen(QColor(colors.GRID[self.dark]), 0.6))
            painter.drawLines(lines)

    def _frame(self, painter, g, axes) -> None:
        plot, p = g.plot, g.panel
        x_axis = g.x_owner.x
        pen = self._pen(self._color("ink"), self.graph.axis_width)
        pen.setCapStyle(Qt.PenCapStyle.SquareCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        lines = [QLineF(plot.bottomLeft(), plot.bottomRight()), QLineF(plot.topLeft(), plot.bottomLeft())]
        if x_axis.mirror:
            lines.append(QLineF(plot.topLeft(), plot.topRight()))
        if p.left.mirror or g.right:
            lines.append(QLineF(plot.topRight(), plot.bottomRight()))

        def marks(which, axis, scale, positions, length):
            inside = length if axis.ticks in ("in", "both") else 0
            outside = length if axis.ticks in ("out", "both") else 0
            if not inside and not outside:
                return
            for v in positions:
                f = float(scale.fraction(v))
                if not -1e-6 <= f <= 1 + 1e-6:
                    continue
                if which == "x":
                    x = plot.left() + f * plot.width()
                    lines.append(QLineF(x, plot.bottom() - inside, x, plot.bottom() + outside))
                    if axis.mirror:
                        lines.append(QLineF(x, plot.top(), x, plot.top() + (inside or outside)))
                else:
                    y = plot.bottom() - f * plot.height()
                    if which == "left":
                        lines.append(QLineF(plot.left() - outside, y, plot.left() + inside, y))
                        if axis.mirror and not g.right:
                            lines.append(QLineF(plot.right() - (inside or outside), y, plot.right(), y))
                    else:
                        lines.append(QLineF(plot.right() - inside, y, plot.right() + outside, y))

        for which, axis, scale in (("x", x_axis, g.x), ("left", p.left, g.left), ("right", p.right, g.right)):
            if scale is not None:
                major, minor, _ = axes.ticks[which]
                marks(which, axis, scale, [t.value for t in major], 3.5 * U)
                marks(which, axis, scale, minor, 2 * U)
        painter.drawLines(lines)

        painter.setPen(self._color("ink"))
        gap = 3 * U
        if g.x_owner is p:
            major, _, power = axes.ticks["x"]
            line_height = min(self._x_labels_height(axes), size(self.graph)[1] / 3)
            y = plot.bottom() + self._tick_length(x_axis) + gap
            last_end = -math.inf
            for t in sorted(major, key=lambda t: float(g.x.fraction(t.value))):
                block = self._text(t.label)
                x = plot.left() + float(g.x.fraction(t.value)) * plot.width() - block.width / 2
                if axes.slanted:
                    painter.save()
                    painter.translate(x + block.width / 2, y)
                    painter.rotate(-45)
                    block.draw(painter, -block.width, -block.height * 0.2)
                    painter.restore()
                elif x > last_end:
                    block.draw(painter, x, y, 0.5)
                    last_end = x + block.width + 2 * U
            y += line_height + 1.5 * U
            if axes.labels["x"]:
                block = self._text(axes.labels["x"])
                block.draw(painter, plot.center().x() - block.width / 2, y, 0.5)
            if power:
                block = self._text(f"×10^{{{power}}}".replace("-", "−"))
                block.draw(painter, plot.right() - block.width, y)
        for which, scale in (("left", g.left), ("right", g.right)):
            if scale is None:
                continue
            major, _, power = axes.ticks[which]
            side = -1 if which == "left" else 1
            edge = plot.left() if which == "left" else plot.right()
            start = edge + side * (self._tick_length(p.axis(which)) + gap)
            widest = 0.0
            for t in major:
                block = self._text(t.label)
                widest = max(widest, block.width)
                y = plot.bottom() - float(scale.fraction(t.value)) * plot.height() - block.height / 2
                block.draw(painter, start - block.width if side < 0 else start, y)
            if power:
                block = self._text(f"×10^{{{power}}}".replace("-", "−"))
                block.draw(painter, plot.left() if side < 0 else plot.right() - block.width,
                           plot.top() - block.height - 1 * U)
            if axes.labels[which]:
                block = self._text(axes.labels[which])
                painter.save()
                x = start + side * (widest + gap)
                painter.translate(x - block.height if side < 0 else x + block.height, plot.center().y())
                painter.rotate(-90 if side < 0 else 90)
                block.draw(painter, -block.width / 2, 0, 0.5)
                painter.restore()

    # --- traces -----------------------------------------------------------------------

    def _trace(self, painter, g: PanelGeometry, trace: Trace) -> None:
        if trace.kind in ("fit", "function"):
            self._curve(painter, g, trace)
            return
        s = self.source.series(trace)
        if s is None or not len(s.x):
            return
        if trace.shape == "box":
            self._boxes(painter, g, trace, s)
            return
        keep = slice(None)
        if s.increasing and len(s.x) > 2000:  # look only at what is on screen
            ends = sorted((float(g.x.value(0)), float(g.x.value(1))))
            first, last = np.searchsorted(s.x, ends)
            keep = slice(max(int(first) - 1, 0), int(last) + 1)
        s = Series(*(None if a is None else a[keep] for a in (s.x, s.y, s.sx, s.sy, s.excluded)), s.increasing, s.width)
        px, py = g.to_unit(s.x, s.y, trace.axis)
        color = self._color(trace.color)
        base = g.plot.bottom()
        scale = g.right if trace.axis == "right" else g.left
        if not scale.log:
            base = float(np.clip(g.plot.bottom() - float(scale.fraction(trace.offset)) * g.plot.height(),
                                 g.plot.top() - 1e4, g.plot.bottom() + 1e4))
        shown = np.isfinite(px) & np.isfinite(py)
        faded = None
        if s.excluded is not None:
            faded = shown & s.excluded
            shown = shown & ~s.excluded

        if trace.kind == "residuals" and not scale.log:
            painter.setPen(self._pen(QColor(colors.MUTED[self.dark]), 0.8))
            painter.drawLine(QLineF(g.plot.left(), base, g.plot.right(), base))
        if trace.shape == "bars":
            self._bars(painter, trace, s, px, py, shown, base, g, color)
            color = self._color("ink")  # for error bars, which would vanish on bars of the same colour
        elif trace.shape == "stems":
            painter.setPen(self._pen(color, trace.line_width))
            x, low, high = self._columns(px[shown], py[shown], base)
            painter.drawLines([QLineF(a, b, a, c) for a, b, c in zip(x.tolist(), low.tolist(), high.tolist())])
        elif trace.line != "none" or trace.fill:
            # Excluded points are skipped, not gaps: the line joins their neighbours.
            joined = slice(None) if faded is None else ~s.excluded
            for lx, ly in self._segments(px[joined], py[joined], shown[joined], s.increasing, trace.shape == "step"):
                if trace.fill:
                    path = polygon(np.concatenate([lx[:1], lx, lx[-1:]]), np.concatenate([[base], ly, [base]]))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(self._color(trace.color, 0.18))
                    painter.drawPolygon(path)
                if trace.line != "none":
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    pen = self._pen(color, trace.line_width, trace.line)
                    if len(lx) > 2000:  # round joins cost a lot, and here nobody can see them
                        pen.setJoinStyle(Qt.PenJoinStyle.BevelJoin)
                    painter.setPen(pen)
                    if len(lx) > MANY_LINES and not s.increasing:
                        at = np.linspace(0, len(lx) - 2, MANY_LINES).astype(int)
                        painter.drawLines([QLineF(*v) for v in np.column_stack([lx[at], ly[at], lx[at + 1], ly[at + 1]]).tolist()])
                    else:
                        painter.drawPolyline(polygon(lx, ly))
        self._error_bars(painter, g, trace, s, px, py, shown, color)
        if trace.marker != "none":
            self._markers(painter, trace, px[shown], py[shown], color, g.plot)
        if faded is not None and faded.any():
            self._markers(painter, trace, px[faded], py[faded], QColor(colors.MUTED[self.dark]), g.plot, hollow=True)

    def _segments(self, px, py, shown, increasing, step):
        """Continuous pieces between gaps, thinned to what the device can show."""
        index = np.flatnonzero(shown)
        if not len(index):
            return
        for part in np.split(index, np.flatnonzero(np.diff(index) > 1) + 1):
            x, y = px[part], py[part]
            if step and len(x) > 1:
                x, y = np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]
            x, y = self._thin(x, y, increasing)
            limit = 1e7  # keeps coordinates far outside the page from overflowing the painter
            yield np.clip(x, -limit, limit), np.clip(y, -limit, limit)

    def _thin(self, x, y, increasing):
        if len(x) < 4000:
            return x, y
        column = np.floor(x / self.pixel)
        if increasing:  # keep first, lowest, highest and last point of every pixel column
            starts = np.flatnonzero(np.concatenate([[True], np.diff(column) != 0]))
            if len(starts) * 4 >= len(x):
                return x, y
            ends = np.concatenate([starts[1:], [len(x)]]) - 1
            low, high = np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)
            return np.repeat(x[starts], 4), np.column_stack([y[starts], low, high, y[ends]]).ravel()
        row = np.floor(y / self.pixel)
        moved = np.concatenate([[True], (np.diff(column) != 0) | (np.diff(row) != 0)])
        return x[moved], y[moved]

    def _columns(self, x, y, base):
        """Upright bars from ``base`` to y: positions and both ends. Those in the same pixel column become one."""
        low, high = np.minimum(y, base), np.maximum(y, base)
        if len(x) <= DENSE:
            return x, low, high
        column = np.floor(x / self.pixel)
        order = np.argsort(column, kind="stable")
        starts = np.flatnonzero(np.concatenate([[True], np.diff(column[order]) != 0]))
        return (column[order][starts] + 0.5) * self.pixel, np.minimum.reduceat(low[order], starts), np.maximum.reduceat(high[order], starts)

    def _bars(self, painter, trace, s, px, py, shown, base, g, color) -> None:
        x, y = s.x[shown], py[shown]
        half = (s.width or self.bar_width(x)) / 2 if len(x) else 0.5
        a, _ = g.to_unit(x - half, x)
        b, _ = g.to_unit(x + half, x)
        gap = min(0.8 * U, float(np.median(np.abs(b - a))) * 0.15) if len(x) else 0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._color(trace.color, 0.75))
        ok = np.isfinite(a) & np.isfinite(b)
        a, b, y = a[ok], b[ok], y[ok]
        left, width = np.minimum(a, b) + gap / 2, np.maximum(np.abs(b - a) - gap, self.pixel)
        inside = (left < g.plot.right()) & (left + width > g.plot.left())
        left, width, y = left[inside], width[inside], y[inside]
        if len(y) > DENSE:
            center, low, high = self._columns(left + width / 2, y, base)
            left, width = center - self.pixel / 2, np.full(len(center), self.pixel)
        else:
            low, high = np.minimum(y, base), np.maximum(y, base)
        rects = [QRectF(*r) for r in np.column_stack([left, low, width, high - low]).tolist()]
        painter.drawRects(rects)

    def _boxes(self, painter, g, trace, s) -> None:
        """From the first to the third quartile, a line at the median, whiskers, and the values beyond them as points."""
        boxes = self.source.boxes(trace)
        if not boxes:
            return
        x = np.array([b.x for b in boxes])
        half = (s.width or self.bar_width(x) * 0.6) / 2
        center, _ = g.to_unit(x, x, trace.axis)
        left, _ = g.to_unit(x - half, x, trace.axis)
        right, _ = g.to_unit(x + half, x, trace.axis)
        levels = np.array([(b.low, b.q1, b.median, b.q3, b.high) for b in boxes])
        _, py = g.to_unit(np.repeat(x, 5), levels.ravel(), trace.axis)
        # On a logarithmic axis, what is not positive lies below the page.
        py = np.clip(np.where(np.isfinite(py), py, g.plot.bottom() + 1e4), -1e7, 1e7).reshape(-1, 5)
        color, width = self._color(trace.color), trace.line_width
        for c, a, b, (low, q1, median, q3, high) in zip(center.tolist(), left.tolist(), right.tolist(), py.tolist()):
            if not all(map(math.isfinite, (a, b, c))) or max(a, b) < g.plot.left() or min(a, b) > g.plot.right():
                continue
            painter.setPen(self._pen(color, width))
            painter.setBrush(self._color(trace.color, 0.22))
            painter.drawRect(QRectF(QPointF(min(a, b), q3), QPointF(max(a, b), q1)))
            cap = (b - a) / 4
            painter.drawLines([QLineF(c, q1, c, low), QLineF(c, q3, c, high), QLineF(c - cap, low, c + cap, low),
                               QLineF(c - cap, high, c + cap, high)])
            painter.setPen(self._pen(color, width * 2))
            painter.drawLine(QLineF(a, median, b, median))
        if trace.marker != "none":
            px = np.repeat(center, [len(b.outliers) for b in boxes])
            _, py = g.to_unit(np.zeros(len(px)), np.concatenate([b.outliers for b in boxes]), trace.axis)
            good = np.isfinite(px) & np.isfinite(py)
            self._markers(painter, trace, px[good], py[good], color, g.plot)

    def _error_bars(self, painter, g, trace, s, px, py, shown, color) -> None:
        cap = trace.error_cap * U
        lines = []
        inside = shown & (px > g.plot.left() - 100 * U) & (px < g.plot.right() + 100 * U)
        index = np.flatnonzero(inside)
        if len(index) > 5000:  # beyond this, bars overlap into a solid block anyway
            index = index[np.linspace(0, len(index) - 1, 5000).astype(int)]
        if trace.y_errors and s.sy is not None:
            sigma = np.nan_to_num(s.sy[index])
            _, low = g.to_unit(s.x[index], s.y[index] - sigma, trace.axis)
            _, high = g.to_unit(s.x[index], s.y[index] + sigma, trace.axis)
            low = np.where(np.isfinite(low), low, g.plot.bottom() + cap * 4)
            for x, a, b, e in zip(px[index].tolist(), low.tolist(), high.tolist(), sigma.tolist()):
                if e > 0:
                    lines.append(QLineF(x, a, x, b))
                    if cap:
                        lines += [QLineF(x - cap, a, x + cap, a), QLineF(x - cap, b, x + cap, b)]
        if trace.x_errors and s.sx is not None:
            sigma = np.nan_to_num(s.sx[index])
            low, _ = g.to_unit(s.x[index] - sigma, s.y[index], trace.axis)
            high, _ = g.to_unit(s.x[index] + sigma, s.y[index], trace.axis)
            low = np.where(np.isfinite(low), low, g.plot.left() - cap * 4)
            for y, a, b, e in zip(py[index].tolist(), low.tolist(), high.tolist(), sigma.tolist()):
                if e > 0:
                    lines.append(QLineF(a, y, b, y))
                    if cap:
                        lines += [QLineF(a, y - cap, a, y + cap), QLineF(b, y - cap, b, y + cap)]
        if lines:
            painter.setPen(self._pen(color, 0.8))
            painter.drawLines(lines)

    @staticmethod
    def marker_path(marker: str, d: float) -> QPainterPath:
        r = d / 2
        path = QPainterPath()
        if marker in ("circle", "dot"):
            path.addEllipse(QPointF(0, 0), r, r)
        elif marker == "square":
            path.addRect(QRectF(-r * 0.9, -r * 0.9, 1.8 * r, 1.8 * r))
        elif marker == "plus":
            path.moveTo(-r, 0)
            path.lineTo(r, 0)
            path.moveTo(0, -r)
            path.lineTo(0, r)
        elif marker == "cross":
            path.moveTo(-r * 0.8, -r * 0.8)
            path.lineTo(r * 0.8, r * 0.8)
            path.moveTo(-r * 0.8, r * 0.8)
            path.lineTo(r * 0.8, -r * 0.8)
        else:
            points = {"triangle": [(0, -1.15), (1.05, 0.75), (-1.05, 0.75)],
                      "diamond": [(0, -1.25), (1.05, 0), (0, 1.25), (-1.05, 0)]}.get(marker)
            if points is None:  # star
                points = [((1.25 if k % 2 == 0 else 0.52) * math.sin(k * math.pi / 5),
                           -(1.25 if k % 2 == 0 else 0.52) * math.cos(k * math.pi / 5)) for k in range(10)]
            path.addPolygon(QPolygonF([QPointF(x * r, y * r) for x, y in points]))
            path.closeSubpath()
        return path

    def _marker_style(self, painter, trace, color, hollow=False) -> None:
        if trace.marker in ("plus", "cross"):
            painter.setPen(self._pen(color, max(0.9, trace.marker_size * 0.2)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        elif hollow or trace.marker_open:
            painter.setPen(self._pen(color, max(0.8, trace.marker_size * 0.17)))
            painter.setBrush(QColor(colors.PAPER[self.dark]))
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)

    def _marker_diameter(self, trace) -> float:
        return (trace.marker_size if trace.marker != "dot" else min(trace.marker_size, 1.5)) * U

    def _markers(self, painter, trace, x, y, color, plot, hollow=False) -> None:
        d = self._marker_diameter(trace)
        near = (x > plot.left() - d) & (x < plot.right() + d) & (y > plot.top() - d) & (y < plot.bottom() + d)
        x, y = x[near], y[near]
        if len(x) > DENSE:
            self._dense_markers(painter, x, y, d, color, plot)
            return
        filled_disc = trace.marker in ("circle", "dot") and not hollow and not trace.marker_open
        if filled_disc and len(x) > 200:
            pen = QPen(color, d)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(polygon(x, y))
            return
        path = self.marker_path(trace.marker, d)
        self._marker_style(painter, trace, color, hollow)
        for a, b in zip(x.tolist(), y.tolist()):
            painter.translate(a, b)
            painter.drawPath(path)
            painter.translate(-a, -b)

    def _dense_markers(self, painter, x, y, d, color, plot) -> None:
        """Hundreds of thousands of points: stamp them on a bitmap in constant time."""
        step = max(self.pixel, plot.width() / 4000)
        w, h = int(plot.width() / step) + 1, int(plot.height() / step) + 1
        column = np.clip(((x - plot.left()) / step).astype(int), 0, w - 1)
        row = np.clip(((y - plot.top()) / step).astype(int), 0, h - 1)
        grid = np.zeros((h, w), bool)
        grid[row, column] = True
        r = max(int(round(d / 2 / step)), 0)
        stamped = grid.copy()
        for dy in range(-r, r + 1):
            reach = int(math.sqrt(max(r * r - dy * dy, 0)))
            for dx in range(-reach, reach + 1):
                if dx or dy:
                    a = grid[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
                    stamped[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)] |= a
        pixels = np.zeros((h, w), np.uint32)
        pixels[stamped] = color.rgba()
        image = QImage(pixels.data, w, h, w * 4, QImage.Format.Format_ARGB32).copy()
        painter.drawImage(QRectF(plot.left(), plot.top(), w * step, h * step), image)

    def _curve(self, painter, g, trace) -> None:
        low, high = 0.0, 1.0
        if trace.kind == "fit" and trace.fit_range_only:
            fit = self.source.fit(trace)
            if fit and fit.data_range:
                low, high = sorted(float(g.x.fraction(v)) for v in fit.data_range)
                low, high = max(low, 0.0), min(high, 1.0)
        if not high > low:
            return
        count = int(np.clip(g.plot.width() / self.pixel / 1.5, 300, 3000))
        x = g.x.value(np.linspace(low, high, count))
        result = self.source.curve(trace, x)
        if result is None:
            return
        y, half = result
        color = self._color(trace.color)
        px, py = g.to_unit(x, y, trace.axis)
        if half is not None:
            _, top = g.to_unit(x, y + half, trace.axis)
            _, bottom = g.to_unit(x, y - half, trace.axis)
            bottom = np.where(np.isfinite(bottom), bottom, g.plot.bottom() + 1e4)
            ok = np.isfinite(top) & np.isfinite(y)
            if ok.any():
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(self._color(trace.color, 0.2))
                painter.drawPolygon(polygon(np.concatenate([px[ok], px[ok][::-1]]),
                                            np.clip(np.concatenate([top[ok], bottom[ok][::-1]]), -1e7, 1e7)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(self._pen(color, trace.line_width, trace.line if trace.line != "none" else "solid"))
        for lx, ly in self._segments(px, py, np.isfinite(px) & np.isfinite(py), True, False):
            painter.drawPolyline(polygon(lx, ly))

    # --- matrices ---------------------------------------------------------------------

    def _z_scale(self, trace: Trace, values: np.ndarray) -> Scale:
        good = values[np.isfinite(values) & ((values > 0) if trace.z_log else True)]
        low, high = (float(good.min()), float(good.max())) if good.size else (1.0, 10.0)
        axis = Axis(scale="log" if trace.z_log else "linear", min=trace.z_min, max=trace.z_max)
        return make_scale(axis, low, high, pad=False)

    def _image(self, painter, g, trace) -> None:
        m = self.source.matrix(trace)
        if m is None or not m.values.size:
            return
        scale = self._z_scale(trace, m.values)
        rows, cols = m.values.shape
        x0, y0 = g.to_unit(m.x0 - m.dx / 2, m.y0 - m.dy / 2, trace.axis)
        x1, y1 = g.to_unit(m.x0 + m.dx * (cols - 0.5), m.y0 + m.dy * (rows - 0.5), trace.axis)
        if trace.show_image and not (g.x.log or g.left.log) and np.isfinite([x0, x1, y0, y1]).all():
            values = m.values
            # Average blocks smaller than a pixel: fast, and without aliasing.
            fy = max(1, int(rows * self.pixel / max(abs(float(y1 - y0)), 1e-9)))
            fx = max(1, int(cols * self.pixel / max(abs(float(x1 - x0)), 1e-9)))
            if fx > 1 or fy > 1:
                r, c = rows // fy * fy, cols // fx * fx
                shrunk = values[:r, :c].reshape(r // fy, fy, c // fx, fx).mean(axis=(1, 3))
                x1, y1 = x0 + (x1 - x0) * c / cols, y0 + (y1 - y0) * r / rows
                values = shrunk
            f = scale.fraction(values)
            rgb = colors.colormap(trace.colormap)[np.nan_to_num(np.clip(f, 0, 1) * 255).astype(np.uint8)]
            rgba = np.dstack([rgb, np.where(np.isfinite(f), 255, 0).astype(np.uint8)])
            if y1 < y0:
                rgba = rgba[::-1]
            if x1 < x0:
                rgba = rgba[:, ::-1]
            rgba = np.ascontiguousarray(rgba)
            image = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.shape[1] * 4,
                           QImage.Format.Format_RGBA8888).copy()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawImage(QRectF(QPointF(min(x0, x1), min(y0, y1)), QPointF(max(x0, x1), max(y0, y1))), image)
        if trace.contours > 0 and min(rows, cols) >= 2:
            self._contours(painter, g, trace, m, scale)

    def _surface(self, painter, g) -> None:
        trace = g.panel.surface
        m = self.source.matrix(trace)
        if m is None or not m.values.size:
            return
        g.view = surface.View(g.panel.azimuth, g.panel.elevation, surface.area(g.plot, self._text("0").height), g.x, g.left,
                              self._z_scale(trace, m.values))
        names = [self._axis_label(g.panel, which) for which in ("x", "left")]
        surface.paint(self, painter, g.view, trace, m, (*names, m.z_label), self.graph.axis_width)

    def _contours(self, painter, g, trace, m, scale) -> None:
        import contourpy

        generator = contourpy.contour_generator(m.x, m.y, np.ma.masked_invalid(m.values))
        table = colors.colormap(trace.colormap)
        for f in np.linspace(0, 1, trace.contours + 2)[1:-1]:
            color = self._color("ink", 0.75) if trace.show_image else QColor(*table[int(f * 255)].tolist())
            painter.setPen(self._pen(color, trace.line_width * 0.7))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for line in generator.lines(float(scale.value(f))):
                px, py = g.to_unit(line[:, 0], line[:, 1], trace.axis)
                ok = np.isfinite(px) & np.isfinite(py)
                painter.drawPolyline(polygon(px[ok], py[ok]))

    def _colorbar(self, panel: Panel) -> Trace | None:
        images = [panel.surface] if panel.surface else panel.traces
        return next((t for t in images if t.kind == "image" and t.visible and t.colorbar
                     and self.source.matrix(t) is not None), None)

    def _colorbar_ticks(self, trace, height):
        m = self.source.matrix(trace)
        scale = self._z_scale(trace, m.values)
        return scale, *ticks(scale, int(height / (self.font * 3.2))), m.z_label

    def _colorbar_text_width(self, panel: Panel) -> float:
        _, major, _, power, label = self._colorbar_ticks(self._colorbar(panel), size(self.graph)[1] * 0.7)
        widest = max((self._text(t.label).width for t in major), default=0)
        return widest + (self._text(label).height + 3 * U if label else 0)

    def _paint_colorbar(self, painter, g, trace) -> None:
        plot = g.plot
        scale, major, _, power, label = self._colorbar_ticks(trace, plot.height())
        bar = QRectF(plot.right() + 8 * U, plot.top(), self.font * 1.3, plot.height())
        g.colorbar = bar
        table = np.ascontiguousarray(np.dstack([colors.colormap(trace.colormap)[::-1][:, None, :],
                                                np.full((256, 1, 1), 255, np.uint8)]))
        painter.drawImage(bar, QImage(table.data, 1, 256, 4, QImage.Format.Format_RGBA8888).copy())
        painter.setPen(self._pen(self._color("ink"), self.graph.axis_width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(bar)
        widest = 0.0
        for t in major:
            y = bar.bottom() - float(scale.fraction(t.value)) * bar.height()
            painter.drawLine(QLineF(bar.right() - 2.5 * U, y, bar.right(), y))
            block = self._text(t.label)
            widest = max(widest, block.width)
            block.draw(painter, bar.right() + 3 * U, y - block.height / 2)
        if power:
            block = self._text(f"×10^{{{power}}}".replace("-", "−"))
            block.draw(painter, bar.left(), bar.top() - block.height - U)
        if label:
            block = self._text(label)
            painter.save()
            painter.translate(bar.right() + 6 * U + widest + block.height, bar.center().y())
            painter.rotate(90)
            block.draw(painter, -block.width / 2, 0)
            painter.restore()

    # --- legend and annotations -------------------------------------------------------

    def _legend(self, painter, g) -> None:
        p = g.panel
        entries = [(t, self.source.label(t)) for t in p.traces if t.visible and t.in_legend and t.kind != "image"]
        entries = [(t, text) for t, text in entries if text.strip()]
        if p.legend == "none" or not entries or (p.legend == "auto" and len(entries) < 2):
            return
        blocks = [self._text(text, 0.95) for _, text in entries]
        sample, gap, margin = 20 * U, 5 * U, 5 * U
        w = sample + gap + max(b.width for b in blocks) + 2 * margin
        h = sum(b.height for b in blocks) + 2 * margin
        plot = g.plot
        inset = 4 * U
        spots = {"top-right": (plot.right() - w - inset, plot.top() + inset),
                 "top-left": (plot.left() + inset, plot.top() + inset),
                 "bottom-right": (plot.right() - w - inset, plot.bottom() - h - inset),
                 "bottom-left": (plot.left() + inset, plot.bottom() - h - inset)}
        if p.legend == "custom":
            x = plot.left() + p.legend_x * plot.width()
            y = plot.bottom() - p.legend_y * plot.height()
        else:
            x, y = spots.get(p.legend) or spots[self._emptiest(g, spots, w, h)]
        g.legend = QRectF(x, y, w, h)
        paper = QColor(colors.PAPER[self.dark])
        paper.setAlphaF(1.0 if p.legend_frame else 0.8)
        painter.setPen(self._pen(self._color("ink"), 0.6) if p.legend_frame else Qt.PenStyle.NoPen)
        painter.setBrush(paper)
        painter.drawRect(g.legend)
        top = y + margin
        for (trace, _), block in zip(entries, blocks):
            middle = top + block.line_height / 2
            left = x + margin
            color = self._color(trace.color)
            if trace.shape in ("bars", "box"):
                painter.setPen(Qt.PenStyle.NoPen if trace.shape == "bars" else self._pen(color, trace.line_width))
                painter.setBrush(self._color(trace.color, 0.75 if trace.shape == "bars" else 0.22))
                painter.drawRect(QRectF(left + sample * 0.25, middle - self.font * 0.3, sample * 0.5, self.font * 0.6))
            else:
                if trace.kind == "fit" and trace.band != "none":
                    painter.fillRect(QRectF(left, middle - self.font * 0.35, sample, self.font * 0.7),
                                     self._color(trace.color, 0.2))
                if trace.line != "none" or trace.kind in ("fit", "function"):
                    painter.setPen(self._pen(color, trace.line_width, trace.line if trace.line != "none" else "solid"))
                    painter.drawLine(QLineF(left, middle, left + sample, middle))
                if trace.marker != "none" and trace.kind in ("xy", "residuals"):
                    self._marker_style(painter, trace, color)
                    painter.translate(left + sample / 2, middle)
                    painter.drawPath(self.marker_path(trace.marker, self._marker_diameter(trace)))
                    painter.translate(-left - sample / 2, -middle)
            painter.setPen(self._color("ink"))
            block.draw(painter, left + sample + gap, top)
            top += block.height

    def _emptiest(self, g, spots, w, h) -> str:
        """The corner where the legend covers the fewest points."""
        counts = dict.fromkeys(spots, 0)
        for trace in g.panel.traces:
            if not trace.visible or trace.kind == "image":
                continue
            if trace.kind in ("fit", "function"):
                x = g.x.value(np.linspace(0, 1, 200))
                curve = self.source.curve(trace, x)
                if curve is None:
                    continue
                y = curve[0]
            else:
                s = self.source.series(trace)
                if s is None:
                    continue
                thin = slice(None, None, max(1, len(s.x) // 2000))
                x, y = s.x[thin], s.y[thin]
            px, py = g.to_unit(x, y, trace.axis if g.right else "left")
            for key, (a, b) in spots.items():
                counts[key] += np.count_nonzero((px > a) & (px < a + w) & (py > b) & (py < b + h)) / max(len(px), 1)
        return min(counts, key=counts.get)

    def _annotation(self, painter, g, note: Annotation) -> None:
        if not note.text:
            return
        block = self._text(note.text, (note.size / self.graph.font_size) if note.size else 1.0)
        if note.coords == "data":
            x, y = (float(v) for v in g.to_unit(note.x, note.y))
        else:
            x = g.plot.left() + note.x * g.plot.width()
            y = g.plot.bottom() - note.y * g.plot.height()
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        pad = 3 * U if note.frame else 0
        rect = QRectF(x, y, block.width + 2 * pad, block.height + 2 * pad)
        g.annotations[note.id] = rect
        color = self._color(note.color)
        if note.arrow:
            tip_x, tip_y = (float(v) for v in g.to_unit(note.arrow_x, note.arrow_y))
            if math.isfinite(tip_x) and math.isfinite(tip_y):
                self._arrow(painter, rect, QPointF(tip_x, tip_y), color)
        if note.frame:
            painter.setPen(self._pen(color, 0.6))
            painter.setBrush(QColor(colors.PAPER[self.dark]))
            painter.drawRect(rect)
        painter.setPen(color)
        block.draw(painter, x + pad, y + pad)

    def _arrow(self, painter, rect, tip, color) -> None:
        start = QPointF(min(max(tip.x(), rect.left()), rect.right()), min(max(tip.y(), rect.top()), rect.bottom()))
        line = QLineF(start, tip)
        if line.length() < 4 * U:
            return
        painter.setPen(self._pen(color, 0.8))
        painter.drawLine(line)
        angle = math.atan2(tip.y() - start.y(), tip.x() - start.x())
        head = [tip] + [QPointF(tip.x() - 5 * U * math.cos(angle + s), tip.y() - 5 * U * math.sin(angle + s))
                        for s in (0.38, -0.38)]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPolygon(QPolygonF(head))
