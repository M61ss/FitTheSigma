"""The figure page on its desk of graph paper: zoom, pan, selection, fit range."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QButtonGroup, QHBoxLayout, QLabel, QMenu, QVBoxLayout, QWidget

from fitthesigma.core.model import Graph, Panel, Trace
from fitthesigma.core.numbers import format_number
from fitthesigma.i18n import tr
from fitthesigma.plotting import markup
from fitthesigma.plotting.figure import Figure, PanelGeometry, polygon, size
from fitthesigma.ui import columns, icons, theme
from fitthesigma.ui.context import Context
from fitthesigma.ui.cursors import Cursors, write
from fitthesigma.ui.widgets import button, label, popup, tool

MARGIN = 22


class FigureView(QWidget):
    """Shows one graph. The figure is cached as a pixmap, so hovering costs nothing."""

    hovered = Signal(str)
    edit_requested = Signal(str)  # section of the properties panel to show
    measured = Signal()  # the cursors moved

    def __init__(self, ctx: Context, graph_id: str):
        super().__init__()
        self.ctx, self.graph_id = ctx, graph_id
        self.mode = "pan"  # pan | zoom | range | exclude | cursors | profile
        self.cursors = Cursors(ctx.session.source)
        if self.graph:
            self.cursors.load(self.graph)
        self.profile: tuple[str, tuple[float, float], tuple[float, float]] | None = None  # panel id and ends, in data units
        self.profile_table = ""  # id of the table with the last profile, used again by the next
        self.geometry_list: list[PanelGeometry] = []
        self._cache: QPixmap | None = None
        self._drag: dict | None = None
        self._hover: tuple[QPointF, str] | None = None
        self._band: QRectF | None = None
        self._drop: tuple[QRectF, str] | None = None  # where the columns being dragged would go, and what they would do
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(220, 160)
        self.setAccessibleName(tr("Graph"))
        self._settle = QTimer(self, singleShot=True, interval=250)
        self._settle.timeout.connect(self.ctx.project.notify)  # refresh the number fields after a zoom

    @property
    def graph(self) -> Graph | None:
        item = self.ctx.project.get(self.graph_id)
        return item if isinstance(item, Graph) else None

    # geometry

    def _page(self) -> tuple[QRectF, float]:
        """Where the page lies on the widget, and pixels per figure unit."""
        w, h = size(self.graph)
        scale = min((self.width() - 2 * MARGIN) / w, (self.height() - 2 * MARGIN) / h)
        scale = max(min(scale, 0.2), 1e-3)  # do not blow small figures up beyond about 300%
        return QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2, w * scale, h * scale), scale

    def _to_units(self, position: QPointF) -> QPointF:
        page, scale = self._page()
        return QPointF((position.x() - page.left()) / scale, (position.y() - page.top()) / scale)

    def _to_widget(self, x: float, y: float) -> QPointF:
        page, scale = self._page()
        return QPointF(page.left() + x * scale, page.top() + y * scale)

    def _rect_to_widget(self, r: QRectF) -> QRectF:
        return QRectF(self._to_widget(r.left(), r.top()), self._to_widget(r.right(), r.bottom()))

    def _locate(self, unit: QPointF) -> tuple[int, PanelGeometry | None, str]:
        """Panel index, its geometry and the part hit: plot, x, left, right or empty."""
        for i, g in enumerate(self.geometry_list):
            if g.plot.contains(unit):
                return i, g, "plot"
        reach = 45 * 20.0
        for i, g in enumerate(self.geometry_list):
            p = g.plot
            if p.left() <= unit.x() <= p.right() and p.bottom() < unit.y() < p.bottom() + reach:
                return i, g, "x"
            if p.top() <= unit.y() <= p.bottom():
                if p.left() - reach < unit.x() < p.left():
                    return i, g, "left"
                if g.right and p.right() < unit.x() < p.right() + reach:
                    return i, g, "right"
        return -1, None, ""

    # painting

    def refresh(self) -> None:
        self._cache = None
        self.update()

    def resizeEvent(self, event):
        self.refresh()

    def _render(self) -> None:
        page, scale = self._page()
        ratio = self.devicePixelRatioF()
        self._cache = QPixmap(max(1, math.ceil(page.width() * ratio)), max(1, math.ceil(page.height() * ratio)))
        self._cache.setDevicePixelRatio(ratio)
        self._cache.fill(Qt.GlobalColor.transparent)  # the last row can be only partly covered by the figure
        painter = QPainter(self._cache)
        painter.scale(scale, scale)
        dark = theme.current.dark and self.ctx.settings["figure_follows_theme"]
        self.geometry_list = Figure(self.graph, self.ctx.session.source, dark).paint(painter, 1 / (scale * ratio))
        painter.end()

    def paintEvent(self, event):
        painter = QPainter(self)
        t = theme.current
        painter.fillRect(self.rect(), QColor(t.desk))
        painter.setPen(QPen(QColor(t.ruling), 1))
        painter.drawLines([QLineF(x + 0.5, 0, x + 0.5, self.height()) for x in range(0, self.width(), 12)]
                          + [QLineF(0, y + 0.5, self.width(), y + 0.5) for y in range(0, self.height(), 12)])
        if self.graph is None:
            return
        if self._cache is None:
            self._render()
        page, scale = self._page()
        painter.drawPixmap(page.topLeft(), self._cache)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_preview(painter)
        self._paint_range(painter)
        self._paint_profile(painter)
        self._paint_cursors(painter)
        accent = QColor(t.accent)
        if len(self.geometry_list) > 1 and 0 <= self.ctx.panel < len(self.geometry_list) and self._is_active():
            painter.setPen(QPen(accent, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self._rect_to_widget(self.geometry_list[self.ctx.panel].plot).adjusted(-2, -2, 2, 2))
        if self._band is not None:
            fill = QColor(accent)
            fill.setAlpha(40)
            painter.setPen(QPen(accent, 1))
            painter.setBrush(fill)
            painter.drawRect(self._band)
        if self._hover and not self._drag:
            painter.setPen(QPen(accent, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(self._hover[0], 6, 6)
        if self._drop:
            self._paint_drop(painter, *self._drop)

    def _paint_drop(self, painter, area: QRectF, text: str) -> None:
        accent = QColor(theme.current.accent)
        fill = QColor(accent)
        fill.setAlpha(45)
        painter.setPen(QPen(accent, 2))
        painter.setBrush(fill)
        painter.drawRoundedRect(area, 4, 4)
        painter.setFont(self.font())
        words = QRectF(painter.fontMetrics().boundingRect(text)).adjusted(-10, -5, 10, 5)
        words.moveCenter(area.center())
        words.moveLeft(min(max(words.left(), 4), max(self.width() - words.width() - 4, 4)))  # the strip of an axis is narrow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(words, 4, 4)
        painter.setPen(QColor(theme.current.accent_ink))
        painter.drawText(words, Qt.AlignmentFlag.AlignCenter, text)

    def _is_active(self) -> bool:
        return self.ctx.item_id == self.graph_id

    def _paint_preview(self, painter) -> None:
        """Dashed curve for the starting values being tried in the fit panel."""
        if self.ctx.preview is None or not self._is_active() or self.ctx.panel >= len(self.geometry_list):
            return
        g = self.geometry_list[self.ctx.panel]
        x = g.x.value(np.linspace(0, 1, 500))
        y = self.ctx.preview(x)
        if y is None:
            return
        px, py = g.to_unit(x, y)
        page, scale = self._page()
        painter.save()
        painter.setClipRect(self._rect_to_widget(g.plot))
        painter.setPen(QPen(QColor(theme.current.accent), 1.6, Qt.PenStyle.DashLine))
        ok = np.isfinite(px) & np.isfinite(py)
        painter.drawPolyline(polygon(page.left() + px[ok] * scale, np.clip(page.top() + py[ok] * scale, -1e6, 1e6)))
        painter.restore()

    def _range_edges(self) -> tuple[float, float, QRectF] | None:
        """Widget x of both ends of the chosen range, and the plot rectangle."""
        low, high = self.ctx.x_range
        if (low is None and high is None) or not self._is_active() or self.ctx.panel >= len(self.geometry_list):
            return None
        g = self.geometry_list[self.ctx.panel]
        if g.view:
            return None
        plot = self._rect_to_widget(g.plot)

        def at(value, default):
            f = float(g.x.fraction(value)) if value is not None else math.nan
            return plot.left() + min(max(f, 0.0), 1.0) * plot.width() if math.isfinite(f) else default

        return at(low, plot.left()), at(high, plot.right()), plot

    def _paint_range(self, painter) -> None:
        edges = self._range_edges()
        if edges is None:
            return
        a, b, plot = sorted(edges[:2]) + [edges[2]]
        shade = QColor(theme.current.desk)
        shade.setAlpha(150)
        painter.fillRect(QRectF(plot.left(), plot.top(), a - plot.left(), plot.height()), shade)
        painter.fillRect(QRectF(b, plot.top(), plot.right() - b, plot.height()), shade)
        painter.setPen(QPen(QColor(theme.current.accent), 1.5))
        for x in (a, b):
            painter.drawLine(QLineF(x, plot.top(), x, plot.bottom()))
            painter.fillRect(QRectF(x - 3, plot.center().y() - 11, 6, 22), QColor(theme.current.accent))

    def _paint_profile(self, painter) -> None:
        g = next((g for g in self.geometry_list if self.profile and g.panel.id == self.profile[0]), None)
        if g is None or self.mode != "profile":
            return
        a, b = (self._to_widget(*(float(v) for v in g.to_unit(*end))) for end in self.profile[1:])
        painter.save()
        painter.setClipRect(self._rect_to_widget(g.plot))
        for color, width in ((QColor(255, 255, 255, 200), 4.0), (QColor(theme.current.accent), 1.8)):
            painter.setPen(QPen(color, width))
            painter.drawLine(a, b)
        painter.setBrush(QColor(theme.current.accent))
        painter.setPen(QPen(QColor("white"), 1.2))
        painter.drawEllipse(a, 4, 4)
        painter.restore()

    def _cursor_points(self) -> dict[str, tuple[QPointF, QRectF]]:
        """Where the cursors are on the widget, with the rectangle of their panel."""
        out = {}
        for letter, spot in self.cursors.spots(self.graph).items() if self.cursors.marks else ():
            if spot.panel < len(self.geometry_list):
                g = self.geometry_list[spot.panel]
                x, y = (float(v) for v in g.to_unit(spot.x, spot.drawn, spot.trace.axis))
                if math.isfinite(x):
                    out[letter] = self._to_widget(x, y if math.isfinite(y) else g.plot.bottom() + 1e4), self._rect_to_widget(g.plot)
        return out

    def _paint_cursors(self, painter) -> None:
        accent = QColor(theme.current.accent)
        for letter, (point, plot) in self._cursor_points().items():
            if not plot.left() - 1 <= point.x() <= plot.right() + 1:
                continue
            active = letter == self.cursors.active and self.mode == "cursors"
            painter.setPen(QPen(accent, 1.2, Qt.PenStyle.SolidLine if active else Qt.PenStyle.DashLine))
            painter.drawLine(QLineF(point.x(), plot.top(), point.x(), plot.bottom()))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if plot.top() <= point.y() <= plot.bottom():
                painter.setPen(QPen(accent, 2))
                painter.drawEllipse(point, 5.5, 5.5)
            badge = QRectF(point.x() - 9, plot.top() - 17, 18, 17)
            painter.setPen(QPen(accent, 1.2))
            painter.setBrush(accent if active else QColor(theme.current.panel))
            painter.drawRoundedRect(badge, 3, 3)
            painter.setPen(QColor(theme.current.accent_ink) if active else accent)
            painter.setFont(self.font())
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, letter)

    def _cursor_at(self, position: QPointF) -> str | None:
        """The cursor whose line or letter is under the pointer."""
        near = {k: abs(position.x() - p.x()) for k, (p, plot) in self._cursor_points().items()
                if plot.top() - 17 <= position.y() <= plot.bottom()}
        best = min(near, key=near.get, default=None)
        return best if best and near[best] < 6 else None

    # finding things under the pointer

    def nearest(self, position: QPointF, reach: float = 12.0) -> tuple[int, int, int, QPointF, Trace] | None:
        """Closest data point: panel, trace, row, widget position and the trace itself."""
        unit = self._to_units(position)
        index, g, part = self._locate(unit)
        if part != "plot":
            return None
        _, scale = self._page()
        if g.view:  # the curves of a panel with a surface are not drawn
            return None
        best, best_distance = None, reach / scale
        for k, trace in enumerate(g.panel.traces):
            if not trace.visible or trace.kind not in ("xy", "residuals") or trace.shape == "box":
                continue
            s = self.ctx.session.source.series(trace)
            if s is None or not len(s.x):
                continue
            offset = 0
            x, y = s.x, s.y
            if s.increasing and len(x) > 5000:
                x0, x1 = sorted(float(g.to_data(QPointF(unit.x() + d, unit.y()))[0]) for d in (-best_distance, best_distance))
                offset, stop = int(np.searchsorted(x, x0)), int(np.searchsorted(x, x1, "right"))
                x, y = x[offset:stop], y[offset:stop]
                if not len(x):
                    continue
            px, py = g.to_unit(x, y, trace.axis)
            distance = np.hypot(px - unit.x(), py - unit.y())
            if not np.isfinite(distance).any():
                continue
            row = int(np.nanargmin(distance))
            if distance[row] < best_distance:
                best_distance = float(distance[row])
                best = (index, k, row + offset, self._to_widget(float(px[row]), float(py[row])), trace)
        return best

    def _curve_under(self, unit: QPointF, g: PanelGeometry) -> int | None:
        """Trace whose line passes under the pointer."""
        _, scale = self._page()
        if g.view:
            return next(k for k, t in enumerate(g.panel.traces) if t is g.panel.surface)
        for k in reversed(range(len(g.panel.traces))):
            trace = g.panel.traces[k]
            if not trace.visible or trace.kind == "image" or trace.shape == "box":
                continue
            x = np.array([g.to_data(QPointF(unit.x() + d / scale, 0))[0] for d in (-2, 0, 2)])
            if trace.kind in ("fit", "function"):
                curve = self.ctx.session.source.curve(trace, x)
                y = curve[0] if curve else None
            else:
                s = self.ctx.session.source.series(trace)
                y = np.interp(x, s.x, s.y) if s is not None and s.increasing and len(s.x) > 1 and trace.line != "none" else None
            if y is None:
                continue
            _, py = g.to_unit(x, y, trace.axis)
            if np.isfinite(py).any() and np.nanmin(np.abs(py - unit.y())) < 6 / scale:
                return k
        return None

    # mouse

    def mousePressEvent(self, event):
        if self.graph is None or event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            return
        position = event.position()
        unit = self._to_units(position)
        index, g, part = self._locate(unit)
        held = self._cursor_at(position) if event.button() == Qt.MouseButton.LeftButton and self.mode != "exclude" else None
        if held:
            self.ctx.select(item=self.graph_id)
            self.cursors.active = held
            self._drag = {"start": position, "part": "", "kind": "cursor", "moved": False, "panel": 0, "geometry": None}
            self.measured.emit()
            return
        if g is None:
            return
        self.ctx.select(item=self.graph_id, panel=index)
        self._drag = {"start": position, "panel": index, "part": part, "geometry": g, "moved": False, "kind": "pan"}
        if event.button() == Qt.MouseButton.MiddleButton:
            return
        for k, note in enumerate(g.panel.annotations):
            if note.id in g.annotations and g.annotations[note.id].contains(unit):
                self._drag |= {"kind": "note", "index": k, "origin": (note.x, note.y), "coords": note.coords}
                return
        if g.legend and g.legend.contains(unit):
            self._drag |= {"kind": "legend", "corner": g.legend.topLeft()}
            return
        if g.view:
            self._drag |= {"kind": "turn", "origin": (g.panel.azimuth, g.panel.elevation)}
            return
        edges = self._range_edges()
        if edges and part == "plot":
            for side, x in enumerate(edges[:2]):
                if abs(position.x() - x) < 7:
                    self._drag |= {"kind": "edge", "side": side}
                    return
        if part == "plot":
            if self.mode == "zoom" or (self.mode == "pan" and event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self._drag["kind"] = "zoom"
            elif self.mode in ("range", "exclude"):
                self._drag["kind"] = self.mode
            elif self.mode == "profile" and self._matrix_of(g):
                self._drag["kind"] = "profile"
            elif self.mode == "cursors" and self._place_cursor(position, g):
                self._drag["kind"] = "cursor"

    def mouseMoveEvent(self, event):
        if self.graph is None:
            return
        position = event.position()
        if self._drag is None:
            self._hover_at(position)
            return
        d = self._drag
        if not d["moved"] and (position - d["start"]).manhattanLength() < 4:
            return
        d["moved"] = True
        if d["kind"] == "cursor":
            self._drag_cursor(position)
            return
        g: PanelGeometry = d["geometry"]
        plot = self._rect_to_widget(g.plot)
        shift = position - d["start"]
        fx, fy = shift.x() / plot.width(), -shift.y() / plot.height()
        if d["kind"] == "pan":
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            move_x = fx if d["part"] in ("plot", "x") else 0.0
            move_y = fy if d["part"] != "x" else 0.0
            self._set_view(d["panel"], g, (-move_x, 1 - move_x), (-move_y, 1 - move_y), d["part"])
        elif d["kind"] == "turn":
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            azimuth, elevation = d["origin"]  # the side of the plot is worth half a turn; never from below
            turn = azimuth - 180 * shift.x() / plot.width(), min(max(elevation + 180 * shift.y() / plot.height(), 0.0), 90.0)
            self.ctx.session.view(self.graph.name, d["panel"], turn=turn)
            self.refresh()
        elif d["kind"] == "zoom":
            self._band = QRectF(d["start"], position).normalized().intersected(plot)
            self.update()
        elif d["kind"] == "profile":
            ends = []
            for p in (d["start"], position):
                inside = QPointF(min(max(p.x(), plot.left()), plot.right()), min(max(p.y(), plot.top()), plot.bottom()))
                ends.append(g.to_data(self._to_units(inside)))
            self.profile = g.panel.id, *ends
            self.update()
        elif d["kind"] == "range":
            a, b = (min(max((p.x() - plot.left()) / plot.width(), 0), 1) for p in (d["start"], position))
            self.ctx.set_range(*sorted((float(g.x.value(a)), float(g.x.value(b)))))
        elif d["kind"] == "edge":
            value = float(g.x.value(min(max((position.x() - plot.left()) / plot.width(), 0), 1)))
            low, high = self.ctx.x_range
            low, high = (value, high) if d["side"] == 0 else (low, value)
            if low is None or high is None or low < high:
                self.ctx.set_range(low, high)
        elif d["kind"] == "legend":
            _, scale = self._page()
            corner = d["corner"]
            p = g.panel
            p.legend = "custom"
            p.legend_x = (corner.x() + shift.x() / scale - g.plot.left()) / g.plot.width()
            p.legend_y = (g.plot.bottom() - corner.y() - shift.y() / scale) / g.plot.height()
            self.refresh()
        elif d["kind"] == "note":
            note = g.panel.annotations[d["index"]]
            if d["coords"] == "panel":
                note.x, note.y = d["origin"][0] + fx, d["origin"][1] + fy
            else:
                px, py = g.to_unit(*d["origin"])
                _, scale = self._page()
                note.x, note.y = g.to_data(QPointF(float(px) + shift.x() / scale, float(py) + shift.y() / scale))
            self.refresh()

    def mouseReleaseEvent(self, event):
        d, self._drag = self._drag, None
        self.unsetCursor()
        self._update_cursor()
        if d is None or self.graph is None:
            return
        if d["kind"] == "cursor":
            self.update()
            return
        name, panel, g = self.graph.name, d["panel"], d["geometry"]
        session = self.ctx.session
        if not d["moved"]:
            if d["kind"] == "exclude":
                self._toggle_point(event.position())
            elif d["part"] == "plot":
                hit = self.nearest(event.position())
                trace = hit[1] if hit else self._curve_under(self._to_units(event.position()), g)
                if trace is not None:
                    self.ctx.select(trace=trace)
                if d["kind"] == "range":
                    self.ctx.set_range(None, None)
            self.update()
            return
        if d["kind"] == "zoom" and self._band is not None:
            band, self._band = self._band, None
            plot = self._rect_to_widget(g.plot)
            if band.width() > 5 and band.height() > 5:
                self._set_view(panel, g, ((band.left() - plot.left()) / plot.width(), (band.right() - plot.left()) / plot.width()),
                               ((plot.bottom() - band.bottom()) / plot.height(), (plot.bottom() - band.top()) / plot.height()),
                               "plot")
            self.update()
        elif d["kind"] == "profile":
            self._make_profile(g)
        elif d["kind"] == "legend":
            x, y = g.panel.legend_x, g.panel.legend_y
            self.ctx.do(session.panel, name, panel, legend="custom", legend_x=round(x, 4), legend_y=round(y, 4))
        elif d["kind"] == "note":
            note = g.panel.annotations[d["index"]]
            x, y = note.x, note.y
            note.x, note.y = d["origin"]  # so that undo returns here
            self.ctx.do(session.edit_annotation, name, d["index"], panel, x=x, y=y)
        elif d["kind"] in ("pan", "turn"):
            self._settle.start()

    # columns dragged from a table

    def _drop_at(self, position: QPointF) -> tuple[int, str, QRectF] | None:
        """Panel, part and area of the widget where columns would be dropped."""
        unit = self._to_units(position)
        index, g, part = self._locate(unit)
        if g is None:  # a panel without a right axis still has room for one
            index, g = next(((i, g) for i, g in enumerate(self.geometry_list) if g.plot.top() <= unit.y() <= g.plot.bottom()
                             and g.plot.right() < unit.x() < g.plot.right() + 900), (-1, None))
            part = "right"
        if g is None:
            return None
        plot = self._rect_to_widget(g.plot)
        if part == "x":
            return index, part, QRectF(plot.left(), plot.bottom() + 2, plot.width(), 34)
        if part == "right":
            return index, part, QRectF(plot.right() + 2, plot.top(), 34, plot.height())
        return index, "plot", plot

    def _dropping(self, event) -> tuple[str, object, int, QRectF] | None:
        carried = columns.unpack(self.ctx, event.mimeData())
        place = self._drop_at(event.position()) if carried and self.graph else None
        if place is None:
            return None
        index, part, area = place
        return *columns.drop(self.ctx, self.graph, index, part, *carried), index, area

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(columns.MIME):
            event.acceptProposedAction()
        else:
            event.ignore()  # files go to the window

    def dragMoveEvent(self, event):
        found = self._dropping(event)
        self._drop = (found[3], found[0]) if found else None
        event.setAccepted(found is not None)
        self.update()

    def dragLeaveEvent(self, event):
        self._drop = None
        self.update()

    def dropEvent(self, event):
        found, self._drop = self._dropping(event), None
        self.update()
        if found is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self.ctx.select(item=self.graph_id, panel=found[2])
        self.ctx.do(found[1])

    # cursors and profiles

    def _place_cursor(self, position: QPointF, g: PanelGeometry) -> bool:
        """Put the next cursor on the curve that was clicked, or move the closest one there."""
        points = self._cursor_points()
        letter = next((k for k in ("A", "B") if k not in points), None) or min(
            points, key=lambda k: abs(points[k][0].x() - position.x()))
        unit = self._to_units(position)
        hit = self.nearest(position, 8)
        under = self._curve_under(unit, g) if hit is None else None
        if hit is None and under is None:
            hit = self.nearest(position, 40)
        x = g.to_data(unit)[0]
        if hit:
            done = self.cursors.attach(letter, hit[4], x, hit[2])
        else:  # beside every curve: the one selected, or the first that can take it
            traces = g.panel.traces
            order = [under, self.ctx.trace, *range(len(traces))]
            done = any(self.cursors.attach(letter, traces[k], x) for k in order
                       if k is not None and k < len(traces) and traces[k].visible)
        if not done:
            self.ctx.message.emit(tr("Cursors need a curve or points to stand on"), "error")
            return False
        self._cursors_moved()
        return True

    def _drag_cursor(self, position: QPointF) -> None:
        spot = self.cursors.spot(self.cursors.active, self.graph)
        if spot is None or spot.panel >= len(self.geometry_list):
            return
        g = self.geometry_list[spot.panel]
        unit = self._to_units(position)
        x = float(g.x.value(min(max((unit.x() - g.plot.left()) / g.plot.width(), 0.0), 1.0)))
        s = self.ctx.session.source.series(spot.trace) if spot.row >= 0 else None
        row = -1
        if s is not None and not s.increasing:  # a loop or a cloud: the closest point, not the closest x
            px, py = g.to_unit(s.x, s.y, spot.trace.axis)
            away = np.hypot(px - unit.x(), py - unit.y())
            row = int(np.nanargmin(away)) if np.isfinite(away).any() else -1
        self.cursors.attach(self.cursors.active, spot.trace, x, row)
        self._cursors_moved()

    def _cursors_moved(self) -> None:
        """Keep the new places with the graph, then tell who shows the numbers."""
        graph, session = self.graph, self.ctx.session
        for letter in ("A", "B"):
            mark = self.cursors.marks.get(letter)
            found = next(((p, t) for p, panel in enumerate(graph.panels) for t, trace in enumerate(panel.traces)
                          if mark and trace.id == mark.trace), None)
            if found:
                session.cursor(graph.name, letter, found[1], mark.x, mark.row, found[0])
            elif any(c.letter == letter for c in graph.cursors):
                session.cursor(graph.name, letter, None)
        self.measured.emit()
        self.update()

    def clear_cursors(self) -> None:
        self.cursors.clear()
        self._cursors_moved()

    def cursor_range(self) -> tuple[float, float] | None:
        """x of both cursors, if they can limit a fit."""
        spots = self.cursors.spots(self.graph) if self.graph else {}
        if len(spots) < 2 or any(s.panel >= len(self.geometry_list) or self.geometry_list[s.panel].x.kind == "name"
                                 for s in spots.values()):
            return None
        low, high = sorted(s.x for s in spots.values())
        return (low, high) if high > low else None

    def _matrix_of(self, g: PanelGeometry):
        trace = next((t for t in reversed(g.panel.traces) if t.kind == "image" and t.visible), None)
        return self.ctx.session.source.matrix(trace) if trace else None

    def _make_profile(self, g: PanelGeometry) -> None:
        """The values along the line just drawn. The next line changes the same table and graph."""
        matrix, project = self._matrix_of(g), self.ctx.project
        if matrix is None or self.profile is None:
            return
        old = project.get(self.profile_table)
        ends = [tuple(float(f"{v:.6g}") for v in end) for end in self.profile[1:]]
        with self.ctx.session.group("Extract profile"):
            name = self.ctx.do(self.ctx.session.line_profile, matrix.name, *ends, **({"replace": old.name} if old else {}))
            if name is None:
                return
            table = project.by_name("tables", name)
            self.profile_table = table.id
            graph = next((h for h in project.graphs for _, t in h.traces() if t.table == table.id), None)
            if graph is None:
                graph = project.by_name("graphs", self.ctx.session.plot(name, *self._profile_axes(table), "line"))
        self.ctx.open_item.emit(graph.id)

    @staticmethod
    def _profile_axes(table) -> tuple[str, str]:
        """Against the distance if there is one, else against the axis that changes more."""
        x = table.columns[0]
        if len(table.columns) == 3 and np.ptp(x.values) < 1e-9 * max(float(np.abs(x.values).max()), 1e-300):
            x = table.columns[1]
        return x.name, table.columns[-1].name

    def _toggle_point(self, position) -> None:
        hit = self.nearest(position, 16)
        if hit is None or hit[4].kind != "xy":
            return
        table = self.ctx.project.get(hit[4].table)
        self.ctx.do(self.ctx.session.exclude, table.name, [hit[2]], excluded=hit[2] not in table.excluded)

    def mouseDoubleClickEvent(self, event):
        if self.graph is None:
            return
        unit = self._to_units(event.position())
        index, g, part = self._locate(unit)
        if g is None:
            self.edit_requested.emit("figure")
            return
        for k, note in enumerate(g.panel.annotations):
            if note.id in g.annotations and g.annotations[note.id].contains(unit):
                self.edit_annotation(index, k)
                return
        if part == "plot":
            if g.legend and g.legend.contains(unit):
                self.edit_requested.emit("traces")
            else:
                self.autoscale(index)
        else:
            self.edit_requested.emit(part)

    def wheelEvent(self, event):
        if self.graph is None:
            return
        steps = event.angleDelta().y() / 120 or event.angleDelta().x() / 120
        index, g, part = self._locate(self._to_units(event.position()))
        if g is None or not steps or g.view:
            return
        factor = 0.85**steps
        plot = self._rect_to_widget(g.plot)
        fx = (event.position().x() - plot.left()) / plot.width()
        fy = (plot.bottom() - event.position().y()) / plot.height()
        only_x = part == "x" or event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        only_y = part in ("left", "right") or event.modifiers() & Qt.KeyboardModifier.ControlModifier
        x = (0.0, 1.0) if only_y else (fx - fx * factor, fx + (1 - fx) * factor)
        y = (0.0, 1.0) if only_x else (fy - fy * factor, fy + (1 - fy) * factor)
        self._set_view(index, g, x, y, "x" if only_x else part if part in ("left", "right") else "left" if only_y else "plot")
        self._settle.start()

    def _set_view(self, index: int, g: PanelGeometry, x: tuple, y: tuple, part: str) -> None:
        """Show the given fractions of the axes. They refer to the scales in ``g``."""
        def limits(scale, fractions):
            a, b = sorted(float(scale.value(f)) for f in fractions)
            if not (math.isfinite(a) and math.isfinite(b)) or b - a < 1e-13 * max(abs(a), abs(b)) or (scale.log and a <= 0):
                return None
            return a, b

        graph = self.graph
        views = {}
        if part in ("plot", "x"):
            owner = next(i for i, p in enumerate(graph.panels) if p.id == g.x_owner.id)
            if value := limits(g.x, x):
                self.ctx.session.view(graph.name, owner, x=value)
        if part in ("plot", "left") and (value := limits(g.left, y)):
            views["left"] = value
        if part in ("plot", "right") and g.right and (value := limits(g.right, y)):
            views["right"] = value
        self.ctx.session.view(graph.name, index, **views)
        self.refresh()

    def autoscale(self, index: int | None = None) -> None:
        """Back to automatic ranges, for one panel or for all."""
        graph = self.graph
        if graph is None:
            return
        automatic = (None, None)
        chosen = range(len(graph.panels)) if index is None else [index]
        for i in chosen:
            turn = (Panel.azimuth, Panel.elevation) if graph.panels[i].surface else None
            self.ctx.session.view(graph.name, i, automatic, automatic, automatic, turn)
            if i < len(self.geometry_list):
                owner = next(k for k, p in enumerate(graph.panels) if p.id == self.geometry_list[i].x_owner.id)
                self.ctx.session.view(graph.name, owner, x=automatic)
        self.refresh()
        self._settle.start()

    # hover, keys, menu

    def _hover_at(self, position: QPointF) -> None:
        unit = self._to_units(position)
        _, g, part = self._locate(unit)
        before = self._hover
        self._hover = None
        if part == "plot":
            hit = self.nearest(position)
            box = self._box_under(unit, g) if hit is None and not g.view else None
            if g.view:
                text = self._on_surface(unit, g)
            elif box:
                text = box
            elif hit:
                trace, row = hit[4], hit[2]
                s = self.ctx.session.source.series(trace)
                y = (float(s.y[row]) - trace.offset) / trace.factor  # the value measured, wherever it is drawn
                sx = f" ± {format_number(float(s.sx[row]), 2)}" if s.sx is not None else ""
                sy = f" ± {format_number(float(s.sy[row]) / abs(trace.factor), 2)}" if s.sy is not None else ""
                scale = g.right if trace.axis == "right" and g.right else g.left
                text = tr("{name}, row {row}:  x = {x}   y = {y}", name=markup.plain(self.ctx.session.source.label(trace)),
                          row=row + 1, x=write(float(s.x[row]), g.x) + sx, y=write(y, scale) + sy)
                self._hover = (hit[3], text)
            else:
                x, y = g.to_data(unit)
                text = f"x = {write(x, g.x, 6)}   y = {write(y, g.left, 6)}"
                if matrix := self._matrix_of(g):
                    row, column = round((y - matrix.y0) / matrix.dy), round((x - matrix.x0) / matrix.dx)
                    if 0 <= row < matrix.values.shape[0] and 0 <= column < matrix.values.shape[1]:
                        text += f"   z = {format_number(float(matrix.values[row, column]), 6)}"
            self.hovered.emit(text)
        else:
            self.hovered.emit("")
        if before != self._hover:
            self.update()
        self._update_cursor(position)

    def _on_surface(self, unit: QPointF, g: PanelGeometry) -> str:
        _, scale = self._page()
        found = g.view.nearest(unit, 10 / scale)
        if found is None:
            return tr("Drag to turn the surface")
        return "   ".join(f"{name} = {format_number(v, 6)}" for name, v in zip("xyz", found))

    def _box_under(self, unit: QPointF, g: PanelGeometry) -> str:
        """The numbers of the box under the pointer."""
        source = self.ctx.session.source
        for trace in g.panel.traces:
            if not trace.visible or trace.kind != "xy" or trace.shape != "box":
                continue
            x, y = g.to_data(unit, trace.axis)
            s = source.series(trace)
            boxes = source.boxes(trace)
            half = ((s.width if s and s.width else Figure.bar_width(np.array([b.x for b in boxes])) * 0.6) / 2) if boxes else 0
            box = next((b for b in boxes if abs(b.x - x) <= half and b.low <= y <= b.high), None)
            if box:
                def number(v, trace=trace):
                    return format_number((v - trace.offset) / trace.factor, 6)

                return tr("{name}: median {median}, half of the values from {q1} to {q3}, {n} points",
                          name=write(box.x, g.x), median=number(box.median), q1=number(box.q1), q3=number(box.q3), n=box.count)
        return ""

    def _update_cursor(self, position: QPointF | None = None) -> None:
        edges = self._range_edges()
        if position is not None and edges and any(abs(position.x() - x) < 7 for x in edges[:2]):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif position is not None and self.mode != "exclude" and self._cursor_at(position):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif self.mode in ("zoom", "range", "cursors", "profile"):
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.mode == "exclude":
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.unsetCursor()

    def leaveEvent(self, event):
        self._hover = None
        self.hovered.emit("")
        self.update()

    def focusInEvent(self, event):
        self.ctx.select(item=self.graph_id)
        super().focusInEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self._band = self._drag = self.profile = None
            if self.mode == "cursors" and self.cursors.marks:
                self.clear_cursors()
            else:
                self.ctx.set_range(None, None)
            self.update()
        elif self.mode == "cursors" and self.cursors.marks and self._cursor_key(key, event.modifiers()):
            self._cursors_moved()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Plus, Qt.Key.Key_Minus,
                     Qt.Key.Key_Equal) and self.ctx.panel < len(self.geometry_list):
            g = self.geometry_list[self.ctx.panel]
            if g.view:
                turn = {Qt.Key.Key_Left: (-5, 0), Qt.Key.Key_Right: (5, 0), Qt.Key.Key_Up: (0, 5), Qt.Key.Key_Down: (0, -5)}.get(key, (0, 0))
                self.ctx.session.view(self.graph.name, self.ctx.panel, turn=(g.panel.azimuth + turn[0], g.panel.elevation + turn[1]))
                self.refresh()
                self._settle.start()
                return
            dx = {Qt.Key.Key_Left: -0.1, Qt.Key.Key_Right: 0.1}.get(key, 0)
            dy = {Qt.Key.Key_Down: -0.1, Qt.Key.Key_Up: 0.1}.get(key, 0)
            grow = {Qt.Key.Key_Minus: 0.1, Qt.Key.Key_Plus: -0.08, Qt.Key.Key_Equal: -0.08}.get(key, 0)
            self._set_view(self.ctx.panel, g, (dx - grow, 1 + dx + grow), (dy - grow, 1 + dy + grow), "plot")
            self._settle.start()
        elif key in (Qt.Key.Key_0, Qt.Key.Key_Home):
            self.autoscale()
        else:
            super().keyPressEvent(event)

    def _cursor_key(self, key, modifiers) -> bool:
        """Arrows move the active cursor, the letters A and B choose it."""
        step = 10 if modifiers & Qt.KeyboardModifier.ShiftModifier else 1
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            spot = self.cursors.spot(self.cursors.active, self.graph)
            g = self.geometry_list[spot.panel] if spot and spot.panel < len(self.geometry_list) else None
            self.cursors.step(self.graph, step if key == Qt.Key.Key_Right else -step, (g.x.high - g.x.low) / 200 if g else 0.0)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.cursors.other_trace(self.graph, -1 if key == Qt.Key.Key_Up else 1)
        elif key in (Qt.Key.Key_A, Qt.Key.Key_B) and (letter := chr(int(key))) in self.cursors.marks:
            self.cursors.active = letter
        else:
            return False
        return True

    def contextMenuEvent(self, event):
        graph = self.graph
        if graph is None:
            return
        position = QPointF(event.pos())
        unit = self._to_units(position)
        index, g, part = self._locate(unit)
        menu = QMenu(self)
        session = self.ctx.session
        if g is not None:
            self.ctx.select(item=self.graph_id, panel=index)
            for k, note in enumerate(g.panel.annotations):
                if note.id in g.annotations and g.annotations[note.id].contains(unit):
                    menu.addAction(tr("Edit text…"), lambda k=k: self.edit_annotation(index, k))
                    menu.addAction(icons.icon("delete"), tr("Delete text"),
                                   lambda k=k: self.ctx.do(session.remove_annotation, graph.name, k, index))
                    menu.addSeparator()
            hit = self.nearest(position) if part == "plot" else None
            if hit and hit[4].kind == "xy":
                table = self.ctx.project.get(hit[4].table)
                out = hit[2] in table.excluded
                menu.addAction(icons.icon("exclude"), tr("Include this point again") if out else tr("Exclude this point"),
                               lambda: self._toggle_point(position))
                menu.addSeparator()
            menu.addAction(icons.icon("autoscale"), tr("Show all data"), lambda: self.autoscale(index))
            if part == "plot":
                x, y = (unit.x() - g.plot.left()) / g.plot.width(), (g.plot.bottom() - unit.y()) / g.plot.height()
                menu.addAction(icons.icon("text"), tr("Add text here…"), lambda: self.add_text(index, x, y))
        menu.addSeparator()
        menu.addAction(tr("Copy as picture"), self.copy_picture)
        popup(menu, event.globalPos())

    def copy_picture(self) -> None:
        from fitthesigma.plotting.export import render

        image = self.ctx.do(render, self.graph, self.ctx.session.source, 300)
        if image is not None:
            QApplication.clipboard().setImage(image)
            self.ctx.message.emit(tr("Figure copied. Paste it in your document."), "info")

    def add_text(self, panel: int, x: float = 0.05, y: float = 0.95) -> None:
        from fitthesigma.ui.dialogs import ask_markup

        text = ask_markup(self, tr("Add text"))
        if text:
            self.ctx.do(self.ctx.session.annotate, self.graph.name, text, round(x, 4), round(y, 4), panel)

    def edit_annotation(self, panel: int, index: int) -> None:
        from fitthesigma.ui.dialogs import ask_markup

        note = self.graph.panels[panel].annotations[index]
        text = ask_markup(self, tr("Edit text"), note.text)
        if text is not None and text != note.text:
            if text.strip():
                self.ctx.do(self.ctx.session.edit_annotation, self.graph.name, index, panel, text=text)
            else:
                self.ctx.do(self.ctx.session.remove_annotation, self.graph.name, index, panel)


class GraphEditor(QWidget):
    """The view with its tools and the coordinate readout."""

    def __init__(self, ctx: Context, graph_id: str):
        super().__init__()
        self.ctx, self.item_id = ctx, graph_id
        self.view = FigureView(ctx, graph_id)
        self.readout = QLabel()
        self.readout.setProperty("role", "muted")
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 4, 8, 4)
        bar.setSpacing(2)
        group = QButtonGroup(self)
        self.modes = {}
        for mode, icon, tip in (("pan", "pan", "Move: drag to pan, wheel to zoom, Shift+drag to zoom on an area"),
                                ("zoom", "zoom", "Zoom on an area"),
                                ("range", "range", "Choose the range of x used by fits and analysis"),
                                ("exclude", "exclude", "Click points to leave them out of fits"),
                                ("cursors", "cursors", "Cursors: click two points of a curve to measure between them"),
                                ("profile", "profile", "Profile: drag a line on an image to see the values along it")):
            b = tool(icon, tr(tip), lambda m=mode: self.set_mode(m), checkable=True)
            group.addButton(b)
            bar.addWidget(b)
            self.modes[mode] = b
        self.modes["pan"].setChecked(True)
        bar.addSpacing(8)
        bar.addWidget(tool("autoscale", tr("Show all data (double-click)"), self.view.autoscale))
        bar.addWidget(tool("text", tr("Add text"), lambda: self.view.add_text(ctx.panel)))
        bar.addStretch()
        bar.addWidget(self.readout)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        self.measures = QWidget()
        self.measures.setObjectName("side")
        row = QHBoxLayout(self.measures)
        row.setContentsMargins(12, 5, 8, 5)
        self.report = label()
        self.report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.report, 1)
        self.use_range = button(tr("Use as range"), lambda: ctx.set_range(*self.view.cursor_range()),
                                tip=tr("Fits and analysis use only the data between the cursors"))
        row.addWidget(self.use_range)
        self.copy_report = button(tr("Copy"), self._copy_report)
        row.addWidget(self.copy_report)
        row.addWidget(tool("close", tr("Remove the cursors"), self._close_cursors))
        self.measures.hide()
        layout.addWidget(self.measures)
        layout.addWidget(self.view, 1)
        self.setFocusProxy(self.view)
        self.view.hovered.connect(self.readout.setText)
        self.view.measured.connect(self._show_measures)
        self._offer_profile()
        for signal in (ctx.selection, ctx.range_changed, ctx.preview_changed):
            signal.connect(self.view.update)
        self._first = QTimer(self, singleShot=True, interval=0)  # cursors saved with the project: once the graph has a size
        self._first.timeout.connect(self.refresh)
        if self.view.cursors.marks:
            self._first.start()

    def set_mode(self, mode: str) -> None:
        self.view.mode = mode
        self.modes[mode].setChecked(True)
        self.view._update_cursor()
        self._show_measures()
        self.view.update()

    def _offer_profile(self) -> None:
        """Only images have profiles."""
        graph = self.view.graph
        self.modes["profile"].setVisible(bool(graph) and any(t.kind == "image" and not p.surface for p, t in graph.traces()))

    def _show_measures(self) -> None:
        view = self.view
        lines = view.cursors.report(view.graph, view.geometry_list) if view.graph and view.cursors.marks else []
        self.measures.setVisible(bool(lines) or view.mode == "cursors")
        self.report.setText("\n".join(lines) or tr("Click on a curve to put cursor A, then click again for cursor B. Drag them, or "
                                                   "move them with the arrow keys."))
        # Room for three lines from the start: the graph must not jump under the mouse.
        self.report.setMinimumHeight(max(self.report.heightForWidth(max(self.report.width(), 200)),
                                         3 * self.report.fontMetrics().lineSpacing()))
        self.use_range.setEnabled(view.cursor_range() is not None)
        self.copy_report.setEnabled(bool(lines))

    def _copy_report(self) -> None:
        QApplication.clipboard().setText(self.report.text())
        self.ctx.message.emit(tr("Results copied"), "info")

    def _close_cursors(self) -> None:
        self.view.clear_cursors()
        if self.view.mode == "cursors":
            self.set_mode("pan")

    def refresh(self) -> None:
        self.view.refresh()
        self._offer_profile()
        shown = bool(self.view.cursors.marks)
        if self.view.graph:
            self.view.cursors.load(self.view.graph)
        if self.view.cursors.marks or shown:
            self.view.repaint()  # so that the geometry is that of the new data
            self._show_measures()

    def publish_selection(self) -> None:
        self.ctx.select(item=self.item_id)
