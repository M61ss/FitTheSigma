"""Columns on their way to a graph: which one is x, how they travel, and what dropping them does."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from PySide6.QtCore import QMimeData, QPoint, Qt, Signal
from PySide6.QtWidgets import QApplication, QHeaderView, QStyle, QTableView

from fitthesigma.core.model import Column, Graph, Panel, Table, Trace
from fitthesigma.i18n import tr
from fitthesigma.session import STYLES
from fitthesigma.ui.context import Context

MIME = "application/x-fitthesigma-columns"


def to_plot(table: Table, selected: Sequence[int], style: str = "points") -> list[str | None]:
    """Names of x and of every y: the first selected column against the others, the whole table if nothing useful is selected."""
    columns = table.columns
    sources = {c.uncertainty.column for c in columns}
    numeric = [i for i, c in enumerate(columns) if not c.is_text and c.id not in sources]
    chosen = [c for c in selected if not columns[c].is_text]
    # Names go along x if they were chosen, or if a single column of numbers stands beside them.
    words = [c for c in selected if columns[c].is_text] or ([0] if len(numeric) == 1 and columns[0].is_text else [])
    if words and numeric:
        chosen = [words[0], *(chosen or numeric)]
    elif style == "box":
        chosen = [None, *(chosen or numeric)] if numeric else []
    elif len(chosen) < 2:
        chosen = numeric[:1] + [c for c in chosen if c != numeric[0]] if chosen and numeric else numeric
    return [None if c is None else columns[c].name for c in chosen]


class ColumnHeader(QHeaderView):
    """Headings of a table. Those of selected columns can be dragged onto a graph."""

    dragged = Signal()
    pressed_again = Signal(int)  # a click, without dragging, on a column already selected

    def __init__(self, grid: QTableView):
        super().__init__(Qt.Orientation.Horizontal, grid)
        self.grid = grid
        self.setSectionsClickable(True)
        self.setHighlightSections(True)
        self._start: QPoint | None = None

    def _can_drag(self, position: QPoint) -> bool:
        section = self.logicalIndexAt(position)
        if section < 0 or not self.grid.selectionModel().isColumnSelected(section):
            return False
        grip = self.style().pixelMetric(QStyle.PixelMetric.PM_HeaderGripMargin, None, self)
        left = self.sectionViewportPosition(section)  # near the edges a drag changes the width
        return left + grip < position.x() < left + self.sectionSize(section) - grip

    def mousePressEvent(self, event):
        position = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton and not event.modifiers() and self._can_drag(position):
            self._start = position
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._start is None:
            super().mouseMoveEvent(event)
        elif (event.position().toPoint() - self._start).manhattanLength() >= QApplication.startDragDistance():
            self._start = None
            self.dragged.emit()

    def mouseReleaseEvent(self, event):
        if self._start is None:
            super().mouseReleaseEvent(event)
            return
        section, self._start = self.logicalIndexAt(self._start), None
        self.pressed_again.emit(section)


def pack(table: Table, columns: Sequence[Column]) -> QMimeData:
    mime = QMimeData()
    mime.setData(MIME, json.dumps({"table": table.id, "columns": [c.id for c in columns]}).encode())
    return mime


def unpack(ctx: Context, mime: QMimeData) -> tuple[Table, list[int]] | None:
    """The table and the positions of the columns. None if they come from another window of the app."""
    if not mime.hasFormat(MIME):
        return None
    try:
        data = json.loads(bytes(mime.data(MIME).data()))
        table, ids = ctx.project.get(data["table"]), list(data["columns"])
    except (ValueError, KeyError, TypeError):
        return None
    found = [i for i, c in enumerate(table.columns) if c.id in ids] if isinstance(table, Table) else []
    return (table, found) if found else None


def style_of(trace: Trace) -> str:
    """The style of ``Session.plot`` closest to the look of a trace."""
    if trace.shape in STYLES and trace.shape != "line":
        return trace.shape
    if trace.line == "none":
        return "points"
    return "line" if trace.marker == "none" else "both"


def drop(ctx: Context, graph: Graph, index: int, part: str, table: Table, selected: Sequence[int]) -> tuple[str, Callable]:
    """What dropping columns on a part of a graph does: in words, and the command.

    part  "x" is the strip of the horizontal axis, "right" the one beside the panel; all the rest adds curves
    """
    session, panel = ctx.session, graph.panels[index]
    if panel.surface:
        return tr("A surface takes the whole panel"), lambda: None
    if part == "x":
        name = table.columns[selected[0]].name
        return tr("Use {name} as x", name=name), lambda: session.against(graph.name, table.name, name, index)
    x, y = _curves(ctx, panel, table, selected)
    like = next((t for t in reversed(panel.traces) if t.kind == "xy"), None)
    settings = {"graph": graph.name, "panel": index} | ({"axis": "right"} if part == "right" else {})
    style = style_of(like) if like else "points"
    text = tr("Add with an axis on the right") if part == "right" else tr("Add to this graph")
    return text, lambda: session.plot(table.name, x, y, style, **settings)


def _curves(ctx: Context, panel: Panel, table: Table, selected: Sequence[int]) -> tuple[str | None, list[str]]:
    """x and y of the curves to add: against the x that the panel already has, if it makes sense."""
    drawn = [t for t in panel.traces if t.kind == "xy"]
    active = panel.traces[ctx.trace] if ctx.trace < len(panel.traces) else None
    same = [t for t in drawn if t.table == table.id]
    like = active if active in same else same[-1] if same else None
    numbers = [table.columns[i].name for i in selected if not table.columns[i].is_text]
    if like is not None:
        x = table.find(like.x) if like.x else None
        y = [n for n in numbers if x is None or n != x.name]
        if y:
            return x.name if x else None, y
    elif drawn and len(selected) == 1 and numbers:  # the same quantity in another table: V(t) beside V(t)
        other = ctx.project.get(drawn[-1].table)
        x = other.find(drawn[-1].x) if other else None
        if x and x.name != numbers[0] and any(c.name == x.name for c in table.columns):
            return x.name, numbers
    names = to_plot(table, selected)
    return (names[0], names[1:]) if len(names) > 1 else (None, names)
