"""The spreadsheet view of a table."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QEvent, QItemSelectionModel, Qt
from PySide6.QtGui import QColor, QDrag, QFont, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from fitthesigma.core import times
from fitthesigma.core.model import Column, Table
from fitthesigma.core.numbers import format_number
from fitthesigma.i18n import tr
from fitthesigma.ui import columns, icons, theme
from fitthesigma.ui.context import Context
from fitthesigma.ui.widgets import plain_tip, popup, tool

SPARE_ROWS, SPARE_COLUMNS = 40, 2


def cell_text(column: Column, row: int, full: bool = False) -> str:
    if row >= len(column.values):
        return ""
    value = column.values[row]
    if column.is_text:
        return str(value)
    if np.isnan(value):
        return ""
    if column.display != "number":
        return times.write(float(value), column.display, column.decimals if column.decimals >= 0 and not full else None)
    if full:
        return repr(float(value)).removesuffix(".0")
    return f"{value:.{column.decimals}f}" if column.decimals >= 0 else f"{value:.8g}"


def uncertainty_text(table: Table, column: Column) -> str:
    u = column.uncertainty
    if u.kind == "constant":
        return f"± {u.value:g}"
    if u.kind == "percent":
        return f"± {u.value:g}%"
    if u.kind == "column":
        source = table.find(u.column)
        return f"± {source.name}" if source else ""
    return "± " + tr("calculated") if u.kind == "auto" else ""


class TableModel(QAbstractTableModel):
    def __init__(self, ctx: Context, table_id: str):
        super().__init__()
        self.ctx, self.table_id = ctx, table_id
        self._table = ctx.project.get(table_id) or Table("")
        self._excluded = set(self._table.excluded)

    @property
    def table(self) -> Table:
        return self._table

    def refresh(self) -> None:
        self.layoutAboutToBeChanged.emit()
        self._table = self.ctx.project.get(self.table_id) or Table("")
        self._excluded = set(self._table.excluded)
        self.layoutChanged.emit()
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, max(self.columnCount() - 1, 0))

    def rowCount(self, parent=None) -> int:
        return self._table.rows + SPARE_ROWS

    def columnCount(self, parent=None) -> int:
        return len(self._table.columns) + SPARE_COLUMNS

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        base = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if index.column() < len(self._table.columns) and self._table.columns[index.column()].formula:
            return base
        return base | Qt.ItemFlag.ItemIsEditable

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        r, c = index.row(), index.column()
        if c >= len(self._table.columns):
            return None
        column = self._table.columns[c]
        if role == Qt.ItemDataRole.DisplayRole:
            return cell_text(column, r)
        if role == Qt.ItemDataRole.EditRole:
            return cell_text(column, r, full=True)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            side = Qt.AlignmentFlag.AlignLeft if column.is_text else Qt.AlignmentFlag.AlignRight
            return int(side | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ForegroundRole and (r in self._excluded or column.formula):
            return QColor(theme.current.muted if r in self._excluded else theme.current.accent)
        if role == Qt.ItemDataRole.FontRole and r in self._excluded:
            font = QFont()
            font.setStrikeOut(True)
            return font
        if role == Qt.ItemDataRole.BackgroundRole and r >= self._table.rows:
            return QColor(theme.current.panel)
        return None

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole) -> bool:
        if role != Qt.ItemDataRole.EditRole or str(value) == (self.data(index, Qt.ItemDataRole.EditRole) or ""):
            return False
        self.ctx.do(self.ctx.session.set_cells, self._table.name, index.row(), index.column(), [[str(value)]])
        return True

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Vertical:
            return section + 1 if role == Qt.ItemDataRole.DisplayRole else None
        if section >= len(self._table.columns):
            return "\n" if role == Qt.ItemDataRole.DisplayRole else None
        column = self._table.columns[section]
        if role == Qt.ItemDataRole.DisplayRole:
            second = f"= {column.formula}" if column.formula else uncertainty_text(self._table, column)
            return f"{column.label}\n{second[:28]}"
        if role == Qt.ItemDataRole.ToolTipRole:
            parts = [column.label, f"= {column.formula}" if column.formula else "", uncertainty_text(self._table, column),
                     column.comment, tr(column.error) if column.error else ""]
            return plain_tip("\n".join(p for p in parts if p))
        if role == Qt.ItemDataRole.ForegroundRole and column.error:
            return QColor(theme.current.error)
        return None


class CellDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setFrame(False)
        editor.setStyleSheet(f"border: 2px solid {theme.current.accent}; border-radius: 0; padding: 0 3px;")
        return editor

    def eventFilter(self, editor, event):
        """Enter stores the value and goes on with the cell below."""
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.commitData.emit(editor)
            self.closeEditor.emit(editor, QStyledItemDelegate.EndEditHint.NoHint)
            self.parent().go_down()
            return True
        return super().eventFilter(editor, event)


class Grid(QTableView):
    def __init__(self, owner: TableEditor):
        super().__init__()
        self.owner = owner
        self.setItemDelegate(CellDelegate(self))
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.AnyKeyPressed
                             | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.verticalHeader().setDefaultSectionSize(24)
        header = columns.ColumnHeader(self)
        self.setHorizontalHeader(header)
        header.setDefaultSectionSize(98)
        header.dragged.connect(owner.drag_columns)
        header.pressed_again.connect(owner.select_column)
        self.horizontalHeader().setMinimumHeight(44)

    def keyPressEvent(self, event):
        owner = self.owner
        if event.matches(QKeySequence.StandardKey.Copy):
            owner.copy()
        elif event.matches(QKeySequence.StandardKey.Cut):
            owner.copy()
            owner.clear()
        elif event.matches(QKeySequence.StandardKey.Paste):
            owner.paste()
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            owner.clear()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.go_down()
        else:
            super().keyPressEvent(event)

    def go_down(self) -> None:
        index = self.currentIndex()
        self.setCurrentIndex(self.model().index(min(index.row() + 1, self.model().rowCount() - 1), index.column()))


class TableEditor(QWidget):
    def __init__(self, ctx: Context, table_id: str):
        super().__init__()
        self.ctx, self.item_id = ctx, table_id
        self.model = TableModel(ctx, table_id)
        self.grid = Grid(self)
        self.grid.setModel(self.model)
        self.summary = QLabel()
        self.summary.setProperty("role", "muted")

        bar = QHBoxLayout()
        bar.setContentsMargins(8, 4, 8, 4)
        bar.setSpacing(2)
        bar.addWidget(tool("plus", tr("Add an empty column"), self.add_column, tr("Column")))
        bar.addWidget(tool("formula", tr("Add a column calculated from the others"), self.add_formula, tr("Formula")))
        bar.addWidget(tool("graph", tr("Plot the selected columns. Their headings can also be dragged onto a graph."), self.plot, tr("Plot")))
        bar.addStretch()
        bar.addWidget(self.summary)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.grid)
        self.setFocusProxy(self.grid)

        self.grid.selectionModel().selectionChanged.connect(self._selection_changed)
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._cell_menu)
        for header, menu in ((self.grid.horizontalHeader(), self._column_menu), (self.grid.verticalHeader(), self._row_menu)):
            header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            header.customContextMenuRequested.connect(menu)

    @property
    def table(self) -> Table:
        return self.model.table

    def refresh(self) -> None:
        self.model.refresh()
        header = self.grid.horizontalHeader()
        for i, column in enumerate(self.table.columns):
            if column.display == "date" and header.sectionSize(i) == header.defaultSectionSize():
                header.resizeSection(i, 150)  # room for the day and the time
        self._summarize()

    # selection

    def selected_columns(self) -> list[int]:
        found = {i.column() for i in self._ranges_columns()}
        return sorted(c for c in found if c < len(self.table.columns))

    def _ranges_columns(self):
        for r in self.grid.selectionModel().selection():
            for c in range(r.left(), r.right() + 1):
                yield self.model.index(r.top(), c)

    def selected_rows(self) -> list[int]:
        rows: set[int] = set()
        for r in self.grid.selectionModel().selection():
            rows |= set(range(r.top(), r.bottom() + 1))
        return sorted(r for r in rows if r < self.table.rows)

    def _box(self) -> tuple[int, int, int, int] | None:
        """Top, left, bottom, right of the selection."""
        ranges = list(self.grid.selectionModel().selection())
        if not ranges:
            return None
        return (min(r.top() for r in ranges), min(r.left() for r in ranges), max(r.bottom() for r in ranges),
                max(r.right() for r in ranges))

    def select_column(self, index: int) -> None:
        """Select one column, whatever keys are held down."""
        flag = QItemSelectionModel.SelectionFlag
        self.grid.selectionModel().select(self.model.index(0, index), flag.ClearAndSelect | flag.Columns)

    def publish_selection(self) -> None:
        self.ctx.select(item=self.item_id, columns=[self.table.columns[c].id for c in self.selected_columns()])

    def _selection_changed(self) -> None:
        self.publish_selection()
        self._summarize()

    def _summarize(self) -> None:
        box = self._box()
        text = ""
        if box:
            pieces = []
            for r in self.grid.selectionModel().selection():
                for c in range(r.left(), min(r.right() + 1, len(self.table.columns))):
                    column = self.table.columns[c]
                    if not column.is_text and column.display == "number":
                        pieces.append(column.values[r.top() : r.bottom() + 1])
            values = np.concatenate(pieces) if pieces else np.array([])
            values = values[np.isfinite(values)]
            if len(values) > 1:
                text = tr("{n} values   mean {mean}   σ {sd}   sum {sum}", n=len(values),
                          mean=format_number(float(values.mean())), sd=format_number(float(values.std(ddof=1))),
                          sum=format_number(float(values.sum())))
        self.summary.setText(text)

    # commands

    def add_column(self) -> None:
        self.ctx.do(self.ctx.session.add_column, self.table.name)

    def add_formula(self) -> None:
        from fitthesigma.ui.dialogs import FormulaDialog

        FormulaDialog(self.ctx, self.table.name, self).exec()

    def plot(self, style: str = "points") -> None:
        """First selected column against the others; the whole table if nothing useful is selected."""
        names = columns.to_plot(self.table, self.selected_columns(), style)
        if not names:
            self.ctx.message.emit(tr("There are no numbers to plot yet"), "error")
            return
        x, y = (names[0], names[1:]) if len(names) > 1 else (None, names)
        name = self.ctx.do(self.ctx.session.plot, self.table.name, x, y, style)
        if name:
            self.ctx.open_item.emit(self.ctx.project.by_name("graphs", name).id)

    def carried(self):
        """The selected columns, ready to be dropped on a graph."""
        chosen = [self.table.columns[i] for i in self.selected_columns()]
        return columns.pack(self.table, chosen) if chosen else None

    def drag_columns(self) -> None:
        mime = self.carried()
        if mime is None:
            return
        names = ", ".join(self.table.columns[i].name for i in self.selected_columns())
        names = self.fontMetrics().elidedText(names, Qt.TextElideMode.ElideRight, 260)
        ratio, width, height = self.devicePixelRatioF(), self.fontMetrics().horizontalAdvance(names) + 18, self.fontMetrics().height() + 10
        picture = QPixmap(int(width * ratio), int(height * ratio))
        picture.setDevicePixelRatio(ratio)
        picture.fill(QColor(theme.current.accent))
        painter = QPainter(picture)
        painter.setFont(self.font())
        painter.setPen(QColor(theme.current.accent_ink))
        painter.drawText(0, 0, width, height, Qt.AlignmentFlag.AlignCenter, names)
        painter.end()
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(picture)
        drag.exec(Qt.DropAction.CopyAction)

    def copy(self) -> None:
        box = self._box()
        if box is None:
            return
        top, left, bottom, right = box
        columns = self.table.columns[left : right + 1]
        lines = ["\t".join(cell_text(c, r, full=True) for c in columns) for r in range(top, min(bottom + 1, self.table.rows))]
        QApplication.clipboard().setText("\n".join(lines))

    def paste(self) -> None:
        text = QApplication.clipboard().text().rstrip("\r\n")
        index = self.grid.currentIndex()
        if not text or not index.isValid():
            return
        box = self._box()
        row, column = (box[0], box[1]) if box else (index.row(), index.column())
        cells = [line.split("\t") for line in text.splitlines()]
        if len(cells) > 1 and all(len(r) == 1 for r in cells) and all(";" in r[0] for r in cells):
            cells = [r[0].split(";") for r in cells]
        self.ctx.do(self.ctx.session.set_cells, self.table.name, row, column, cells)

    def clear(self) -> None:
        box = self._box()
        if box is None or box[1] >= len(self.table.columns):
            return
        top, left, bottom, right = box
        bottom, right = min(bottom, self.table.rows - 1), min(right, len(self.table.columns) - 1)
        if bottom < top:
            return
        self.ctx.do(self.ctx.session.set_cells, self.table.name, top, left, [[""] * (right - left + 1)] * (bottom - top + 1))

    # menus

    def _keep_or_select(self, header, position, vertical: bool) -> int:
        index = header.logicalIndexAt(position)
        chosen = self.selected_rows() if vertical else self.selected_columns()
        if index >= 0 and index not in chosen:
            (self.grid.selectRow if vertical else self.select_column)(index)
        return index

    def _column_menu(self, position) -> None:
        index = self._keep_or_select(self.grid.horizontalHeader(), position, False)
        if not 0 <= index < len(self.table.columns):  # -1: beside the last column
            return
        session, table = self.ctx.session, self.table
        names = [table.columns[c].name for c in self.selected_columns()]
        clicked = table.columns[index].name
        menu = QMenu(self)
        plot = menu.addMenu(icons.icon("graph"), tr("Plot"))
        for style, text in (("points", "Points"), ("line", "Line"), ("both", "Points and line"), ("bars", "Bars"),
                            ("step", "Steps"), ("box", "Box plot")):
            plot.addAction(tr(text), lambda s=style: self.plot(s))
        menu.addSeparator()
        menu.addAction(tr("Sort ascending"), lambda: self.ctx.do(session.sort, table.name, clicked))
        menu.addAction(tr("Sort descending"), lambda: self.ctx.do(session.sort, table.name, clicked, descending=True))
        menu.addSeparator()
        menu.addAction(tr("Insert column before"), lambda: self.ctx.do(session.add_column, table.name, position=index))
        if index > 0:
            menu.addAction(tr("Move left"), lambda: self.ctx.do(session.move_column, table.name, clicked, index - 1))
        if index < len(table.columns) - 1:
            menu.addAction(tr("Move right"), lambda: self.ctx.do(session.move_column, table.name, clicked, index + 1))
        menu.addSeparator()
        menu.addAction(icons.icon("delete"), tr("Delete columns") if len(names) > 1 else tr("Delete column"),
                       lambda: self.ctx.do(session.delete_columns, table.name, names))
        popup(menu, self.grid.horizontalHeader().mapToGlobal(position))

    def _row_actions(self, menu: QMenu) -> None:
        rows = self.selected_rows()
        if not rows:
            return
        session, name = self.ctx.session, self.table.name
        if set(rows) <= set(self.table.excluded):
            menu.addAction(tr("Include in fits again"), lambda: self.ctx.do(session.exclude, name, rows, excluded=False))
        else:
            menu.addAction(icons.icon("exclude"), tr("Exclude from fits"), lambda: self.ctx.do(session.exclude, name, rows))
        menu.addSeparator()
        menu.addAction(tr("Insert rows above"), lambda: self.ctx.do(session.insert_rows, name, rows[0], len(rows)))
        menu.addAction(icons.icon("delete"), tr("Delete rows"), lambda: self.ctx.do(session.delete_rows, name, rows))

    def _row_menu(self, position) -> None:
        self._keep_or_select(self.grid.verticalHeader(), position, True)
        menu = QMenu(self)
        self._row_actions(menu)
        if menu.actions():
            popup(menu, self.grid.verticalHeader().mapToGlobal(position))

    def _cell_menu(self, position) -> None:
        menu = QMenu(self)
        menu.addAction(tr("Copy"), self.copy)
        menu.addAction(tr("Paste"), self.paste)
        menu.addAction(tr("Clear"), self.clear)
        menu.addSeparator()
        self._row_actions(menu)
        popup(menu, self.grid.viewport().mapToGlobal(position))
