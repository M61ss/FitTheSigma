"""Choice of table, columns and x range, following what is selected in the window."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QListWidget, QWidget

from fitthesigma.core.model import Fit, Graph, Table, Trace
from fitthesigma.i18n import tr
from fitthesigma.ui.context import Context
from fitthesigma.ui.widgets import Choice, NumberEdit, add_checkable, checked_items, tool


class DataPicker(QWidget):
    changed = Signal()

    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        self.table, self.x, self.y, self.second = Choice(), Choice(), Choice(), Choice()
        self.low, self.high = NumberEdit(placeholder=tr("Start")), NumberEdit(placeholder=tr("End"))
        form = QFormLayout(self)
        form.setContentsMargins(4, 0, 4, 6)
        form.setHorizontalSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.form = form
        form.addRow(tr("Table"), self.table)
        form.addRow("x", self.x)
        form.addRow("y", self.y)
        self.grouped = False  # x tells the group of each value
        self.columns = QListWidget()
        self.columns.setMaximumHeight(130)
        self.columns.setAccessibleName(tr("Groups"))
        form.addRow(tr("Groups"), self.columns)
        form.addRow(tr("Second column"), self.second)
        row = QHBoxLayout()
        row.addWidget(self.low)
        row.addWidget(self.high)
        row.addWidget(tool("close", tr("Use all the data"), lambda: ctx.set_range(None, None)))
        self.low.setAccessibleName(tr("Range of x, start"))
        self.high.setAccessibleName(tr("Range of x, end"))
        self.low.setToolTip(tr("You can also drag on the graph with the range tool"))
        form.addRow(tr("Range of x"), row)
        self.range_row = row
        self.set_second(False)
        self._show_groups()
        self.table.chosen.connect(self._table_chosen)
        self.x.chosen.connect(lambda _: self._set_kind())
        self.x.chosen.connect(lambda _: self._show_groups())
        for w in (self.x, self.y, self.second):
            w.chosen.connect(lambda _: self.changed.emit())
        for w in (self.low, self.high):
            w.committed.connect(lambda _: ctx.set_range(self.low.value(), self.high.value()))
        ctx.range_changed.connect(self._range_changed)

    def set_second(self, visible: bool) -> None:
        self.form.setRowVisible(self.second, visible)

    def set_grouped(self, on: bool) -> None:
        """Choose groups of values in place of x and y."""
        if on == self.grouped:
            return
        self.grouped = on
        self.form.labelForField(self.x).setText(tr("Group") if on else "x")
        self.refresh()
        if on:
            table = self.current_table()
            names = next((c.id for c in table.columns if c.is_text), None) if table else None
            self.x.set_value(names)
        self._show_groups()

    def _show_groups(self) -> None:
        by_column = self.grouped and self.x.currentData() is None
        self.form.setRowVisible(self.y, not by_column)
        self.form.setRowVisible(self.columns, by_column)
        self.form.setRowVisible(self.range_row, not self.grouped)

    def x_column(self):
        table = self.current_table()
        return table.find(self.x.currentData()) if table and self.x.currentData() else None

    def _range_changed(self) -> None:
        self._set_kind()
        self.low.set_value(self.ctx.x_range[0])
        self.high.set_value(self.ctx.x_range[1])
        self.changed.emit()

    def _set_kind(self) -> None:
        column = self.x_column()
        for w in (self.low, self.high):
            w.set_kind(column.display if column else "number")

    def current_table(self) -> Table | None:
        return next((t for t in self.ctx.project.tables if t.id == self.table.currentData()), None)

    def _table_chosen(self) -> None:
        self._fill_columns()
        self.changed.emit()

    def _fill_columns(self) -> None:
        table = self.current_table()
        columns = [(c.id, c.name) for c in table.columns if not c.is_text] if table else []
        for w in (self.y, self.second):
            w.set_options(columns)
        if self.grouped:
            self._fill_groups(table)
            return
        self.x.set_options([(None, tr("Row number")), *columns])
        if columns and self.x.currentData() is None and self.y.currentData() == columns[0][0] and len(columns) > 1:
            self.x.set_value(columns[0][0])
            self.y.set_value(columns[1][0])

    def _fill_groups(self, table: Table | None) -> None:
        everything = [(c.id, c.name) for c in table.columns] if table else []
        self.x.set_options([(None, tr("One group for each column")), *everything])
        sources = {c.uncertainty.column for c in table.columns} if table else set()
        shown = [(c.name, c.id not in sources) for c in table.columns if not c.is_text] if table else []
        if [name for name, _ in shown] != [self.columns.item(i).text() for i in range(self.columns.count())]:
            self.columns.clear()
            for name, ticked in shown:
                add_checkable(self.columns, name, name, ticked)
        self._show_groups()

    def trace(self) -> Trace | None:
        """The trace of the active graph that shows these data."""
        graph = self.ctx.item
        if not isinstance(graph, Graph) or self.ctx.panel >= len(graph.panels):
            return None
        return next((t for t in graph.panels[self.ctx.panel].traces
                     if t.kind == "xy" and t.y == self.y.currentData()), None)

    def refresh(self) -> None:
        """Follow the active document, keeping the present choice when it still makes sense."""
        self.table.set_options((t.id, t.name) for t in self.ctx.project.tables if t.columns)
        item = self.ctx.item
        source = None
        if isinstance(item, Graph) and self.ctx.panel < len(item.panels):
            traces = item.panels[self.ctx.panel].traces
            if self.ctx.trace < len(traces):
                source = traces[self.ctx.trace]
                if source.kind in ("fit", "residuals"):
                    source = next((f for f in self.ctx.project.fits if f.id == source.fit), None)
            if source is None or not source.table:
                source = next((t for t in traces if t.kind == "xy"), None)
        if isinstance(source, (Trace, Fit)) and source.table:
            self.table.set_value(source.table)
            self._fill_columns()
            if not self.x.set_value(source.x or None):  # x is a column of names
                self.x.set_value(None)
            self.y.set_value(source.y)
        elif isinstance(item, Table):
            self.table.set_value(item.id)
            self._fill_columns()
            chosen = [c for c in self.ctx.columns if (k := item.find(c)) and not k.is_text]
            if self.grouped:
                if chosen:
                    self.y.set_value(chosen[0])
            elif len(chosen) >= 2:
                self.x.set_value(chosen[0])
                self.y.set_value(chosen[1])
                if len(chosen) > 2:
                    self.second.set_value(chosen[2])
            elif len(chosen) == 1 and chosen[0] != self.x.currentData():
                self.y.set_value(chosen[0])
        else:
            self._fill_columns()
        self._set_kind()
        self._show_groups()

    def names(self) -> tuple[str, str | None, str | list[str]] | None:
        """Table, x and y; with one group for each column, y is the list of the columns."""
        table = self.current_table()
        if self.grouped and table and self.x.currentData() is None:
            return table.name, None, checked_items(self.columns)
        if table is None or self.y.currentData() is None:
            return None
        x, y = table.find(self.x.currentData()) if self.x.currentData() else None, table.find(self.y.currentData())
        return (table.name, x.name if x else None, y.name) if y else None

    def second_name(self) -> str | None:
        table = self.current_table()
        column = table.find(self.second.currentData()) if table and self.second.currentData() else None
        return column.name if column else None
