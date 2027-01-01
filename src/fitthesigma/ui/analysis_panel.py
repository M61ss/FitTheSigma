"""The Analysis tab. Its form is generated from the catalogue of operations."""

from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QHBoxLayout

from fitthesigma.analysis.operations import OPERATIONS
from fitthesigma.core.numbers import format_number
from fitthesigma.i18n import tr
from fitthesigma.ui.context import Context
from fitthesigma.ui.data_picker import DataPicker
from fitthesigma.ui.options import Options
from fitthesigma.ui.properties import Page
from fitthesigma.ui.widgets import Check, Choice, button, label


class AnalysisPanel(Page):
    def __init__(self, ctx: Context):
        super().__init__(ctx)
        s = self.section("Data")
        self.picker = DataPicker(ctx)
        s.wide(self.picker)
        s = self.section("Operation")
        self.operation = Choice()
        options = []
        for op in OPERATIONS.values():
            options.append((op.key, f"{tr(op.group)}: {tr(op.label)}"))
        self.operation.set_options(options)
        self.operation.setMaxVisibleItems(24)
        s.wide(self.operation)
        self.help = label(role="muted")
        s.wide(self.help)
        self.options = Options(s.form)
        self.fields = self.options.fields
        self.plot = Check(tr("Plot the result"), True)
        s.wide(self.plot)
        self.run = button(tr("Calculate"), self.calculate, "analysis", primary=True)
        self.run.setMinimumHeight(34)
        s.wide(self.run)
        self.result = s = self.section("Result")
        self.outcome = label(rich=True)
        self.outcome.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        s.wide(self.outcome)
        row = QHBoxLayout()
        row.addWidget(button(tr("Copy"), self.copy))
        row.addWidget(button(tr("Add to notes"), self.to_notes))
        row.addStretch()
        s.wide(row)
        self.result.hide()
        self.column.addStretch()
        self.text = ""
        self.operation.chosen.connect(self._operation_changed)
        ctx.changed.connect(self.picker.refresh)
        ctx.selection.connect(self.picker.refresh)
        self._operation_changed()
        self.picker.refresh()

    def choose(self, key: str) -> None:
        self.operation.set_value(key)
        self._operation_changed()

    def _operation_changed(self) -> None:
        op = OPERATIONS[self.operation.currentData()]
        self.help.setText(tr(op.help))
        self.help.setVisible(bool(op.help))
        self.picker.set_second(op.needs_second)
        self.picker.set_grouped(op.needs_groups)
        self.options.show(op.params)
        self.plot.setVisible(op.group != "Statistics")
        self.result.hide()

    def calculate(self) -> None:
        names = self.picker.names()
        if names is None:
            self.ctx.message.emit(tr("Choose the data to analyse first"), "error")
            return
        op = OPERATIONS[self.operation.currentData()]
        settings = self.options.values()
        low, high = (None, None) if op.needs_groups else self.ctx.x_range
        settings |= {k: v for k, v in (("x_min", low), ("x_max", high)) if v is not None}
        if op.needs_second:
            settings["second"] = self.picker.second_name()
        if op.group != "Statistics" and self.plot.isChecked():
            settings["plot"] = True
        out = self.ctx.do(self.session.analyze, op.key, *names, **settings)
        if out is None:
            return
        self.result.setVisible(bool(out.numbers))
        rows = [(tr(k), format_number(v, 6) if isinstance(v, float) else str(v)) for k, v in out.numbers.items()]
        self.text = f"{tr(op.label)}, {names[2] if isinstance(names[2], str) else ', '.join(names[2])}\n" + "\n".join(f"{k}: {v}" for k, v in rows)
        self.outcome.setText("<table>" + "".join(
            f"<tr><td style='padding:1px 12px 1px 0'>{html.escape(k)}</td><td><b>{html.escape(v)}</b></td></tr>"
            for k, v in rows) + "</table>")
        if out.graph or out.table:
            section, name = ("graphs", out.graph) if out.graph else ("matrices" if out.matrix else "tables", out.table)
            item = self.ctx.project.by_name(section, name)
            self.ctx.open_item.emit(item.id)

    def copy(self) -> None:
        QApplication.clipboard().setText(self.text)
        self.ctx.message.emit(tr("Results copied"), "info")

    def to_notes(self) -> None:
        notes = self.ctx.project.notes
        name = notes[0].name if notes else self.ctx.do(self.session.new_note, tr("Notes"))
        self.ctx.do(self.session.append_note, name, self.text)
        self.ctx.message.emit(tr("Added to {name}", name=name), "info")
