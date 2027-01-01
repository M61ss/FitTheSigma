"""Fields for the options that an operation declares."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtWidgets import QFormLayout, QWidget

from fitthesigma.analysis.operations import Param
from fitthesigma.i18n import tr
from fitthesigma.ui.widgets import Check, Choice, NumberEdit, TextEdit


class Options:
    """Rows of a form, made again each time another operation is chosen."""

    def __init__(self, form: QFormLayout):
        self.form, self.first = form, form.rowCount()
        self.params: tuple[Param, ...] = ()
        self.fields: dict[str, QWidget] = {}

    def show(self, params: Iterable[Param]) -> None:
        for w in self.fields.values():
            self.form.removeRow(w)
        self.fields.clear()
        self.params = tuple(params)
        for p in self.params:
            if p.kind == "choice":
                w = Choice((v, tr(t)) for v, t in p.choices)
                w.set_value(p.default)
            elif p.kind == "bool":
                w = Check(tr(p.label), p.default)
            elif p.kind == "text":
                w = TextEdit(p.default)
            else:
                w = NumberEdit(p.default, integer=p.kind == "int", required=True)
            w.setAccessibleName(tr(p.label))
            if p.help:
                w.setToolTip(tr(p.help))
            self.fields[p.name] = w
            row = self.first + len(self.fields) - 1
            if p.kind == "bool":
                self.form.insertRow(row, w)
            else:
                self.form.insertRow(row, tr(p.label), w)

    def values(self) -> dict:
        """Only what differs from the defaults, to keep the history short."""
        out = {}
        for p in self.params:
            w = self.fields[p.name]
            value = (w.currentData() if isinstance(w, Choice) else w.isChecked() if isinstance(w, Check) else
                     w.text() if isinstance(w, TextEdit) else w.value())
            if value != p.default:
                out[p.name] = value
        return out
