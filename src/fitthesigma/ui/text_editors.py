"""Editors for notes and scripts, and the view of a matrix."""

from __future__ import annotations

import keyword
import re

import numpy as np
from PySide6.QtCore import QAbstractTableModel, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QTableView, QVBoxLayout, QWidget

from fitthesigma.core.model import Matrix, Note
from fitthesigma.i18n import tr
from fitthesigma.ui import theme
from fitthesigma.ui.console import Runner, mono
from fitthesigma.ui.context import Context
from fitthesigma.ui.widgets import tool


class PythonColors(QSyntaxHighlighter):
    def __init__(self, document):
        super().__init__(document)
        t = theme.current

        def style(color: str, bold: bool = False, italic: bool = False) -> QTextCharFormat:
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            f.setFontWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
            f.setFontItalic(italic)
            return f

        words = "|".join(keyword.kwlist)
        self.rules = [(re.compile(rf"\b({words})\b"), style(t.accent, bold=True)),
                      (re.compile(r"\b(sp|np)\b"), style("#9887ef" if t.dark else "#6a4ce2")),
                      (re.compile(r"\b\d[\d_.]*([eE][+-]?\d+)?\b"), style("#e76624" if t.dark else "#b8480f")),
                      (re.compile(r"(\"[^\"\\]*(\\.[^\"\\]*)*\"|'[^'\\]*(\\.[^'\\]*)*')"), style("#0aac23" if t.dark else "#00700f")),
                      (re.compile(r"#.*$"), style(t.muted, italic=True))]

    def highlightBlock(self, text):
        for pattern, style in self.rules:
            for match in pattern.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), style)


class TextEditor(QWidget):
    """Shared by notes and scripts: typing is saved into the project after a short pause."""

    def __init__(self, ctx: Context, item_id: str):
        super().__init__()
        self.ctx, self.item_id = ctx, item_id
        self.edit = QPlainTextEdit()
        self.edit.setObjectName("editor")
        self.bar = QHBoxLayout()
        self.bar.setContentsMargins(8, 4, 8, 4)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(self.bar)
        layout.addWidget(self.edit)
        self.setFocusProxy(self.edit)
        self.timer = QTimer(self, singleShot=True, interval=400)
        self.timer.timeout.connect(self.store)
        self.refresh()
        self.edit.textChanged.connect(self.timer.start)

    def _text(self) -> str | None:
        item = self.ctx.project.get(self.item_id)
        return None if item is None else item.text if isinstance(item, Note) else item.code

    def store(self) -> None:
        self.timer.stop()
        self.ctx.session.write_text(self.item_id, self.edit.toPlainText())

    def refresh(self) -> None:
        text = self._text()
        if text is not None and text != self.edit.toPlainText() and not self.timer.isActive():
            self.edit.blockSignals(True)
            self.edit.setPlainText(text)
            self.edit.blockSignals(False)

    def publish_selection(self) -> None:
        self.ctx.select(item=self.item_id)


class NoteEditor(TextEditor):
    def __init__(self, ctx: Context, item_id: str):
        super().__init__(ctx, item_id)
        self.edit.setFont(mono(11))
        self.edit.document().setDocumentMargin(18)
        self.edit.setPlaceholderText(tr("Write here. Fit results can be added from the Fit panel."))


class ScriptEditor(TextEditor):
    def __init__(self, ctx: Context, item_id: str, runner: Runner):
        super().__init__(ctx, item_id)
        self.runner = runner
        self.edit.setFont(mono(11))
        self.edit.setTabStopDistance(4 * self.edit.fontMetrics().horizontalAdvance(" "))
        self.edit.document().setDocumentMargin(10)
        self.edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.colors = PythonColors(self.edit.document())
        self.run_button = tool("run", tr("Run the script (F5)"), self.run, tr("Run"))
        self.stop_button = tool("stop", tr("Stop"), runner.stop, tr("Stop"))
        self.stop_button.setEnabled(False)
        self.bar.addWidget(self.run_button)
        self.bar.addWidget(self.stop_button)
        self.bar.addStretch()
        runner.running.connect(self._running)
        QShortcut(QKeySequence("F5"), self, self.run, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.edit.installEventFilter(self)

    def _running(self, on: bool) -> None:
        self.stop_button.setEnabled(on)
        self.run_button.setEnabled(not on)
        self.edit.setReadOnly(on)

    def run(self) -> None:
        self.store()
        item = self.ctx.project.get(self.item_id)
        if item and not self.runner.busy:
            self.runner.run_script(item.name, item.code)

    def eventFilter(self, watched, event):
        if watched is self.edit and event.type() == event.Type.KeyPress:
            if event.key() == Qt.Key.Key_Tab:
                self.edit.insertPlainText("    ")
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers():
                line = self.edit.textCursor().block().text()[: self.edit.textCursor().positionInBlock()]
                indent = re.match(r" *", line).group(0) + ("    " if line.rstrip().endswith(":") else "")
                self.edit.insertPlainText("\n" + indent)
                return True
        return super().eventFilter(watched, event)


class MatrixModel(QAbstractTableModel):
    def __init__(self, ctx: Context, item_id: str):
        super().__init__()
        self.ctx, self.item_id = ctx, item_id
        self.refresh()

    def refresh(self) -> None:
        self.beginResetModel()
        self.matrix = self.ctx.project.get(self.item_id) or Matrix("")
        self.x, self.y = self.matrix.x, self.matrix.y
        self.endResetModel()

    def rowCount(self, parent=None):
        return self.matrix.values.shape[0]

    def columnCount(self, parent=None):
        return self.matrix.values.shape[1]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            v = self.matrix.values[index.row(), index.column()]
            return "" if np.isnan(v) else f"{v:.6g}"
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        return f"{(self.x if orientation == Qt.Orientation.Horizontal else self.y)[section]:.6g}"


class MatrixEditor(QWidget):
    def __init__(self, ctx: Context, item_id: str):
        super().__init__()
        self.ctx, self.item_id = ctx, item_id
        self.model = MatrixModel(ctx, item_id)
        self.grid = QTableView()
        self.grid.setModel(self.model)
        self.grid.verticalHeader().setDefaultSectionSize(24)
        self.grid.horizontalHeader().setDefaultSectionSize(84)
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 4, 8, 4)
        bar.addWidget(tool("graph", tr("Draw as an image"), self.plot, tr("Image")))
        bar.addWidget(tool("range", tr("Draw contour lines"), lambda: self.plot(contours=10, image=False), tr("Contours")))
        bar.addWidget(tool("surface", tr("Draw as a surface in space"), lambda: self.plot(surface=True), tr("Surface")))
        bar.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.grid)

    def plot(self, **settings) -> None:
        name = self.ctx.do(self.ctx.session.plot_matrix, self.model.matrix.name, **settings)
        if name:
            self.ctx.open_item.emit(self.ctx.project.by_name("graphs", name).id)

    def refresh(self) -> None:
        if self.ctx.project.get(self.item_id) is not self.model.matrix:
            self.model.refresh()

    def publish_selection(self) -> None:
        self.ctx.select(item=self.item_id)
