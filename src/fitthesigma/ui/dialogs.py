"""Dialogs: formulas, plots, text import, export, the uncertainty calculator, command search."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fitthesigma import APP_NAME, REPOSITORY, __version__
from fitthesigma.analysis import models
from fitthesigma.analysis.matrices import GRID_METHODS
from fitthesigma.core import times
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.expressions import CONSTANTS, FUNCTIONS, free_parameters, parse, propagate, quote
from fitthesigma.core.model import Column, Graph, Matrix, Table, Uncertainty
from fitthesigma.core.numbers import format_measure, format_number, parse_number
from fitthesigma.i18n import tr
from fitthesigma.io import readers
from fitthesigma.plotting import markup
from fitthesigma.ui import theme
from fitthesigma.ui.context import Context
from fitthesigma.ui.widgets import Check, Choice, NumberEdit, button, label

STYLE_NAMES = (("points", "Points"), ("line", "Line"), ("both", "Points and line"), ("bars", "Bars"), ("step", "Steps"),
               ("stems", "Stems"), ("box", "Box plot"))


class Dialog(QDialog):
    """A dialog with a form, a place for problems and an action button."""

    def __init__(self, parent: QWidget | None, title: str, action: str, width: int = 460):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(width)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(18, 16, 18, 14)
        self.layout_.setSpacing(10)
        self.form = QFormLayout()
        self.form.setHorizontalSpacing(12)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.layout_.addLayout(self.form)
        self.problem = label(role="error")
        self.problem.hide()
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        self.ok = button(action, primary=True)
        self.ok.setDefault(True)
        self.buttons.addButton(self.ok, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.layout_.addWidget(self.problem)
        self.layout_.addWidget(self.buttons)

    def insert(self, widget) -> None:
        """Add below the form, above the buttons."""
        index = self.layout_.indexOf(self.problem)
        if isinstance(widget, QWidget):
            self.layout_.insertWidget(index, widget)
        else:
            self.layout_.insertLayout(index, widget)

    def complain(self, text: str) -> None:
        self.problem.setText(tr(text))
        self.problem.setVisible(bool(text))


def ask_text(parent, title: str, prompt: str, text: str = "") -> str | None:
    dialog = Dialog(parent, title, tr("OK"), 380)
    edit = QLineEdit(text)
    edit.setAccessibleName(prompt)
    dialog.insert(label(prompt))
    dialog.insert(edit)
    edit.selectAll()
    edit.setFocus()
    return edit.text().strip() if dialog.exec() else None


class MarkupPreview(QWidget):
    def __init__(self):
        super().__init__()
        self.text = ""
        self.setMinimumHeight(70)

    def show_text(self, text: str) -> None:
        self.text = text
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(theme.current.line))
        painter.setBrush(QColor(theme.current.field))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
        block = markup.layout(self.text or " ", "Arial", 16)
        painter.setPen(QColor(theme.current.ink))
        painter.setClipRect(self.rect().adjusted(4, 4, -4, -4))
        block.draw(painter, 10, max(6, (self.height() - block.height) / 2))


def ask_markup(parent, title: str, text: str = "") -> str | None:
    """Text for a figure, with symbols at hand and a preview."""
    dialog = Dialog(parent, title, tr("OK"), 460)
    edit = QPlainTextEdit(text)
    edit.setMaximumHeight(90)
    edit.setTabChangesFocus(True)
    edit.setAccessibleName(title)
    preview = MarkupPreview()
    edit.textChanged.connect(lambda: preview.show_text(edit.toPlainText()))
    preview.show_text(text)
    symbols = QGridLayout()
    symbols.setSpacing(2)
    names = "alpha beta gamma delta epsilon theta lambda mu nu pi rho sigma tau phi chi psi omega Delta Omega pm times cdot degree approx le ge infty propto".split()
    for i, name in enumerate(names):
        b = QToolButton(text=markup.SYMBOLS[name])
        b.setToolTip("\\" + name)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.clicked.connect(lambda _=False, n=name: edit.insertPlainText(markup.SYMBOLS[n]))
        symbols.addWidget(b, i // 14, i % 14)
    dialog.insert(edit)
    dialog.insert(symbols)
    dialog.insert(label(tr("x^2 raises, V_{max} lowers, *text* is italic, \\alpha writes α."), "muted"))
    dialog.insert(preview)
    edit.setFocus()
    edit.selectAll()
    return edit.toPlainText() if dialog.exec() else None


class FormulaDialog(Dialog):
    """Create a column calculated from the others, seeing the result while typing."""

    def __init__(self, ctx: Context, table: str, parent=None):
        super().__init__(parent, tr("New calculated column"), tr("Add column"), 560)
        self.ctx, self.table = ctx, table
        self.name = QLineEdit()
        self.unit = QLineEdit()
        self.formula = QLineEdit()
        self.formula.setPlaceholderText("2*pi*sqrt(L/g_earth)")
        self.form.addRow(tr("Name"), self.name)
        self.form.addRow(tr("Unit"), self.unit)
        self.form.addRow(tr("Formula"), self.formula)
        row = QHBoxLayout()
        for title, options in ((tr("Columns"), [(quote(c.name), c.label) for c in self._table().columns if not c.is_text]),
                               (tr("Functions"), [(f + "()", f) for f in sorted(FUNCTIONS)]),
                               (tr("Constants"), [(k, f"{k} = {v:.6g}") for k, v in CONSTANTS.items() if k not in ("nan", "inf")])):
            b = QToolButton(text=title)
            b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QMenu(b)
            for value, text in options:
                menu.addAction(text, lambda v=value: self._insert(v))
            menu.setStyleSheet("QMenu { menu-scrollable: 1; }")
            b.setMenu(menu)
            row.addWidget(b)
        row.addStretch()
        self.insert(row)
        self.preview = label(role="muted")
        self.preview.setMinimumHeight(58)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.insert(self.preview)
        self.formula.textChanged.connect(self._update)
        self.formula.setFocus()
        self._update()

    def _table(self) -> Table:
        return self.ctx.project.by_name("tables", self.table)

    def _insert(self, text: str) -> None:
        self.formula.insert(text)
        if text.endswith("()"):
            self.formula.cursorBackward(False)
        self.formula.setFocus()

    def _update(self) -> None:
        text = self.formula.text().strip()
        self.complain("")
        self.ok.setEnabled(bool(text))
        self.preview.setText("")
        if not text:
            return
        original = self._table()
        trial = Table(original.name, [*original.columns, Column("\0", formula=text, uncertainty=Uncertainty("auto"))],
                      original.excluded)
        column = trial.columns[-1]
        try:
            parse(text)
            trial.recalculate()
        except FitTheSigmaError as exc:
            column.error = str(exc)
        if column.error:
            self.complain(column.error)
            self.ok.setEnabled(False)
            return
        sigma = trial.sigma(column)
        shown = [format_measure(float(v), float(sigma[i]) if sigma is not None else None)
                 for i, v in enumerate(column.values[:4])]
        self.preview.setText(tr("First values:") + "  " + ",   ".join(shown) + ("\n" + tr(
            "Uncertainties are propagated from the columns used.") if sigma is not None else ""))

    def accept(self):
        done = self.ctx.do(self.ctx.session.add_column, self.table, self.name.text().strip(), unit=self.unit.text().strip(),
                           formula=self.formula.text().strip())
        if done:
            super().accept()


def numeric_columns(ctx: Context, table: str | None) -> list[Column]:
    return [c for c in ctx.project.by_name("tables", table).columns if not c.is_text] if table else []


def _checkable(box: QListWidget, text: str, value: str, on: bool) -> None:
    item = QListWidgetItem(text)
    item.setData(Qt.ItemDataRole.UserRole, value)
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
    box.addItem(item)


def _checked(box: QListWidget) -> list[str]:
    items = [box.item(i) for i in range(box.count())]
    return [i.data(Qt.ItemDataRole.UserRole) for i in items if i.checkState() == Qt.CheckState.Checked]


class PlotDialog(Dialog):
    """Choose table, x, one or more y, and the look."""

    def __init__(self, ctx: Context, parent=None, graph: str | None = None, panel: int = 0, table: str | None = None):
        super().__init__(parent, tr("Add data to the graph") if graph else tr("New graph"), tr("Plot"), 440)
        self.ctx, self.graph, self.panel = ctx, graph, panel
        tables = [t for t in ctx.project.tables if t.columns]
        self.table = Choice((t.name, t.name) for t in tables)
        self.table.set_value(table or (ctx.item.name if isinstance(ctx.item, Table) else None))
        self.table.chosen.connect(self._fill)
        self.x = Choice()
        self.x.chosen.connect(self._fill_y)
        self.y = QListWidget()
        self.y.setMaximumHeight(150)
        self.y.setAccessibleName("y")
        self.y.itemChanged.connect(self._check)
        self.style_ = Choice((v, tr(t)) for v, t in STYLE_NAMES)
        self.style_.chosen.connect(self._style_chosen)
        self.axis = Choice((("left", tr("Left")), ("right", tr("Right"))))
        self.form.addRow(tr("Table"), self.table)
        self.form.addRow("x", self.x)
        self.form.addRow("y", self.y)
        self.form.addRow(tr("Draw as"), self.style_)
        if graph:
            self.form.addRow(tr("Vertical axis"), self.axis)
        self._fill()

    def _fill(self) -> None:
        table = self.table.currentData()
        self.columns = self.ctx.project.by_name("tables", table).columns if table else []
        self._fill_x()
        self.x.set_value(None)
        if len(self.columns) > 1 and any(not c.is_text for c in self.columns[1:]):
            self.x.set_value(self.columns[0].name)
            if self.columns[0].is_text and self.style_.currentData() == "points":
                self.style_.set_value("bars")
        self._fill_y()

    def _fill_x(self) -> None:
        nothing = tr("One box for each column") if self.style_.currentData() == "box" else tr("Row number")
        self.x.set_options([(None, nothing), *((c.name, c.label) for c in self.columns)])

    def _style_chosen(self) -> None:
        self._fill_x()
        x = next((c for c in self.columns if c.name == self.x.currentData()), None)
        if self.style_.currentData() == "box" and x is not None and not x.is_text:  # rarely are numbers groups
            self.x.set_value(None)
            self._fill_y()

    def _fill_y(self) -> None:
        columns = numeric_columns(self.ctx, self.table.currentData())
        sources = {c.uncertainty.column for c in columns}
        free = [c.name for c in columns if c.name != self.x.currentData() and c.id not in sources]
        ticked = free if self.style_.currentData() == "box" and self.x.currentData() is None else free[:1]
        self.y.clear()
        for c in columns:
            if c.name != self.x.currentData():
                _checkable(self.y, c.label, c.name, c.name in ticked)
        self._check()

    def chosen(self) -> list[str]:
        return _checked(self.y)

    def _check(self) -> None:
        self.ok.setEnabled(bool(self.chosen()))

    def accept(self):
        extra = {"graph": self.graph, "panel": self.panel, "axis": self.axis.currentData()} if self.graph else {}
        name = self.ctx.do(self.ctx.session.plot, self.table.currentData(), self.x.currentData(), self.chosen(),
                           self.style_.currentData(), **extra)
        if name:
            self.ctx.open_item.emit(self.ctx.project.by_name("graphs", name).id)
            super().accept()


class MatrixDialog(Dialog):
    """Turn three columns of a table into a matrix."""

    def __init__(self, ctx: Context, parent=None):
        super().__init__(parent, tr("Matrix from columns"), tr("Create"), 440)
        self.ctx = ctx
        self.table = Choice((t.name, t.name) for t in ctx.project.tables if sum(not c.is_text for c in t.columns) > 2)
        self.table.set_value(ctx.item.name if isinstance(ctx.item, Table) else None)
        self.table.chosen.connect(self._fill)
        self.form.addRow(tr("Table"), self.table)
        self.axes = {k: Choice() for k in "xyz"}
        for key, w in self.axes.items():
            self.form.addRow(key, w)
        self.method = Choice((v, tr(t)) for v, t in GRID_METHODS)
        self.form.addRow(tr("Method"), self.method)
        self.sizes = {}
        for key, title in (("columns", "Columns"), ("rows", "Rows")):
            self.sizes[key] = NumberEdit(placeholder=tr("Automatic"), integer=True)
            self.form.addRow(tr(title), self.sizes[key])
        self.draw = Check(tr("Plot the result"), True)
        self.form.addRow(self.draw)
        self.insert(label(tr("Points already on a regular grid keep it. The others are interpolated, or averaged in each cell."),
                          "muted"))
        self._fill()

    def _fill(self) -> None:
        columns = numeric_columns(self.ctx, self.table.currentData())
        for i, w in enumerate(self.axes.values()):
            w.set_options([(c.name, c.label) for c in columns], keep=False)
            if i < len(columns):
                w.set_value(columns[i].name)
        self.ok.setEnabled(len(columns) > 2)

    def accept(self):
        extra = {k: w.value() for k, w in self.sizes.items() if w.value()}
        if self.method.currentData() != "linear":
            extra["method"] = self.method.currentData()
        name = self.ctx.do(self.ctx.session.to_matrix, self.table.currentData(), *(w.currentData() for w in self.axes.values()),
                           **extra)
        if name is None:
            return
        graph = self.ctx.do(self.ctx.session.plot_matrix, name) if self.draw.isChecked() else None
        section, name = ("graphs", graph) if graph else ("matrices", name)
        self.ctx.open_item.emit(self.ctx.project.by_name(section, name).id)
        super().accept()


class FitManyDialog(Dialog):
    """Fit the function chosen in the Fit panel to several columns, if wanted with shared parameters."""

    def __init__(self, ctx: Context, panel, parent=None):
        super().__init__(parent, tr("Fit several curves"), tr("Fit"), 460)
        self.ctx, self.panel = ctx, panel
        self.model = models.build(panel.spec())
        tables = [t for t in ctx.project.tables if len(t.columns) > 1]
        self.table = Choice((t.name, t.name) for t in tables)
        names = panel.picker.names()
        self.table.set_value(names[0] if names else None)
        self.table.chosen.connect(self._fill)
        self.x = Choice()
        self.x.chosen.connect(self._fill_y)
        self.y, self.shared = QListWidget(), QListWidget()
        for w, name, height in ((self.y, "y", 170), (self.shared, tr("Same for all the curves"), 110)):
            w.setMaximumHeight(height)
            w.setAccessibleName(name)
        self.y.itemChanged.connect(self._check)
        for name in self.model.parameters:
            _checkable(self.shared, markup.plain(markup.escape(name)), name, False)
        self.draw, self.summary = Check(tr("Draw the curves"), True), Check(tr("Make a table with the parameters"), True)
        self.form.addRow(tr("Function"), label(f"{tr(self.model.label)}:  y = {markup.plain(self.model.formula)}", wrap=False))
        self.form.addRow(tr("Table"), self.table)
        self.form.addRow("x", self.x)
        self.form.addRow("y", self.y)
        self.form.addRow(tr("Same for all the curves"), self.shared)
        self.form.addRow(label(tr("The other parameters have a value for each curve. The function, the range of x and the "
                                  "starting values are those of the Fit panel."), "muted"))
        self.form.addRow(self.draw)
        self.form.addRow(self.summary)
        self._fill()

    def _fill(self) -> None:
        self.columns = numeric_columns(self.ctx, self.table.currentData())
        self.x.set_options([(None, tr("Row number")), *((c.name, c.label) for c in self.columns)], keep=False)
        names = self.panel.picker.names()
        if self.columns:
            self.x.set_value(names[1] if names and names[0] == self.table.currentData() else self.columns[0].name)
        self._fill_y()

    def _fill_y(self) -> None:
        sources = {c.uncertainty.column for c in self.columns}
        self.y.clear()
        for c in self.columns:
            if c.name != self.x.currentData():
                _checkable(self.y, c.label, c.name, c.id not in sources)
        self._check()

    def _check(self) -> None:
        self.ok.setEnabled(bool(_checked(self.y)))

    def accept(self):
        graph = self.ctx.do(self._run, _checked(self.y), _checked(self.shared))
        if graph is not None:
            for section, name in (("tables", f"{tr('Parameters')}, {self.table.currentData()}"), ("graphs", graph)):
                if item := next((i for i in getattr(self.ctx.project, section) if i.name == name), None):
                    self.ctx.open_item.emit(item.id)
            super().accept()

    def _run(self, y: list[str], shared: list[str]) -> str:
        session, table, x = self.ctx.session, self.table.currentData(), self.x.currentData()
        model, settings = self.panel.fit_settings()
        with session.group("Fit several curves"):
            if self.draw.isChecked():
                settings["graph"] = self._graph(table, y) or session.plot(table, x, y)
            session.fit_many(table, x, y, model, **({"shared": shared} if shared else {}), **settings,
                             summary=self.summary.isChecked())
        return settings.get("graph", "")

    def _graph(self, table: str, y: list[str]) -> str | None:
        """A graph that already shows all these columns."""
        ids = {self.ctx.project.by_name("tables", table).column(n).id for n in y}
        return next((g.name for g in reversed(self.ctx.project.graphs)
                     if g.panels and ids <= {t.y for t in g.panels[0].traces if t.kind == "xy"}), None)


class ImportTextDialog(Dialog):
    """Set by hand how a text file is read, with a preview of the result."""

    def __init__(self, ctx: Context, path: Path, parent=None):
        super().__init__(parent, tr("Import {name}", name=path.name), tr("Import"), 720)
        self.ctx, self.path = ctx, path
        self.text, _ = readers.decode(path.read_bytes())
        fmt = readers.detect(self.text)
        self.delimiter = Choice(((",", tr("Comma")), (";", tr("Semicolon")), ("\t", tr("Tab")), ("", tr("Spaces")), ("|", "|")))
        self.delimiter.set_value(fmt.delimiter)
        self.decimal = Choice(((".", tr("Point (1.5)")), (",", tr("Comma (1,5)"))))
        self.decimal.set_value(fmt.decimal)
        self.header = NumberEdit(fmt.header_row + 1 if fmt.header_row >= 0 else None, tr("None"), integer=True)
        self.units = NumberEdit(fmt.unit_row + 1 if fmt.unit_row >= 0 else None, tr("None"), integer=True)
        self.first = NumberEdit(fmt.first_row + 1, integer=True, required=True)
        for title, w in ((tr("Separator"), self.delimiter), (tr("Decimals"), self.decimal), (tr("Line with names"), self.header),
                         (tr("Line with units"), self.units), (tr("First line of data"), self.first)):
            self.form.addRow(title, w)
            (w.chosen if isinstance(w, Choice) else w.committed).connect(self._update)
        lines = self.text.splitlines()
        self.raw = QPlainTextEdit("\n".join(f"{i + 1:>4}  {line[:200]}" for i, line in enumerate(lines[:40])))
        self.raw.setReadOnly(True)
        self.raw.setMaximumHeight(130)
        self.raw.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.raw.setStyleSheet("font-family: Consolas, Menlo, monospace;")
        self.table = QTableWidget()
        self.table.setObjectName("small")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(190)
        self.insert(label(tr("File"), "heading"))
        self.insert(self.raw)
        self.insert(label(tr("Result"), "heading"))
        self.insert(self.table)
        self._update()

    def settings(self) -> dict:
        return {"delimiter": self.delimiter.currentData(), "decimal": self.decimal.currentData(),
                "header_row": (self.header.value() or 0) - 1, "unit_row": (self.units.value() or 0) - 1,
                "first_row": max((self.first.value() or 1) - 1, 0)}

    def _update(self) -> None:
        self.complain("")
        self.table.setRowCount(0)
        try:
            head = "\n".join(self.text.splitlines()[: self.settings()["first_row"] + 60])
            loaded = readers.parse_text(head, readers.TextFormat(**self.settings()))
        except FitTheSigmaError as exc:
            self.complain(str(exc))
            self.ok.setEnabled(False)
            return
        self.ok.setEnabled(True)
        rows = min(len(loaded.columns[0][2]), 30)
        self.table.setColumnCount(len(loaded.columns))
        self.table.setRowCount(rows)
        self.table.setHorizontalHeaderLabels([f"{n} ({u})" if u else n for n, u, _ in loaded.columns])
        for j, (_, _, values) in enumerate(loaded.columns):
            if values.dtype.kind in "mM":
                kind, seconds = times.from_numpy(values[:rows])
                values = [times.write(v, kind) for v in seconds]
            for i in range(rows):
                v = values[i]
                self.table.setItem(i, j, QTableWidgetItem(v if isinstance(v, str) else "" if np.isnan(v) else f"{v:.8g}"))

    def accept(self):
        names = self.ctx.do(self.ctx.session.load_text, self.path, **self.settings())
        if names:
            self.ctx.open_item.emit(self.ctx.project.by_name("tables", names[0]).id)
            super().accept()


FILE_TYPES = {
    Graph: (("pdf", "PDF, vector: best for LaTeX and print"), ("svg", "SVG, vector: can be edited"),
            ("png", "PNG, picture: for Word and slides"), ("tiff", "TIFF, picture: for journals"), ("jpg", "JPEG, picture")),
    Table: (("csv", "CSV, opens everywhere"), ("xlsx", "Excel"), ("txt", "Text with tabs")),
    Matrix: (("csv", "CSV, opens everywhere"), ("txt", "Text with tabs"), ("npy", "NumPy")),
}


class ExportDialog(Dialog):
    def __init__(self, ctx: Context, item, parent=None):
        super().__init__(parent, tr("Export {name}", name=item.name), tr("Choose where to save…"), 440)
        self.ctx, self.item = ctx, item
        self.kind = Choice((v, tr(t)) for v, t in FILE_TYPES[type(item)])
        self.kind.chosen.connect(self._update)
        self.form.addRow(tr("Format"), self.kind)
        self.dpi = Choice((v, f"{v} dpi") for v in (150, 300, 600, 1200))
        self.dpi.set_value(ctx.settings["export_dpi"])
        self.transparent = Check(tr("Transparent background"))
        self.decimal = Choice(((".", tr("Point (1.5)")), (",", tr("Comma (1,5)"))))
        self.decimal.set_value(ctx.settings["decimal"])
        if isinstance(item, Graph):
            self.form.addRow(tr("Resolution"), self.dpi)
            self.form.addRow("", self.transparent)
            self.form.addRow(label(tr("Size: {w} × {h} mm. Change it in Properties, Figure.", w=f"{item.width:g}",
                                      h=f"{item.height:g}"), "muted"))
        elif isinstance(item, Table):
            self.form.addRow(tr("Decimals"), self.decimal)
        self._update()

    def _update(self) -> None:
        kind = self.kind.currentData()
        if isinstance(self.item, Graph):
            self.form.setRowVisible(self.dpi, kind not in ("pdf", "svg"))
            self.form.setRowVisible(self.transparent, kind != "jpg")
        elif isinstance(self.item, Table):
            self.form.setRowVisible(self.decimal, kind != "xlsx")

    def accept(self):
        kind = self.kind.currentData()
        safe = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in self.item.name)
        start = str(Path(self.ctx.settings["last_folder"] or Path.home()) / f"{safe}.{kind}")
        path, _ = QFileDialog.getSaveFileName(self, self.windowTitle(), start, f"{kind.upper()} (*.{kind})")
        if path and self.save(Path(path)):
            super().accept()

    def save(self, path: Path) -> bool:
        kind = self.kind.currentData()
        if path.suffix.lower() != f".{kind}":
            path = path.with_name(f"{path.name}.{kind}")
        extra = {}
        if isinstance(self.item, Graph):
            extra = {"dpi": self.dpi.currentData(), "transparent": self.transparent.isChecked() and kind != "jpg"}
            self.ctx.settings["export_dpi"] = self.dpi.currentData()
        elif isinstance(self.item, Table) and kind != "xlsx":
            extra = {"decimal": self.decimal.currentData()}
            self.ctx.settings["decimal"] = self.decimal.currentData()
        done = self.ctx.do(self.ctx.session.export, self.item.name, path, **extra)
        if done:
            self.ctx.settings["last_folder"] = str(path.parent)
            self.ctx.message.emit(tr("Saved as {path}", path=str(done)), "info")
        return bool(done)


class ShareBar(QWidget):
    """How much of the final uncertainty a quantity is responsible for."""

    def __init__(self, share: float):
        super().__init__()
        self.share = share
        self.setMinimumSize(90, 18)
        self.setToolTip(f"{share * 100:.1f}%")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(QRectF(6, self.height() / 2 - 4, (self.width() - 58) * self.share, 8), QColor(theme.current.accent))
        painter.setPen(QColor(theme.current.ink))
        painter.drawText(self.rect().adjusted(0, 0, -6, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                         f"{self.share * 100:.0f}%")


class UncertaintyDialog(QDialog):
    """Result and uncertainty of a formula of measured quantities."""

    def __init__(self, ctx: Context, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.values: dict[str, str] = {}
        self.sigmas: dict[str, str] = {}
        self.setWindowTitle(tr("Uncertainty calculator"))
        self.resize(560, 470)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(label(tr("Write a formula, then the measured values with their uncertainties.")))
        self.formula = QLineEdit("4*pi^2*L/T^2")
        self.formula.setAccessibleName(tr("Formula"))
        self.formula.textChanged.connect(self._formula_changed)
        layout.addWidget(self.formula)
        self.table = QTableWidget(0, 4)
        self.table.setObjectName("small")
        self.table.setHorizontalHeaderLabels([tr("Quantity"), tr("Value"), "±", tr("Weight on the result")])
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._cell_changed)
        layout.addWidget(self.table, 1)
        self.result = label()
        self.result.setStyleSheet("font-size: 19px;")
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.result)
        self.detail = label(role="muted")
        layout.addWidget(self.detail)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(button(tr("Copy"), self._copy))
        row.addWidget(button(tr("Close"), self.close))
        layout.addLayout(row)
        self.values.update({"L": "0.995", "T": "2.002"})
        self.sigmas.update({"L": "0.001", "T": "0.004"})
        self._formula_changed()

    def _formula_changed(self) -> None:
        try:
            expr = parse(self.formula.text())
            if not expr.is_elementwise:
                raise FitTheSigmaError("Functions of a whole column cannot be used here")
        except FitTheSigmaError as exc:
            self._show("", tr(str(exc)), True)
            return
        names = free_parameters(expr, independent="")
        self.table.blockSignals(True)
        self.table.setRowCount(len(names))
        for i, name in enumerate(names):
            item = QTableWidgetItem(name)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(i, 0, item)
            self.table.setItem(i, 1, QTableWidgetItem(self.values.get(name, "")))
            self.table.setItem(i, 2, QTableWidgetItem(self.sigmas.get(name, "")))
        self.table.blockSignals(False)
        self._calculate()

    def _cell_changed(self, item) -> None:
        name = self.table.item(item.row(), 0).text()
        if item.column() in (1, 2):
            (self.values if item.column() == 1 else self.sigmas)[name] = item.text()
            self._calculate()

    def _show(self, result: str, detail: str, problem: bool = False) -> None:
        from fitthesigma.ui.widgets import set_role

        self.result.setText(result)
        self.detail.setText(detail)
        set_role(self.detail, "error" if problem else "muted")

    def _calculate(self) -> None:
        names = [self.table.item(i, 0).text() for i in range(self.table.rowCount())]
        numbers, sigmas = {}, {}
        for name in names:
            value = parse_number(self.values.get(name, ""))
            text = self.sigmas.get(name, "").strip()
            sigma = parse_number(text.rstrip("%")) if text else 0.0
            if value is None or sigma is None:
                self._show("", tr("Missing value: {name}", name=name))
                return
            numbers[name] = value
            sigmas[name] = abs(sigma * value / 100 if text.endswith("%") else sigma)
        try:
            value, sigma, parts = propagate(parse(self.formula.text()).evaluate, numbers, sigmas)
        except FitTheSigmaError as exc:
            self._show("", tr(str(exc)), True)
            return
        total = float(sigma) ** 2
        for i, name in enumerate(names):
            share = float(parts[name]) ** 2 / total if total > 0 else 0.0
            self.table.setCellWidget(i, 3, ShareBar(share if np.isfinite(share) else 0.0))
        value, sigma = float(value), float(sigma)
        relative = tr("Relative uncertainty: {p}%", p=format_number(abs(sigma / value) * 100, 2)) if value and sigma else ""
        self._show(format_measure(value, sigma), relative + ("\n" if relative else "") + tr(
            "The measurements are assumed independent, and the uncertainties small and Gaussian."))

    def _copy(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.result.text())


class CommandPalette(QDialog):
    """Type a few letters of any command and press Enter."""

    def __init__(self, window, actions):
        super().__init__(window, Qt.WindowType.Popup)
        self.resize(520, 380)
        self.actions_ = [(a, path) for a, path in actions if a.isEnabled()]
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("Search a command…"))
        self.search.setAccessibleName(tr("Search a command…"))
        self.list = QListWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(self.search)
        layout.addWidget(self.list)
        self.search.textChanged.connect(self._filter)
        self.search.installEventFilter(self)
        self.list.itemActivated.connect(self._run)
        self.list.itemClicked.connect(self._run)
        self._filter("")

    def _filter(self, text: str) -> None:
        words = text.casefold().split()
        self.list.clear()
        for action, path in self.actions_:
            name = action.text().replace("&", "").rstrip("…")
            if all(w in f"{path} {name}".casefold() for w in words):
                shortcut = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
                item = QListWidgetItem(action.icon(), f"{name}    {shortcut}" if shortcut else name)
                item.setToolTip(path)
                item.setData(Qt.ItemDataRole.UserRole, action)
                self.list.addItem(item)
        self.list.setCurrentRow(0)

    def _run(self, item) -> None:
        if item:
            self.close()
            item.data(Qt.ItemDataRole.UserRole).trigger()

    def eventFilter(self, watched, event):
        if watched is self.search and event.type() == event.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                step = 1 if event.key() == Qt.Key.Key_Down else -1
                self.list.setCurrentRow(min(max(self.list.currentRow() + step, 0), self.list.count() - 1))
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._run(self.list.currentItem())
                return True
        return super().eventFilter(watched, event)


class AboutDialog(Dialog):
    def __init__(self, parent=None):
        super().__init__(parent, tr("About {name}", name=APP_NAME), tr("Close"), 420)
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).hide()
        self.insert(label(APP_NAME, "title"))
        self.insert(label(tr("Version {v}", v=__version__), "muted"))
        self.insert(label(tr("Free and open-source software under the MIT licence. It uses Qt, NumPy, SciPy, h5py, openpyxl, "
                             "Pillow, contourpy and igor2, each under its own licence.")))
        self.insert(label(tr("Qt is © The Qt Company Ltd. and other contributors. Qt and igor2 are under the GNU LGPL, version 3: "
                             "its text, and that of the GNU GPL, are among the licences.")))
        licences = button(tr("Licences"), lambda: QDesktopServices.openUrl(licences_place()))
        self.buttons.addButton(licences, QDialogButtonBox.ButtonRole.HelpRole)


def licences_place() -> QUrl:
    """The folder with the licence texts in the packaged app, otherwise the page that lists them."""
    folder = Path(getattr(sys, "_MEIPASS", "")) / "licenses"
    if hasattr(sys, "_MEIPASS") and folder.is_dir():
        return QUrl.fromLocalFile(str(folder))
    return QUrl(f"{REPOSITORY}/blob/main/THIRD_PARTY_NOTICES.md")


