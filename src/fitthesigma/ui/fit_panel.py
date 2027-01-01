"""The Fit tab: choose a function, adjust its parameters, read the result."""

from __future__ import annotations

import html
import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QGridLayout, QHBoxLayout, QLabel, QWidget

from fitthesigma.analysis import models, report
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import Fit, Graph
from fitthesigma.core.numbers import format_number
from fitthesigma.i18n import tr
from fitthesigma.plotting import markup
from fitthesigma.ui.context import Context
from fitthesigma.ui.data_picker import DataPicker
from fitthesigma.ui.properties import Page
from fitthesigma.ui.widgets import Check, Choice, NumberEdit, TextEdit, button, label, plain_tip


def rich(text: str) -> str:
    """Figure markup as HTML, for labels."""
    out = ""
    for run in markup.parse(text):
        piece = html.escape(run.text)
        out += f"<sup>{piece}</sup>" if run.level > 0 else f"<sub>{piece}</sub>" if run.level < 0 else piece
    return out


class ParameterRow:
    def __init__(self, panel: FitPanel, grid: QGridLayout, row: int, name: str):
        self.name = name
        self.title = QLabel(rich(markup.escape(name)))
        self.title.setToolTip(plain_tip(name))
        self.value = NumberEdit(placeholder=tr("Automatic"))
        self.hold = QCheckBox()
        self.hold.setToolTip(tr("Keep this value fixed"))
        self.low, self.high = NumberEdit(placeholder="−∞"), NumberEdit(placeholder="+∞")
        for w, text in ((self.value, "Starting value"), (self.hold, "Fixed"), (self.low, "Minimum"), (self.high, "Maximum")):
            w.setAccessibleName(f"{name}, {tr(text)}")
        self.widgets = [self.title, self.value, self.hold, self.low, self.high]
        for column, w in enumerate(self.widgets):
            grid.addWidget(w, row, column)
        self.value.committed.connect(lambda _: panel.preview())
        self.hold.toggled.connect(lambda on: on and self.value.value() is None and panel.guess(only=name))


class FitPanel(Page):
    def __init__(self, ctx: Context):
        super().__init__(ctx)
        self.rows: list[ParameterRow] = []
        self.edited = False  # starting values typed or guessed, to be used by the next fit
        s = self.section("Data")
        self.picker = DataPicker(ctx)
        s.wide(self.picker)

        s = self.section("Function")
        self.model = Choice()
        self._fill_models()
        s.row(tr("Function"), self.model)
        self.degree = Choice((i, str(i)) for i in range(2, 11))
        s.row(tr("Degree"), self.degree)
        self.shape = Choice((k, tr(v[0])) for k, v in models.PEAK_SHAPES.items())
        s.row(tr("Shape"), self.shape)
        self.count = Choice((i, str(i)) for i in range(1, 21))
        self.count.set_value(2)
        s.row(tr("Number of peaks"), self.count)
        self.baseline = Choice(((0, tr("Constant")), (1, tr("Line")), (2, tr("Parabola"))))
        s.row(tr("Baseline"), self.baseline)
        self.expression = TextEdit("A*exp(-x/tau) + C")
        self.expression.setToolTip(tr("Every name other than x becomes a parameter"))
        s.row("y =", self.expression)
        self.formula = label(rich=True)
        s.wide(self.formula)
        self.function = s
        self.sigma_y, self.sigma_x = Check(tr("Use uncertainties on y"), True), Check(tr("Use uncertainties on x"), True)
        s.wide(self.sigma_y)
        s.wide(self.sigma_x)
        self.simulate = Check(tr("Errors by simulation"))
        self.simulate.setToolTip(tr("Fits 500 simulated data sets. Slower, but right also when errors are not symmetric"))
        s.wide(self.simulate)

        s = self.section("Parameters")
        holder = QWidget()
        self.grid = QGridLayout(holder)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(5)
        self.grid.setVerticalSpacing(4)
        self.grid.setColumnStretch(1, 3)
        self.grid.setColumnStretch(3, 2)
        self.grid.setColumnStretch(4, 2)
        self.heads = [label(tr(t), "muted", wrap=False) for t in ("", "Start", "Fixed", "Min", "Max")]
        for column, w in enumerate(self.heads):
            self.grid.addWidget(w, 0, column)
        s.wide(holder)
        self.limits = Check(tr("Show limits"))
        self.limits.toggled.connect(self._show_limits)
        row = QHBoxLayout()
        row.addWidget(self.limits)
        row.addStretch()
        row.addWidget(button(tr("Guess"), self.guess, tip=tr("Estimate starting values and preview them")))
        row.addWidget(button(tr("Clear"), self.clear_start))
        s.wide(row)

        s = self.section("On the graph")
        self.band = Choice((("none", tr("None")), ("confidence", tr("Confidence (curve)")), ("prediction", tr("Prediction (points)"))))
        s.row(tr("Band"), self.band)
        self.residuals = Check(tr("Add a panel with the residuals"))
        s.wide(self.residuals)
        self.new_fit = Check(tr("Keep the previous fit"))
        self.new_fit.setToolTip(tr("Otherwise, fitting the same data again replaces it"))
        s.wide(self.new_fit)
        self.run = button(tr("Fit"), self.fit, "fit", primary=True)
        self.run.setMinimumHeight(34)
        s.wide(self.run)
        s.wide(button(tr("Fit several curves…"), self.fit_many, tip=tr("The same function on several columns, also with parameters in common")))

        self.result = s = self.section("Result")
        self.outcome = label(rich=True)
        self.outcome.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        s.wide(self.outcome)
        row = QHBoxLayout()
        row.addWidget(button(tr("Copy"), self.copy))
        row.addWidget(button(tr("Put on graph"), self.annotate))
        row.addWidget(button(tr("Add to notes"), self.to_notes))
        row.addStretch()
        s.wide(row)
        self.column.addStretch()

        self.model.chosen.connect(self._model_changed)
        self.expression.committed.connect(self._model_changed)
        for w in (self.degree, self.shape, self.count, self.baseline):
            w.chosen.connect(self._model_changed)
        self.picker.changed.connect(self.preview)
        ctx.changed.connect(self.refresh)
        ctx.selection.connect(self._selection_changed)
        self._show_limits(False)
        self._model_changed()
        self.refresh()

    # the function

    def _fill_models(self) -> None:
        options, group = [], ""
        for m in models.CATALOGUE:
            if m.group != group:
                if group == "Polynomials":
                    options.append(("poly", tr("Polynomial")))
                if group == "Peaks":
                    options.append(("multi_peak", tr("Several peaks")))
                group = m.group
            options.append((m.key, tr(m.label)))
        options.append(("custom", tr("Your formula")))
        self.model.set_options(options)
        self.model.setMaxVisibleItems(24)

    def spec(self) -> dict:
        key = self.model.currentData()
        if key == "poly":
            return {"key": key, "degree": self.degree.currentData()}
        if key == "multi_peak":
            return {"key": key, "shape": self.shape.currentData(), "count": self.count.currentData(),
                    "baseline": self.baseline.currentData()}
        return {"key": key, "expression": self.expression.text()} if key == "custom" else {"key": key}

    def _built(self) -> models.Model | None:
        try:
            return models.build(self.spec())
        except FitTheSigmaError:
            return None

    def _model_changed(self) -> None:
        key = self.model.currentData()
        for w, shown in ((self.degree, key == "poly"), (self.shape, key == "multi_peak"), (self.count, key == "multi_peak"),
                         (self.baseline, key == "multi_peak"), (self.expression, key == "custom")):
            self.function.form.setRowVisible(w, shown)
        try:
            model = models.build(self.spec())
        except FitTheSigmaError as exc:
            self.formula.setText(html.escape(tr(str(exc))))
            self.run.setEnabled(False)
            self._build_rows([])
            return
        self.run.setEnabled(True)
        self.formula.setText("" if key in ("custom", "multi_peak") else f"y = {rich(model.formula)}")
        self.formula.setVisible(bool(self.formula.text()))
        self._build_rows(model.parameters)
        self.edited = False
        self.preview()

    def _build_rows(self, names: list[str]) -> None:
        if [r.name for r in self.rows] == names:
            self.clear_start()
            return
        for row in self.rows:
            for w in row.widgets:
                self.grid.removeWidget(w)
                w.hide()
                w.deleteLater()
        self.rows = [ParameterRow(self, self.grid, i + 1, n) for i, n in enumerate(names)]
        self._show_limits(self.limits.isChecked())

    def _show_limits(self, on: bool) -> None:
        for w in (*self.heads[3:], *(w for r in self.rows for w in (r.low, r.high))):
            w.setVisible(on)

    # starting values

    def _points(self):
        names = self.picker.names()
        if names is None:
            return None
        table = self.ctx.project.by_name("tables", names[0])
        low, high = self.ctx.x_range
        try:
            x, y, *_ = self.session.fit_data(table, table.column(names[1]) if names[1] else None, table.column(names[2]), low, high)
        except FitTheSigmaError:
            return None
        return (x - self._origin(), y) if len(x) else None

    def _origin(self) -> float:
        column = self.picker.x_column()
        return column.origin if column else 0.0

    def guess(self, only: str | None = None) -> None:
        model, points = self._built(), self._points()
        if model is None or points is None:
            self.ctx.message.emit(tr("There are no points to fit in this range"), "error")
            return
        with np.errstate(all="ignore"):
            values = model.guess(*points)
        for row, value in zip(self.rows, values):
            if (only is None or row.name == only) and math.isfinite(value):
                row.value.set_value(float(f"{value:.5g}"))
        self.preview()

    def clear_start(self) -> None:
        for row in self.rows:
            row.value.set_value(None)
            row.hold.setChecked(False)
            row.low.set_value(None)
            row.high.set_value(None)
        self.preview()

    def preview(self) -> None:
        """Draw the function with the starting values, once they are all there."""
        values = [r.value.value() for r in self.rows]
        model = self._built()
        if model is None or not values or any(v is None for v in values):
            curve = None
        else:
            origin = self._origin()

            def curve(x):
                try:
                    return model(x - origin, *values)
                except FitTheSigmaError:
                    return None
        if curve is not None or self.ctx.preview is not None:
            self.ctx.preview = curve
            self.ctx.preview_changed.emit()

    # fitting

    def current_fit(self) -> Fit | None:
        """The fit selected on the graph, or the latest one of the chosen data."""
        item = self.ctx.item
        if isinstance(item, Graph) and self.ctx.panel < len(item.panels):
            traces = item.panels[self.ctx.panel].traces
            if self.ctx.trace < len(traces) and traces[self.ctx.trace].fit:
                return next((f for f in self.ctx.project.fits if f.id == traces[self.ctx.trace].fit), None)
        table, y = self.picker.table.currentData(), self.picker.y.currentData()
        x = self.picker.x.currentData() or ""
        return next((f for f in reversed(self.ctx.project.fits) if (f.table, f.x, f.y) == (table, x, y)), None)

    def fit_settings(self) -> tuple[str, dict]:
        """The function and the arguments of ``Session.fit`` set in this panel, except data and graph."""
        spec = self.spec()
        key = spec.pop("key")
        model = spec.pop("expression") if key == "custom" else key
        settings: dict = dict(spec)
        start = {r.name: r.value.value() for r in self.rows if r.value.value() is not None and not r.hold.isChecked()}
        hold = {r.name: r.value.value() for r in self.rows if r.hold.isChecked() and r.value.value() is not None}
        limits = {r.name: (r.low.value(), r.high.value()) for r in self.rows
                  if r.low.value() is not None or r.high.value() is not None}
        settings |= {k: v for k, v in (("start", start), ("hold", hold), ("limits", limits)) if v}
        low, high = self.ctx.x_range
        settings |= {k: v for k, v in (("x_min", low), ("x_max", high)) if v is not None}
        if not self.sigma_y.isChecked():
            settings["use_sigma_y"] = False
        if not self.sigma_x.isChecked():
            settings["use_sigma_x"] = False
        if self.simulate.isChecked():
            settings["simulate"] = 500
        if self.band.currentData() != "none":
            settings["band"] = self.band.currentData()
        return model, settings

    def fit_many(self) -> None:
        from fitthesigma.ui.dialogs import FitManyDialog

        if self._built() is None or not any(len(t.columns) > 1 for t in self.ctx.project.tables):
            self.ctx.message.emit(tr("Choose the data to fit first"), "error")
            return
        FitManyDialog(self.ctx, self, self.window()).exec()

    def fit(self) -> None:
        names = self.picker.names()
        if names is None:
            self.ctx.message.emit(tr("Choose the data to fit first"), "error")
            return
        table, x, y = names
        model, settings = self.fit_settings()
        previous = self.current_fit()
        label_ = tr(models.build(self.spec()).label)
        if previous is not None and not self.new_fit.isChecked():
            settings["name"] = previous.name
        graph = self.ctx.item if isinstance(self.ctx.item, Graph) and self.picker.trace() is not None else None
        done = self.ctx.do(self._run, table, x, y, model, label_, previous, graph, settings)
        if done:
            self.clear_start()
            self.ctx.flush()
            self.refresh()

    def _run(self, *args):
        with self.session.group("Fit"):
            result, new_graph = self._run_steps(*args)
        if new_graph:
            self.ctx.open_item.emit(self.ctx.project.by_name("graphs", new_graph).id)
        return result

    def _run_steps(self, table, x, y, model, title, previous, graph, settings):
        new_graph = None
        if graph is None:  # fitting from a table: make the graph too
            existing = self._graph_showing(table, y)
            new_graph = existing or self.session.plot(table, x, y)
            settings["panel"] = 0
            settings["graph"] = new_graph
        else:
            settings["graph"], settings["panel"] = graph.name, self.ctx.panel
        if self.residuals.isChecked():
            settings["residuals"] = True
        result = self.session.fit(table, x, y, model, **settings)
        if previous is not None and settings.get("name") == previous.name:
            automatic = {tr(m.label) for m in [*models.CATALOGUE, models.polynomial(1), models.multi_peak("gauss", 1)]}
            automatic.add(tr("Your formula"))
            stem = previous.name.rstrip("0123456789 ")
            if stem in automatic and stem != title:  # keep names that the user chose
                self.session.rename(previous.name, self.ctx.project.unique_name(title))
        return result, new_graph

    def _graph_showing(self, table: str, y: str) -> str | None:
        column = self.ctx.project.by_name("tables", table).column(y)
        for graph in reversed(self.ctx.project.graphs):
            if graph.panels and any(t.kind == "xy" and t.y == column.id for t in graph.panels[0].traces):
                return graph.name
        return None

    # results

    def _selection_changed(self) -> None:
        self.refresh()
        fit = self.current_fit()
        if fit is not None and not any(r.value.text() for r in self.rows) and fit.model != self.spec():
            self.show_function(fit.model)

    def show_function(self, spec: dict) -> None:
        """Set the controls to a saved function, so that fitting again repeats it."""
        self.model.set_value(spec.get("key"))
        for w, key in ((self.degree, "degree"), (self.shape, "shape"), (self.count, "count"), (self.baseline, "baseline")):
            if key in spec:
                w.set_value(spec[key])
        if "expression" in spec:
            self.expression.set_text(spec["expression"])
        self._model_changed()

    def refresh(self) -> None:
        self.picker.refresh()
        names = self.picker.names()
        if names:
            table = self.ctx.project.by_name("tables", names[0])
            has_y = table.sigma(table.column(names[2])) is not None
            has_x = names[1] is not None and table.sigma(table.column(names[1])) is not None
            self.function.form.setRowVisible(self.sigma_y, has_y)
            self.function.form.setRowVisible(self.sigma_x, has_x)
        fit = self.current_fit()
        self.result.setVisible(fit is not None)
        if fit is not None:
            self.outcome.setText(self._html(fit))

    def _html(self, fit: Fit) -> str:
        from fitthesigma.ui import theme

        t = theme.current
        rows = "".join(
            f"<tr><td style='padding:2px 10px 2px 0'><b>{rich(markup.escape(p.name))}</b></td><td style='padding:2px 0'>"
            f"{html.escape(report.value_text(p))}{' (' + tr('fixed') + ')' if p.fixed else ''}</td></tr>"
            for p in fit.parameters)
        numbers = "".join(f"<tr><td style='padding:1px 10px 1px 0; color:{t.muted}'>{html.escape(tr(k))}</td>"
                          f"<td>{html.escape(v)}</td></tr>" for k, v in report.numbers(fit))
        out = f"<b>{html.escape(fit.name)}</b><table style='margin-top:4px'>{rows}</table>"
        out += f"<table style='margin-top:6px'>{numbers}</table>"
        if sentence := report.verdict(fit):
            out += f"<p>{html.escape(tr(sentence))}</p>"
        if (fit.stats.get("farthest") or 0) > 5:  # a joke, only here: it must not end up in someone's report
            n = format_number(fit.stats["farthest"], 2)
            out += f"<p>{html.escape(tr('What the sigma?! A point is {n}σ away from the curve.', n=n))}</p>"
        notes = [tr(w) for w in fit.warnings]
        if self.session.outdated(fit):
            notes.insert(0, tr("The data changed after this fit. Fit again to update it."))
        if len(fit.parameters) > 1:
            c = np.abs(np.array(report.correlation(fit)))
            strong = [(i, j) for i in range(len(c)) for j in range(i) if np.isfinite(c[i, j]) and c[i, j] > 0.98]
            if strong:
                i, j = strong[0]
                notes.append(tr("{a} and {b} are strongly correlated: their errors are not independent.",
                                a=fit.parameters[j].name, b=fit.parameters[i].name))
        return out + "".join(f"<p style='color:{t.warning}'>{html.escape(n)}</p>" for n in notes)

    def copy(self) -> None:
        if fit := self.current_fit():
            QApplication.clipboard().setText(report.as_text(fit, tr))
            self.ctx.message.emit(tr("Results copied"), "info")

    def annotate(self) -> None:
        fit = self.current_fit()
        if fit is None:
            return
        for graph in self.ctx.project.graphs:
            for index, panel in enumerate(graph.panels):
                if any(t.kind == "fit" and t.fit == fit.id for t in panel.traces):
                    old = next((k for k, a in enumerate(panel.annotations) if a.source == fit.id), None)
                    text = report.as_markup(fit)
                    if old is None:
                        self.ctx.do(self.session.annotate, graph.name, text, 0.05, 0.95, index, source=fit.id)
                    else:
                        self.ctx.do(self.session.edit_annotation, graph.name, old, index, text=text)
                    self.ctx.open_item.emit(graph.id)
                    return
        self.ctx.message.emit(tr("This fit is not drawn on any graph"), "error")

    def to_notes(self) -> None:
        fit = self.current_fit()
        if fit is None:
            return
        notes = self.ctx.project.notes
        name = notes[0].name if notes else self.ctx.do(self.session.new_note, tr("Notes"))
        self.ctx.do(self.session.append_note, name, report.as_text(fit, tr))
        self.ctx.message.emit(tr("Added to {name}", name=name), "info")

