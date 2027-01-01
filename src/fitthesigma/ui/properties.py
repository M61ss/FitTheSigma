"""The Properties tab: settings of whatever is selected."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, QSize, Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fitthesigma.analysis.matrices import MATRIX_OPERATIONS
from fitthesigma.core.model import Graph, Matrix, Note, Script, Table, Trace
from fitthesigma.i18n import tr
from fitthesigma.plotting import colors, markup
from fitthesigma.ui import icons
from fitthesigma.ui.context import Context
from fitthesigma.ui.options import Options
from fitthesigma.ui.widgets import (
    Check,
    Choice,
    ColorButton,
    NumberEdit,
    Section,
    TextEdit,
    button,
    label,
    tool,
)

LINES = (("none", "None"), ("solid", "Solid"), ("dash", "Dashed"), ("dot", "Dotted"), ("dashdot", "Dash-dot"))
MARKERS = (("none", "None"), ("circle", "Circle"), ("square", "Square"), ("triangle", "Triangle"), ("diamond", "Diamond"),
           ("plus", "Plus"), ("cross", "Cross"), ("star", "Star"), ("dot", "Dot"))
SHAPES = (("line", "Line"), ("step", "Steps"), ("bars", "Bars"), ("stems", "Stems"), ("box", "Box plot"))
LEGENDS = (("auto", "Automatic"), ("none", "Hidden"), ("top-left", "Top left"), ("top-right", "Top right"),
           ("bottom-left", "Bottom left"), ("bottom-right", "Bottom right"), ("custom", "Where dragged"))
SIZES = (((85, 65), "One column, 85 mm"), ((150, 105), "Page, 150 mm"), ((180, 100), "Two columns, 180 mm"),
         ((254, 143), "Slide 16:9"))


def translated(options):
    return [(v, tr(text)) for v, text in options]


class Page(QScrollArea):
    """A scrolling column of sections."""

    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx, self.session = ctx, ctx.session
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("side")
        self.column = QVBoxLayout(inner)
        self.column.setContentsMargins(10, 6, 10, 12)
        self.column.setSpacing(2)
        self.setWidget(inner)

    def minimumSizeHint(self) -> QSize:
        """Wide enough for the controls: the panel scrolls down, never sideways."""
        return QSize(self.widget().minimumSizeHint().width() + 14, 120)

    def section(self, title: str, expanded: bool = True) -> Section:
        s = Section(tr(title), expanded)
        self.column.addWidget(s)
        return s


class TablePage(Page):
    def __init__(self, ctx: Context):
        super().__init__(ctx)
        s = self.section("Column")
        self.columns = Choice()
        self.columns.chosen.connect(lambda value: ctx.select(columns=[value]))
        s.row(tr("Column"), self.columns)
        self.name = TextEdit()
        self.name.committed.connect(lambda v: self._set(name=v))
        s.row(tr("Name"), self.name)
        self.unit = TextEdit(placeholder=tr("e.g. m/s"))
        self.unit.committed.connect(lambda v: self._set(unit=v))
        s.row(tr("Unit"), self.unit)
        self.formula = TextEdit(placeholder=tr("e.g. 2*pi*sqrt(L/g)"))
        self.formula.committed.connect(lambda v: self._set(formula=v))
        s.row(tr("Formula"), self.formula)
        self.error = label(role="error")
        s.wide(self.error)
        self.decimals = Choice([(-1, tr("Automatic")), *((i, str(i)) for i in range(11))])
        self.decimals.chosen.connect(lambda v: self._set(decimals=v))
        s.row(tr("Decimals"), self.decimals)
        self.display = Choice(translated((("number", "Number"), ("date", "Date and time"), ("time", "Hours:minutes:seconds"))))
        self.display.setToolTip(tr("Dates and times are seconds: in formulas, t - min(t) is the time from the start"))
        self.display.chosen.connect(lambda v: self._set(display=v))
        s.row(tr("Show as"), self.display)
        self.comment = TextEdit()
        self.comment.committed.connect(lambda v: self._set(comment=v))
        s.row(tr("Comment"), self.comment)

        s = self.section("Uncertainty")
        self.kind = Choice(translated((("none", "None"), ("constant", "Same for all"), ("percent", "Percentage"),
                                       ("column", "From a column"), ("auto", "From the formula"))))
        self.kind.chosen.connect(self._kind_chosen)
        s.row(tr("Type"), self.kind)
        self.amount = NumberEdit()
        self.amount.committed.connect(self._amount)
        self.amount_label = s.row(tr("Value ±"), self.amount)
        self.source = Choice()
        self.source.chosen.connect(lambda v: self._set(uncertainty=v))
        self.source_label = s.row(tr("Column"), self.source)
        s.wide(label(tr("Fits, error bars and calculated columns use it automatically."), "muted"))
        self.column.addStretch()

    def current(self):
        table = self.ctx.item
        if not isinstance(table, Table) or not table.columns:
            return None, None
        column = next((c for i in self.ctx.columns if (c := table.find(i))), table.columns[0])
        return table, column

    def _set(self, **settings) -> None:
        table, column = self.current()
        if column:
            self.ctx.do(self.session.column, table.name, column.name, **settings)
            self.ctx.flush()
            self.refresh()

    def _kind_chosen(self, kind: str) -> None:
        table, column = self.current()
        if column is None:
            return
        if kind == "none":
            self._set(uncertainty=None)
        elif kind == "auto":
            self._set(uncertainty="auto")
        elif kind == "column":
            others = [c.name for c in table.columns if c is not column and not c.is_text]
            if others:
                position = table.columns.index(column)  # an uncertainty usually sits right after its column
                following = [c.name for c in table.columns[position + 1 :] if c.name in others]
                self._set(uncertainty=(following or others)[0])
            else:
                self.ctx.message.emit(tr("Add a column with the uncertainties first"), "error")
                self.refresh()
        else:
            value = self.amount.value() or 1
            self._set(uncertainty=f"{value}%" if kind == "percent" else value)

    def _amount(self, value) -> None:
        self._set(uncertainty=f"{value}%" if self.kind.currentData() == "percent" else value)

    def refresh(self) -> None:
        table, column = self.current()
        self.setEnabled(column is not None)
        if column is None:
            return
        self.columns.set_options([(c.id, c.name) for c in table.columns])
        self.columns.set_value(column.id)
        self.name.set_text(column.name)
        self.unit.set_text(column.unit)
        self.formula.set_text(column.formula)
        self.error.setText(tr(column.error))
        self.error.setVisible(bool(column.error))
        self.decimals.set_value(column.decimals)
        self.display.set_value(column.display)
        self.comment.set_text(column.comment)
        u = column.uncertainty
        self.kind.set_value(u.kind)
        for w in (self.amount, self.amount_label):
            w.setVisible(u.kind in ("constant", "percent"))
        for w in (self.source, self.source_label):
            w.setVisible(u.kind == "column")
        self.amount_label.setText(tr("Value ±") + (" %" if u.kind == "percent" else ""))
        self.amount.set_value(u.value)
        self.source.set_options([(c.name, c.name) for c in table.columns if c is not column and not c.is_text])
        source = table.find(u.column)
        if source:
            self.source.set_value(source.name)


class AxisForm(QWidget):
    def __init__(self, page: GraphPage, which: str):
        super().__init__()
        self.page, self.which = page, which
        s = Section("")
        s.button.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(s)
        self.label = TextEdit(placeholder=tr("Automatic"))
        self.label.setToolTip(tr("x^2, V_{max}, \\alpha and *italic* work here. A single space hides the label."))
        self.label.committed.connect(lambda v: self._set(label=v))
        s.row(tr("Label"), self.label)
        self.min, self.max = NumberEdit(placeholder=tr("Automatic")), NumberEdit(placeholder=tr("Automatic"))
        self.min.committed.connect(lambda v: self._set(min=v))
        self.max.committed.connect(lambda v: self._set(max=v))
        s.row(tr("From"), self.min)
        s.row(tr("To"), self.max)
        self.scale = Choice(translated((("linear", "Linear"), ("log", "Logarithmic"))))
        self.scale.chosen.connect(lambda v: self._set(scale=v))
        s.row(tr("Scale"), self.scale)
        self.ticks = Choice(translated((("in", "Inside"), ("out", "Outside"), ("both", "Both sides"), ("none", "None"))))
        self.ticks.chosen.connect(lambda v: self._set(ticks=v))
        s.row(tr("Ticks"), self.ticks)
        self.grid, self.mirror, self.reversed = Check(tr("Grid")), Check(tr("Repeat on the opposite side")), Check(tr("Reversed"))
        self.numbers = Check(tr("Numbers"))
        for key, w in (("numbers", self.numbers), ("grid", self.grid), ("mirror", self.mirror), ("reversed", self.reversed)):
            w.chosen.connect(lambda v, k=key: self._set(**{k: v}))
            s.wide(w)

    def _set(self, **settings) -> None:
        graph = self.page.graph()
        if graph:
            self.page.ctx.do(self.page.session.axis, graph.name, self.which, self.page.axis_panel(self.which), **settings)

    def refresh(self, axis, kind: str) -> None:
        self.label.set_text(axis.label)
        for w in (self.min, self.max):
            w.set_kind(kind)
        self.min.set_value(axis.min)
        self.max.set_value(axis.max)
        self.scale.set_value(axis.scale)
        self.ticks.set_value(axis.ticks)
        self.numbers.set_value(axis.numbers)
        self.grid.set_value(axis.grid)
        self.mirror.set_value(axis.mirror)
        self.reversed.set_value(axis.reversed)


class GraphPage(Page):
    def __init__(self, ctx: Context):
        super().__init__(ctx)
        s = self.section("Data on this panel")
        self.traces = QListWidget()
        self.traces.setMinimumHeight(84)
        self.traces.setMaximumHeight(150)
        self.traces.setAccessibleName(tr("Data on this panel"))
        self.traces.currentRowChanged.connect(lambda row: row >= 0 and ctx.select(trace=row))
        self.traces.itemChanged.connect(self._visibility)
        s.wide(self.traces)
        row = QHBoxLayout()
        row.addWidget(button(tr("Data…"), self._add_data, "plus", tip=tr("Add data")))
        row.addWidget(button(tr("Function…"), self._add_function, "plus", tip=tr("Add function")))
        row.addStretch()
        row.addWidget(tool("delete", tr("Remove from the graph"), self._remove))
        s.wide(row)

        self.look = s = self.section("Appearance")
        self.name = TextEdit(placeholder=tr("Automatic"))
        self.name.committed.connect(lambda v: self._style(label=v))
        s.row(tr("Legend text"), self.name)
        self.expression = TextEdit()
        self.expression.committed.connect(lambda v: self._style(expression=v))
        s.row(tr("Function"), self.expression)
        self.color = ColorButton()
        self.color.chosen.connect(lambda v: self._style(color=v))
        s.row(tr("Colour"), self.color)
        self.shape = Choice(translated(SHAPES))
        self.shape.chosen.connect(self._shape)
        s.row(tr("Draw as"), self.shape)
        self.marker = Choice(translated(MARKERS))
        self.marker.chosen.connect(lambda v: self._style(marker=v))
        s.row(tr("Marker"), self.marker)
        self.marker_size = NumberEdit(required=True)
        self.marker_size.committed.connect(lambda v: self._style(marker_size=min(max(v, 0.5), 50)))
        s.row(tr("Marker size"), self.marker_size)
        self.line = Choice(translated(LINES))
        self.line.chosen.connect(lambda v: self._style(line=v))
        s.row(tr("Line"), self.line)
        self.line_width = NumberEdit(required=True)
        self.line_width.committed.connect(lambda v: self._style(line_width=min(max(v, 0.1), 30)))
        s.row(tr("Line width"), self.line_width)
        self.axis = Choice(translated((("left", "Left"), ("right", "Right"))))
        self.axis.chosen.connect(lambda v: self._style(axis=v))
        s.row(tr("Vertical axis"), self.axis)
        self.factor, self.offset = NumberEdit(required=True), NumberEdit(required=True)
        for key, w, title in (("factor", self.factor, "Multiply y by"), ("offset", self.offset, "Shift y by")):
            w.committed.connect(lambda v, k=key: self._style(**{k: v}))
            w.setToolTip(tr("Only the drawing moves: data and fits stay the same"))
            s.row(tr(title), w)
        self.band = Choice(translated((("none", "None"), ("confidence", "Confidence (curve)"), ("prediction", "Prediction (points)"))))
        self.band.chosen.connect(lambda v: self._style(band=v))
        s.row(tr("Band"), self.band)
        self.level = Choice(((0.6827, "68.3%"), (0.9, "90%"), (0.95, "95%"), (0.9973, "99.7%")))
        self.level.chosen.connect(lambda v: self._style(band_level=v))
        s.row(tr("Band level"), self.level)
        self.open, self.fill = Check(tr("Hollow markers")), Check(tr("Fill to zero"))
        self.y_errors, self.x_errors = Check(tr("Error bars on y")), Check(tr("Error bars on x"))
        self.in_range, self.in_legend = Check(tr("Only in the fitted range")), Check(tr("Show in the legend"))
        self.checks = {"marker_open": self.open, "fill": self.fill, "y_errors": self.y_errors, "x_errors": self.x_errors,
                       "fit_range_only": self.in_range, "in_legend": self.in_legend}
        for key, w in self.checks.items():
            w.chosen.connect(lambda v, k=key: self._style(**{k: v}))
            s.wide(w)

        self.image = s = self.section("Image")
        self.colormap = Choice([(k, k) for k in colors.COLORMAPS] + [("-" + k, k + " " + tr("reversed")) for k in colors.COLORMAPS])
        self.colormap.chosen.connect(lambda v: self._style(colormap=v))
        s.row(tr("Colours"), self.colormap)
        self.z_min, self.z_max = NumberEdit(placeholder=tr("Automatic")), NumberEdit(placeholder=tr("Automatic"))
        self.z_min.committed.connect(lambda v: self._style(z_min=v))
        self.z_max.committed.connect(lambda v: self._style(z_max=v))
        s.row(tr("From"), self.z_min)
        s.row(tr("To"), self.z_max)
        self.contours = NumberEdit(integer=True, required=True)
        self.contours.committed.connect(lambda v: self._style(contours=int(min(max(v, 0), 50))))
        s.row(tr("Contour lines"), self.contours)
        self.surface = Check(tr("Surface in space"))
        self.surface.chosen.connect(lambda v: self._style(surface=v, line="solid" if v else "none"))
        s.wide(self.surface)
        self.mesh = Check(tr("Mesh on the surface"))
        self.mesh.chosen.connect(lambda v: self._style(line="solid" if v else "none"))
        s.wide(self.mesh)
        self.azimuth, self.elevation = NumberEdit(required=True), NumberEdit(required=True)
        for key, w, title in (("azimuth", self.azimuth, "Turned by (°)"), ("elevation", self.elevation, "Seen from above by (°)")):
            w.committed.connect(lambda v, k=key: self._panel(**{k: v}))
            w.setToolTip(tr("You can also drag the surface to turn it"))
            s.row(tr(title), w)
        self.show_image, self.z_log, self.colorbar = Check(tr("Colour the values")), Check(tr("Logarithmic")), Check(tr("Colour bar"))
        self.image_checks = {"show_image": self.show_image, "z_log": self.z_log, "colorbar": self.colorbar}
        for key, w in self.image_checks.items():
            w.chosen.connect(lambda v, k=key: self._style(**{k: v}))
            s.wide(w)

        self.axes_section = s = self.section("Axes")
        self.axes = QTabWidget()
        self.axis_forms = {}
        for which, title in (("x", "x"), ("left", tr("Left")), ("right", tr("Right"))):
            self.axis_forms[which] = AxisForm(self, which)
            self.axes.addTab(self.axis_forms[which], title)
        s.wide(self.axes)

        s = self.section("Panel")
        self.title = TextEdit()
        self.title.committed.connect(lambda v: self._panel(title=v))
        s.row(tr("Title"), self.title)
        self.legend = Choice(translated(LEGENDS))
        self.legend.chosen.connect(lambda v: self._panel(legend=v))
        s.row(tr("Legend"), self.legend)
        self.legend_frame = Check(tr("Frame around the legend"))
        self.legend_frame.chosen.connect(lambda v: self._panel(legend_frame=v))
        s.wide(self.legend_frame)
        self.letter = TextEdit(placeholder="a)")
        self.letter.committed.connect(lambda v: self._panel(letter=v))
        s.row(tr("Letter"), self.letter)

        self.figure_section = s = self.section("Figure")
        self.preset = Choice([(None, tr("Other")), *((v, tr(t)) for v, t in SIZES)])
        self.preset.chosen.connect(lambda v: v and self._figure(width=v[0], height=v[1]))
        s.row(tr("Size"), self.preset)
        self.fields = {}
        for key, title in (("width", "Width (mm)"), ("height", "Height (mm)"), ("font_size", "Text size (pt)")):
            w = NumberEdit(required=True)
            w.committed.connect(lambda v, k=key: self._figure(**{k: v}))
            s.row(tr(title), w)
            self.fields[key] = w
        self.font = Choice((f, f) for f in ("Arial", "Times New Roman", "Georgia", "Verdana", "Courier New"))
        self.font.chosen.connect(lambda v: self._figure(font=v))
        s.row(tr("Font"), self.font)
        self.rows = Choice((i, str(i)) for i in range(1, 9))
        self.cols = Choice((i, str(i)) for i in range(1, 9))
        for w in (self.rows, self.cols):
            w.chosen.connect(self._layout)
        s.row(tr("Rows of panels"), self.rows)
        s.row(tr("Columns of panels"), self.cols)
        self.share_x = Check(tr("Panels share the x axis"))
        self.share_x.chosen.connect(lambda v: self._figure(share_x=v))
        s.wide(self.share_x)
        self.column.addStretch()

    # access

    def graph(self) -> Graph | None:
        return self.ctx.item if isinstance(self.ctx.item, Graph) else None

    def panel(self):
        graph = self.graph()
        return graph.panels[min(self.ctx.panel, len(graph.panels) - 1)] if graph and graph.panels else None

    def trace(self) -> Trace | None:
        panel = self.panel()
        return panel.traces[self.ctx.trace] if panel and self.ctx.trace < len(panel.traces) else None

    def axis_panel(self, which: str) -> int:
        """Index of the panel whose axis is edited: shared x axes belong to the lowest panel."""
        graph, panel = self.graph(), self.panel()
        owner = graph.x_owner(panel) if which == "x" else panel
        return next(i for i, p in enumerate(graph.panels) if p is owner)

    def show_section(self, name: str) -> None:
        if name in self.axis_forms:
            self.axes.setCurrentWidget(self.axis_forms[name])
            self.axes_section.button.setChecked(True)
            self.ensureWidgetVisible(self.axes_section)
            self.axis_forms[name].label.setFocus()
        else:
            self.ensureWidgetVisible(self.figure_section if name == "figure" else self.look)

    # changes

    def _style(self, **settings) -> None:
        if self.trace():
            self.ctx.do(self.session.style, self.graph().name, self.ctx.trace, self.ctx.panel, **settings)
            self.ctx.flush()

    def _shape(self, shape: str) -> None:
        trace, extra = self.trace(), {}
        if shape == "step" and trace.line == "none":
            extra = {"line": "solid"}
        if shape == "bars":
            extra = {"marker": "none", "line": "none"}
        elif shape == "box":
            extra = {"marker": "circle", "line": "none"}
        elif trace.shape == "bars":
            extra = {"marker": "circle"} if shape != "step" else {"line": "solid"}
        self._style(shape=shape, **extra)

    def _panel(self, **settings) -> None:
        if self.graph():
            self.ctx.do(self.session.panel, self.graph().name, self.ctx.panel, **settings)

    def _figure(self, **settings) -> None:
        if self.graph():
            self.ctx.do(self.session.graph, self.graph().name, **settings)
            self.ctx.flush()
            self.refresh()

    def _layout(self) -> None:
        if self.graph():
            self.ctx.do(self.session.layout, self.graph().name, self.rows.currentData(), self.cols.currentData())
            self.ctx.flush()
            self.refresh()

    def _visibility(self, item: QListWidgetItem) -> None:
        row, visible = self.traces.row(item), item.checkState() == Qt.CheckState.Checked
        panel = self.panel()
        if panel and row < len(panel.traces) and panel.traces[row].visible != visible:
            self.ctx.do(self.session.style, self.graph().name, row, self.ctx.panel, visible=visible)

    def _remove(self) -> None:
        if self.trace():
            self.ctx.do(self.session.remove_trace, self.graph().name, self.ctx.trace, self.ctx.panel)
            self.ctx.select(trace=max(0, self.ctx.trace - 1))

    def _add_data(self) -> None:
        from fitthesigma.ui.dialogs import PlotDialog

        if self.graph():
            PlotDialog(self.ctx, self.window(), graph=self.graph().name, panel=self.ctx.panel).exec()

    def _add_function(self) -> None:
        from fitthesigma.ui.dialogs import ask_text

        text = ask_text(self, tr("Add function"), tr("Function of x, for example 2*x + 1"))
        if text and self.graph():
            self.ctx.do(self.session.plot_function, text, self.graph().name, self.ctx.panel)

    # display

    def refresh(self) -> None:
        graph, panel, trace = self.graph(), self.panel(), self.trace()
        self.setEnabled(panel is not None)
        if panel is None:
            return
        source = self.ctx.session.source
        with QSignalBlocker(self.traces):
            self.traces.clear()
            for t in panel.traces:
                text = markup.plain(source.label(t)) or tr("(no data)")
                item = QListWidgetItem(icons.icon({"image": "matrix", "fit": "fit", "function": "formula"}.get(t.kind, "graph"),
                                                  colors.resolve(t.color, icons.theme.current.dark)), text)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if t.visible else Qt.CheckState.Unchecked)
                item.setToolTip(tr("Untick to hide"))
                self.traces.addItem(item)
            if trace:
                self.traces.setCurrentRow(self.ctx.trace)
        self.look.setVisible(trace is not None and trace.kind != "image")
        self.image.setVisible(trace is not None and trace.kind == "image")
        if trace and trace.kind == "image":
            self.colormap.set_value(trace.colormap)
            self.z_min.set_value(trace.z_min)
            self.z_max.set_value(trace.z_max)
            self.contours.set_value(trace.contours)
            for key, w in self.image_checks.items():
                w.set_value(getattr(trace, key))
            self.surface.set_value(trace.surface)
            self.mesh.set_value(trace.line != "none")
            self.azimuth.set_value(round(panel.azimuth, 1))
            self.elevation.set_value(round(panel.elevation, 1))
            for w in (self.mesh, self.azimuth, self.elevation):
                self.image.form.setRowVisible(w, trace.surface)
            self.image.form.setRowVisible(self.show_image, not trace.surface)
        elif trace:
            curve = trace.kind in ("fit", "function")
            form, data = self.look.form, None if curve else source.series(trace)
            for w, shown in ((self.expression, trace.kind == "function"), (self.shape, not curve), (self.marker, not curve),
                             (self.marker_size, not curve and trace.marker != "none"),
                             (self.line_width, curve or trace.line != "none" or trace.shape in ("stems", "box")),
                             (self.band, trace.kind == "fit"), (self.level, trace.kind == "fit" and trace.band != "none"),
                             (self.open, not curve and trace.marker not in ("none", "plus", "cross", "dot")),
                             (self.fill, not curve and trace.shape in ("line", "step")),
                             (self.factor, trace.kind != "residuals"), (self.offset, trace.kind != "residuals"),
                             (self.y_errors, bool(data and data.sy is not None and trace.shape != "box")),
                             (self.x_errors, bool(data and data.sx is not None and trace.shape != "box")), (self.in_range, trace.kind == "fit"),
                             (self.line, curve or trace.shape in ("line", "step"))):
                form.setRowVisible(w, shown)
            self.name.set_text(trace.label)
            self.name.setPlaceholderText(markup.plain(source.label(trace)))
            self.expression.set_text(trace.expression)
            self.color.set_value(trace.color)
            self.shape.set_value(trace.shape)
            self.marker.set_value(trace.marker)
            self.marker_size.set_value(trace.marker_size)
            self.line.set_value(trace.line)
            self.line_width.set_value(trace.line_width)
            self.axis.set_value(trace.axis)
            self.factor.set_value(trace.factor)
            self.offset.set_value(trace.offset)
            self.band.set_value(trace.band)
            self.level.set_value(trace.band_level)
            for key, w in self.checks.items():
                w.set_value(getattr(trace, key))
        for which, form in self.axis_forms.items():
            owner = graph.panels[self.axis_panel(which)]
            shown = [t for t in owner.traces if which == "x" or t.axis == which]
            form.refresh(owner.axis(which), source.axis_kind(shown, "x" if which == "x" else "y"))
        self.axes.setTabVisible(2, any(t.axis == "right" for t in panel.traces))
        self.title.set_text(panel.title)
        self.legend.set_value(panel.legend)
        self.legend_frame.set_value(panel.legend_frame)
        self.letter.set_text(panel.letter)
        for key, w in self.fields.items():
            w.set_value(getattr(graph, key))
        self.preset.set_value(next((v for v, _ in SIZES if v == (graph.width, graph.height)), None))
        if not self.font.set_value(graph.font):
            self.font.addItem(graph.font, graph.font)
            self.font.set_value(graph.font)
        self.rows.set_value(graph.rows)
        self.cols.set_value(graph.columns)
        self.share_x.set_value(graph.share_x)


class MatrixPage(Page):
    def __init__(self, ctx: Context):
        super().__init__(ctx)
        s = self.section("Matrix")
        self.size = label(role="muted")
        s.row(tr("Size"), self.size)
        self.fields = {}
        for key, title in (("x_label", "Label of x"), ("y_label", "Label of y"), ("z_label", "Label of values")):
            w = TextEdit()
            w.committed.connect(lambda v, k=key: self._set(**{k: v}))
            s.row(tr(title), w)
            self.fields[key] = w
        for key, title in (("x0", "First x"), ("dx", "Step in x"), ("y0", "First y"), ("dy", "Step in y")):
            w = NumberEdit(required=True)
            w.committed.connect(lambda v, k=key: self._set(**{k: v}))
            s.row(tr(title), w)
            self.fields[key] = w
        s = self.section("Profile")
        self.along = Choice(translated((("x", "Along x"), ("y", "Along y"))))
        self.at = NumberEdit(placeholder=tr("Average of all lines"))
        s.row(tr("Direction"), self.along)
        s.row(tr("At"), self.at)
        s.wide(button(tr("Extract profile"), self._profile))
        self.operation_section = s = self.section("Operation")
        self.operation = Choice((op.key, tr(op.label)) for op in MATRIX_OPERATIONS.values())
        self.operation.setAccessibleName(tr("Operation"))
        self.operation.setMaxVisibleItems(20)
        self.operation.chosen.connect(self._operation_changed)
        s.wide(self.operation)
        self.help = label(role="muted")
        s.wide(self.help)
        self.options = Options(s.form)
        self.plot = Check(tr("Plot the result"), True)
        s.wide(self.plot)
        s.wide(button(tr("Calculate"), self._calculate, "analysis", primary=True))
        self.column.addStretch()
        self._operation_changed()

    def choose(self, key: str) -> None:
        self.operation.set_value(key)
        self._operation_changed()
        self.ensureWidgetVisible(self.operation_section)

    def _operation_changed(self) -> None:
        op = MATRIX_OPERATIONS[self.operation.currentData()]
        self.help.setText(tr(op.help))
        self.help.setVisible(bool(op.help))
        self.options.show(op.params)

    def _calculate(self) -> None:
        name = self.ctx.do(self.session.transform, self.ctx.item.name, self.operation.currentData(), **self.options.values())
        if name:
            graph = self.ctx.do(self.session.plot_matrix, name) if self.plot.isChecked() else None
            section, name = ("graphs", graph) if graph else ("matrices", name)
            self.ctx.open_item.emit(self.ctx.project.by_name(section, name).id)

    def _set(self, **settings) -> None:
        if isinstance(self.ctx.item, Matrix):
            self.ctx.do(self.session.matrix, self.ctx.item.name, **settings)
            self.ctx.flush()
            self.refresh()

    def _profile(self) -> None:
        name = self.ctx.do(self.session.profile, self.ctx.item.name, self.along.currentData(), self.at.value())
        if name:
            table = self.ctx.project.by_name("tables", name)
            graph = self.ctx.do(self.session.plot, name, table.columns[0].name, table.columns[1].name, "line")
            self.ctx.open_item.emit(self.ctx.project.by_name("graphs", graph).id)

    def refresh(self) -> None:
        m = self.ctx.item
        if not isinstance(m, Matrix):
            return
        self.size.setText(f"{m.values.shape[1]} × {m.values.shape[0]}")
        for key, w in self.fields.items():
            (w.set_value if isinstance(w, NumberEdit) else w.set_text)(getattr(m, key))


class Properties(QWidget):
    """Shows the page that suits the active document."""

    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        self.pages = {Table: TablePage(ctx), Graph: GraphPage(ctx), Matrix: MatrixPage(ctx)}
        self.empty = label(tr("Open a table or a graph to see its settings."), "muted")
        self.empty.setContentsMargins(14, 14, 14, 14)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.empty)
        for page in self.pages.values():
            layout.addWidget(page)
        ctx.selection.connect(self.refresh)
        ctx.changed.connect(self.refresh)
        self.refresh()

    @property
    def graph_page(self) -> GraphPage:
        return self.pages[Graph]

    def refresh(self) -> None:
        item = self.ctx.item
        page = self.pages.get(type(item))
        self.empty.setVisible(page is None)
        self.empty.setText(tr("Text has no settings.") if isinstance(item, (Note, Script)) else
                           tr("Open a table or a graph to see its settings."))
        for p in self.pages.values():
            p.setVisible(p is page)
        if page:
            page.refresh()



