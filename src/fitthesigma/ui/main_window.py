"""The main window: documents in the middle, panels around them."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QToolBar,
    QWidget,
)

from fitthesigma import APP_NAME, REPOSITORY, i18n
from fitthesigma.analysis.matrices import MATRIX_OPERATIONS
from fitthesigma.analysis.operations import OPERATIONS
from fitthesigma.core.model import Fit, Graph, Matrix, Note, Script, Table
from fitthesigma.examples import EXAMPLES
from fitthesigma.i18n import tr
from fitthesigma.io.readers import FILTERS
from fitthesigma.ui import dialogs, icons, recovery, theme
from fitthesigma.ui.analysis_panel import AnalysisPanel
from fitthesigma.ui.browser import ICONS, Browser
from fitthesigma.ui.console import Console
from fitthesigma.ui.context import Context
from fitthesigma.ui.fit_panel import FitPanel
from fitthesigma.ui.graph_editor import GraphEditor
from fitthesigma.ui.measuring import InstrumentDialog, MeasureBar
from fitthesigma.ui.properties import Properties
from fitthesigma.ui.table_editor import TableEditor
from fitthesigma.ui.text_editors import MatrixEditor, NoteEditor, ScriptEditor
from fitthesigma.ui.welcome import Welcome
from fitthesigma.ui.widgets import NumberEdit, label, popup, tool


class Banner(QFrame):
    """A short message over the documents. Errors stay longer."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("banner")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        close = tool("close", tr("Close"), self.hide)
        close.setIcon(icons.icon("close", theme.current.panel))
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 8, 8, 8)
        row.addWidget(self.text, 1)
        row.addWidget(close)
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, text: str, level: str) -> None:
        self.text.setText(text)
        self.setAccessibleName(text)
        self.place()
        self.show()
        self.raise_()
        self.timer.start(9000 if level == "error" else 4000)

    def place(self) -> None:
        parent = self.parentWidget()
        width = min(560, parent.width() - 40)
        self.setFixedWidth(max(width, 200))
        self.setFixedHeight(max(self.layout().heightForWidth(self.width()), 40))
        self.move((parent.width() - self.width()) // 2, parent.height() - self.height() - 18)


class Workspace(QSplitter):
    """Two groups of tabs side by side. A group with no tabs is hidden."""

    def __init__(self, ctx: Context, make_editor):
        super().__init__(Qt.Orientation.Horizontal)
        self.ctx, self.make_editor = ctx, make_editor
        self.setChildrenCollapsible(False)
        self.stale: set[str] = set()
        self.groups = []
        for _ in range(2):
            tabs = QTabWidget()
            tabs.setObjectName("documents")
            tabs.setDocumentMode(True)
            tabs.setMovable(True)
            tabs.tabBar().setDrawBase(False)
            tabs.setIconSize(QSize(16, 16))
            tabs.currentChanged.connect(lambda i, t=tabs: self._shown(t))
            tabs.tabBarClicked.connect(lambda i, t=tabs: i >= 0 and self._activate(t.widget(i)))
            tabs.tabBar().setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tabs.tabBar().customContextMenuRequested.connect(lambda p, t=tabs: self._menu(t, p))
            tabs.hide()
            self.addWidget(tabs)
            self.groups.append(tabs)
        QApplication.instance().focusChanged.connect(self._focus_changed)

    def editors(self):
        for tabs in self.groups:
            for i in range(tabs.count()):
                yield tabs, i, tabs.widget(i)

    def editor(self, item_id: str):
        return next((e for _, _, e in self.editors() if e.item_id == item_id), None)

    def _activate(self, editor) -> None:
        if editor is not None:
            editor.publish_selection()

    def _focus_changed(self, old, new) -> None:
        widget = new
        while widget is not None and widget is not self:
            if hasattr(widget, "item_id"):
                self._activate(widget)
                return
            widget = widget.parentWidget()

    def _shown(self, tabs) -> None:
        editor = tabs.currentWidget()
        if editor is not None:
            if editor.item_id in self.stale:
                self.stale.discard(editor.item_id)
                editor.refresh()
            self._activate(editor)

    def open(self, item_id: str) -> None:
        for tabs, i, editor in self.editors():
            if editor.item_id == item_id:
                tabs.setCurrentIndex(i)
                self._activate(editor)
                return
        item = self.ctx.project.get(item_id)
        editor = self.make_editor(item)
        if editor is None:
            return
        # Graphs go to the right of the data they show, so both stay in sight.
        side = 1 if isinstance(item, Graph) else 0
        tabs = self.groups[side]
        index = self._add_tab(tabs, editor, icons.icon(ICONS[type(item)], theme.current.muted), item.name)
        self._arrange()
        tabs.setCurrentIndex(index)
        self._activate(editor)

    def _add_tab(self, tabs, editor, icon, text: str) -> int:
        index = tabs.addTab(editor, icon, text)
        close = tool("close", tr("Close"), lambda: self._close_editor(editor))
        close.setIcon(icons.icon("close", theme.current.muted))
        close.setIconSize(QSize(12, 12))
        close.setStyleSheet("padding: 2px;")
        tabs.tabBar().setTabButton(index, QTabBar.ButtonPosition.RightSide, close)
        return index

    def _close_editor(self, editor) -> None:
        for tabs, i, other in self.editors():
            if other is editor:
                self.close_tab(tabs, i)
                return

    def _arrange(self) -> None:
        before = [t.isVisible() for t in self.groups]
        for tabs in self.groups:
            tabs.setVisible(tabs.count() > 0)
        if all(t.count() for t in self.groups) and not all(before):
            total = max(self.width(), 600)
            self.setSizes([int(total * 0.4), int(total * 0.6)])

    def count(self) -> int:
        return sum(t.count() for t in self.groups)

    def close_tab(self, tabs, index: int) -> None:
        editor = tabs.widget(index)
        if hasattr(editor, "store"):
            editor.store()
        tabs.removeTab(index)
        editor.deleteLater()
        self._arrange()
        remaining = next((t.currentWidget() for t in self.groups if t.count()), None)
        if remaining is not None:
            self._activate(remaining)
        else:
            self.ctx.select(item="")

    def close_all(self) -> None:
        for tabs in self.groups:
            while tabs.count():
                self.close_tab(tabs, 0)

    def move_across(self, tabs, index: int) -> None:
        other = self.groups[1 - self.groups.index(tabs)]
        editor, icon, text = tabs.widget(index), tabs.tabIcon(index), tabs.tabText(index)
        tabs.removeTab(index)
        other.setCurrentIndex(self._add_tab(other, editor, icon, text))
        self._arrange()

    def _menu(self, tabs, position) -> None:
        index = tabs.tabBar().tabAt(position)
        if index < 0:
            return
        menu = QMenu(self)
        menu.addAction(icons.icon("split"), tr("Move to the other side"), lambda: self.move_across(tabs, index))
        menu.addSeparator()
        menu.addAction(tr("Close"), lambda: self.close_tab(tabs, index))
        menu.addAction(tr("Close all"), self.close_all)
        popup(menu, tabs.tabBar().mapToGlobal(position))

    def refresh(self) -> None:
        for tabs in self.groups:
            for i in reversed(range(tabs.count())):
                editor = tabs.widget(i)
                item = self.ctx.project.get(editor.item_id)
                if item is None:
                    if hasattr(editor, "timer"):
                        editor.timer.stop()
                    tabs.removeTab(i)
                    editor.deleteLater()
                    continue
                if tabs.tabText(i) != item.name:
                    tabs.setTabText(i, item.name)
                if tabs.currentWidget() is editor:
                    editor.refresh()
                else:
                    self.stale.add(editor.item_id)
        self._arrange()


class MainWindow(QMainWindow):
    rebuild = Signal()  # language or theme changed: make a new window over the same project

    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx, self.session = ctx, ctx.session
        self.setAcceptDrops(True)
        self.setMinimumSize(880, 560)
        self.resize(1440, 880)
        self.setDockOptions(QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowTabbedDocks)

        self.stack = QStackedWidget()
        self.workspace = Workspace(ctx, self._make_editor)
        self.stack.addWidget(self.workspace)
        self.welcome: Welcome | None = None
        self.setCentralWidget(self.stack)
        self.banner = Banner(self.stack)

        self.console = Console(ctx)
        self.properties = Properties(ctx)
        self.fit_panel = FitPanel(ctx)
        self.analysis = AnalysisPanel(ctx)
        self.side = QTabWidget()
        self.side.setObjectName("side")
        self.side.setDocumentMode(True)
        self.side.tabBar().setDrawBase(False)
        for widget, title in ((self.properties, "Properties"), (self.fit_panel, "Fit"), (self.analysis, "Analysis")):
            self.side.addTab(widget, tr(title))
        self.browser = Browser(ctx)
        area = Qt.DockWidgetArea
        self.docks = {
            "project": self._dock("project", tr("Project"), self.browser, area.LeftDockWidgetArea),
            "side": self._dock("side", tr("Tools"), self.side, area.RightDockWidgetArea),
            "console": self._dock("console", tr("Console"), self.console, area.BottomDockWidgetArea),
        }
        self.setCorner(Qt.Corner.BottomRightCorner, area.RightDockWidgetArea)
        self.setCorner(Qt.Corner.BottomLeftCorner, area.LeftDockWidgetArea)
        self.resizeDocks([self.docks["project"], self.docks["side"]], [200, 330], Qt.Orientation.Horizontal)
        self.resizeDocks([self.docks["console"]], [150], Qt.Orientation.Vertical)
        self.docks["console"].hide()

        self._menus()
        self._toolbar()
        ctx.message.connect(self.banner.show_message)
        ctx.open_item.connect(self.open_item)
        ctx.changed.connect(self.refresh)
        ctx.selection.connect(self._update_actions)
        self.recovery_timer = QTimer(self, interval=60_000)
        self.recovery_timer.timeout.connect(self._autosave)
        self.recovery_timer.start()
        settings = ctx.settings
        if settings["geometry"]:
            self.restoreGeometry(QByteArray.fromHex(settings["geometry"].encode()))
        if settings["state"]:
            self.restoreState(QByteArray.fromHex(settings["state"].encode()))
        self.measure_bar.refresh()  # the saved state knows nothing of what is being measured now
        self.refresh()

    # construction

    def _dock(self, key: str, title: str, widget: QWidget, area) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(key)
        dock.setWidget(widget)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable | QDockWidget.DockWidgetFeature.DockWidgetMovable)
        if key != "console":
            dock.setTitleBarWidget(QWidget())  # these panels speak for themselves
        self.addDockWidget(area, dock)
        return dock

    def _action(self, menu: QMenu, text: str, slot, shortcut=None, icon: str = "", key: str = "") -> QAction:
        action = QAction(tr(text), self)
        if icon:
            action.setIcon(icons.icon(icon))
        if shortcut is not None:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(lambda: slot())
        menu.addAction(action)
        self.actions_[key or text] = action
        return action

    def _menus(self) -> None:
        self.actions_: dict[str, QAction] = {}
        bar, a, standard = self.menuBar(), self._action, QKeySequence.StandardKey

        m = self.menu_file = bar.addMenu(tr("&File"))
        a(m, "New project", self.new_project, standard.New, "new")
        a(m, "Open project…", self.open_project, standard.Open, "open")
        self.recent_menu = m.addMenu(tr("Recent projects"))
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        m.addSeparator()
        a(m, "Save", self.save, standard.Save, "save")
        a(m, "Save as…", self.save_as, "Ctrl+Shift+S")
        m.addSeparator()
        a(m, "Import data…", self.import_data, "Ctrl+I", "import")
        a(m, "Import text with options…", self.import_text)
        a(m, "Export…", self.export, "Ctrl+E", "export")
        m.addSeparator()
        a(m, "Quit", self.close, "Ctrl+Q")

        m = bar.addMenu(tr("&Edit"))
        a(m, "Undo", self.undo, standard.Undo, "undo")
        a(m, "Redo", self.redo, "Ctrl+Y", "redo")
        m.addSeparator()
        a(m, "Rename", self.browser.rename_current)
        a(m, "Duplicate", lambda: self.ctx.item and self.ctx.do(self.session.duplicate, self.ctx.item.name))
        a(m, "Delete", lambda: self.ctx.item and self.browser.delete(self.ctx.item), icon="delete", key="Delete item")

        m = bar.addMenu(tr("&Data"))
        a(m, "New table", self.new_table, "Ctrl+T", "table")
        a(m, "Add column", lambda: self._table_do("add_column"), icon="plus")
        a(m, "Add calculated column…", lambda: self._table_do("add_formula"), "Ctrl+Shift+F", "formula")
        a(m, "Matrix from columns…", self.new_matrix, icon="matrix")
        a(m, "Read from an instrument…", self.read_instrument, icon="import")
        m.addSeparator()
        a(m, "New note", self.new_note, icon="note")

        m = bar.addMenu(tr("&Graph"))
        a(m, "New graph…", self.new_graph, "Ctrl+G", "graph")
        a(m, "Add data…", self.properties.graph_page._add_data)
        a(m, "Add function…", self.properties.graph_page._add_function)
        a(m, "Add text…", lambda: self._graph_do(lambda v: v.add_text(self.ctx.panel)), icon="text")
        a(m, "Stack curves…", self.stack_curves)
        a(m, "Measure with cursors", lambda: self._editor(GraphEditor).set_mode("cursors"), "Ctrl+J", "cursors")
        m.addSeparator()
        a(m, "Show all data", lambda: self._graph_do(lambda v: v.autoscale()), "Ctrl+0", "autoscale")
        a(m, "Copy as picture", lambda: self._graph_do(lambda v: v.copy_picture()), "Ctrl+Shift+C")

        m = bar.addMenu(tr("&Analysis"))
        a(m, "Fit a function", lambda: self.show_tool(self.fit_panel), "Ctrl+F", "fit")
        a(m, "Fit several curves…", self.fit_panel.fit_many, "Ctrl+M", "fit")
        a(m, "Uncertainty calculator", self.uncertainty, "Ctrl+U", "calculator")
        m.addSeparator()
        groups: dict[str, QMenu] = {}
        for op in OPERATIONS.values():
            if op.group not in groups:
                groups[op.group] = m.addMenu(tr(op.group))
            a(groups[op.group], op.label, lambda k=op.key: self._operation(k), key=f"op:{op.key}")
        matrices = m.addMenu(tr("Matrices"))
        for op in MATRIX_OPERATIONS.values():
            a(matrices, op.label, lambda k=op.key: self._matrix_operation(k), key=f"matrix:{op.key}")

        m = bar.addMenu(tr("&Scripts"))
        a(m, "New script", self.new_script, icon="script")
        a(m, "Script from the history", self.script_from_history)
        a(m, "Clear console variables", self.console.runner.reset)

        m = bar.addMenu(tr("&View"))
        a(m, "Search a command…", self.search, "Ctrl+K", "search")
        m.addSeparator()
        for key, text, shortcut in (("project", "Project", "Ctrl+1"), ("side", "Tools", "Ctrl+2"), ("console", "Console", "Ctrl+3")):
            action = self.docks[key].toggleViewAction()
            action.setText(tr(text))
            action.setShortcut(QKeySequence(shortcut))
            m.addAction(action)
        m.addSeparator()
        self._choice_menu(m.addMenu(tr("Theme")), "theme", (("system", tr("Same as the system")), ("light", tr("Light")), ("dark", tr("Dark"))))
        self._choice_menu(m.addMenu(tr("Language")), "language", list(i18n.LANGUAGES.items()), i18n.language)
        dark_page = QAction(tr("Dark figures in the dark theme"), self, checkable=True, checked=self.ctx.settings["figure_follows_theme"])
        dark_page.setToolTip(tr("Only on screen: exported figures are always light"))
        dark_page.toggled.connect(self._dark_page)
        m.addAction(dark_page)

        m = bar.addMenu(tr("&Help"))
        examples = m.addMenu(tr("Examples"))
        for i, (title, _, _) in enumerate(EXAMPLES):
            a(examples, title, lambda i=i: self.example(i), key=f"example:{i}")
        a(m, "Start page", self.show_welcome)
        m.addSeparator()
        a(m, "User guide", lambda: QDesktopServices.openUrl(QUrl(f"{REPOSITORY}/blob/main/docs/guide.md")))
        a(m, "Report a problem", lambda: QDesktopServices.openUrl(QUrl(f"{REPOSITORY}/issues/new/choose")))
        a(m, "About", lambda: dialogs.AboutDialog(self).exec())

    def _choice_menu(self, menu: QMenu, key: str, options, current: str | None = None) -> None:
        group = QActionGroup(menu)
        for value, text in options:
            action = QAction(text, menu, checkable=True, checked=value == (current or self.ctx.settings[key]))
            action.triggered.connect(lambda _=False, v=value: self._set_choice(key, v))
            group.addAction(action)
            menu.addAction(action)

    def _set_choice(self, key: str, value: str) -> None:
        self.ctx.settings[key] = value
        self.store_layout()
        QTimer.singleShot(0, self.rebuild.emit)

    def _dark_page(self, on: bool) -> None:
        self.ctx.settings["figure_follows_theme"] = on
        self.ctx.project.notify()

    def _toolbar(self) -> None:
        bar = QToolBar(tr("Main commands"))
        bar.setObjectName("toolbar")
        bar.setMovable(False)
        bar.setIconSize(QSize(18, 18))
        self.addToolBar(bar)

        def add(key: str, text: str = "") -> None:
            action = self.actions_[key]
            b = tool("new", action.text().rstrip("…"), action.trigger, tr(text))
            b.setIcon(action.icon())
            shortcut = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            b.setToolTip(action.text().rstrip("…") + (f"  ({shortcut})" if shortcut else ""))
            action.changed.connect(lambda: b.setEnabled(action.isEnabled()))
            b.setEnabled(action.isEnabled())
            bar.addWidget(b)

        for key in ("Open project…", "Save"):
            add(key)
        add("Import data…", "Import")
        bar.addSeparator()
        add("Undo")
        add("Redo")
        bar.addSeparator()
        add("New table", "Table")
        add("New graph…", "Graph")
        add("Fit a function", "Fit")
        add("Uncertainty calculator", "Uncertainties")
        bar.addSeparator()
        add("Export…", "Export")
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        add("Search a command…", "Search")
        self.toolbar = bar
        self.addToolBarBreak()
        self.measure_bar = MeasureBar(self.ctx.recorder)
        self.addToolBar(self.measure_bar)

    def _make_editor(self, item):
        if isinstance(item, Table):
            return TableEditor(self.ctx, item.id)
        if isinstance(item, Graph):
            editor = GraphEditor(self.ctx, item.id)
            editor.view.edit_requested.connect(self._edit_section)
            editor.view.measured.connect(lambda: self.setWindowModified(self.ctx.project.dirty))
            return editor
        if isinstance(item, Matrix):
            return MatrixEditor(self.ctx, item.id)
        if isinstance(item, Note):
            return NoteEditor(self.ctx, item.id)
        return ScriptEditor(self.ctx, item.id, self.console.runner) if isinstance(item, Script) else None

    # state

    def refresh(self) -> None:
        self.workspace.refresh()
        project = self.ctx.project
        name = project.path.stem if project.path else tr("Untitled project")
        self.setWindowTitle(f"{name}[*] - {APP_NAME}")
        self.setWindowModified(project.dirty)
        empty = not any(True for _ in project.items())
        if empty and self.workspace.count() == 0:
            self.show_welcome()
        elif self.welcome is not None and self.stack.currentWidget() is self.welcome and self.workspace.count():
            self.stack.setCurrentWidget(self.workspace)
        self._update_actions()

    def _update_actions(self) -> None:
        project, item = self.ctx.project, self.ctx.item
        undo, redo = self.actions_["Undo"], self.actions_["Redo"]
        undo.setEnabled(project.undo_label is not None)
        redo.setEnabled(project.redo_label is not None)
        undo.setText(tr("Undo") + (f": {tr(project.undo_label)}" if project.undo_label else ""))
        redo.setText(tr("Redo") + (f": {tr(project.redo_label)}" if project.redo_label else ""))
        is_graph, is_table = isinstance(item, Graph), isinstance(item, Table)
        for key in ("Add data…", "Add function…", "Add text…", "Stack curves…", "Measure with cursors", "Show all data",
                    "Copy as picture"):
            self.actions_[key].setEnabled(is_graph)
        for key in ("Add column", "Add calculated column…"):
            self.actions_[key].setEnabled(is_table)
        self.actions_["New graph…"].setEnabled(any(t.columns for t in project.tables))
        self.actions_["Matrix from columns…"].setEnabled(any(sum(not c.is_text for c in t.columns) > 2 for t in project.tables))
        for key in MATRIX_OPERATIONS:
            self.actions_[f"matrix:{key}"].setEnabled(bool(project.matrices))
        self.actions_["Export…"].setEnabled(isinstance(item, (Graph, Table, Matrix)))
        for key in ("Rename", "Duplicate", "Delete item"):
            self.actions_[key].setEnabled(item is not None)

    def open_item(self, item_id: str) -> None:
        self.ctx.flush()
        item = self.ctx.project.get(item_id)
        if item is None or isinstance(item, Fit):
            return
        self.stack.setCurrentWidget(self.workspace)
        self.workspace.open(item_id)

    def show_welcome(self) -> None:
        if self.welcome is not None and self.stack.currentWidget() is self.welcome:
            return
        if self.welcome is not None:
            self.stack.removeWidget(self.welcome)
            self.welcome.deleteLater()
        w = self.welcome = Welcome(self.ctx)
        w.new_table.connect(self.new_table)
        w.import_data.connect(self.import_data)
        w.open_project.connect(self.open_project)
        w.open_recent.connect(lambda p: self.load_project(Path(p)))
        w.example.connect(self.example)
        self.stack.addWidget(w)
        self.stack.setCurrentWidget(w)
        self.banner.raise_()

    def stack_curves(self) -> None:
        dialog = dialogs.Dialog(self, tr("Stack curves"), tr("Stack"), 400)
        step = NumberEdit(placeholder=tr("Automatic"))
        dialog.form.addRow(tr("Step between curves"), step)
        dialog.insert(label(tr("Each curve is drawn above the one before. The data do not change. A step of 0 puts them back."), "muted"))
        if dialog.exec():
            self.ctx.do(self.session.stack, self.ctx.item.name, step.value(), self.ctx.panel)

    def show_tool(self, widget) -> None:
        self.docks["side"].show()
        self.side.setCurrentWidget(widget)

    def _edit_section(self, section: str) -> None:
        self.show_tool(self.properties)
        self.properties.graph_page.show_section(section)

    def _operation(self, key: str) -> None:
        self.show_tool(self.analysis)
        self.analysis.choose(key)

    def _matrix_operation(self, key: str) -> None:
        """For the matrix that is open, or drawn on the open graph, or the last one."""
        item = self.ctx.item
        if not isinstance(item, Matrix):
            drawn = [t.matrix for _, t in item.traces() if t.kind == "image"] if isinstance(item, Graph) else []
            self.open_item(drawn[0] if drawn else self.ctx.project.matrices[-1].id)
        self.show_tool(self.properties)
        self.properties.pages[Matrix].choose(key)

    def _editor(self, kind):
        editor = self.workspace.editor(self.ctx.item_id)
        return editor if isinstance(editor, kind) else None

    def _table_do(self, method: str) -> None:
        if editor := self._editor(TableEditor):
            getattr(editor, method)()

    def _graph_do(self, action) -> None:
        if editor := self._editor(GraphEditor):
            action(editor.view)

    # commands

    def undo(self) -> None:
        self._store_texts()
        self.session.undo()

    def redo(self) -> None:
        self.session.redo()

    def new_table(self) -> None:
        name = self.ctx.do(self.session.new_table, tr("Table"))
        self.open_item(self.ctx.project.by_name("tables", name).id)

    def new_note(self) -> None:
        name = self.ctx.do(self.session.new_note, tr("Notes"))
        self.open_item(self.ctx.project.by_name("notes", name).id)

    def new_script(self, code: str = "") -> None:
        name = self.ctx.do(self.session.new_script, tr("Script"), code)
        self.open_item(self.ctx.project.by_name("scripts", name).id)
        self.docks["console"].show()

    def script_from_history(self) -> None:
        """Everything done so far, as a script that can be run on other data."""
        lines = [line for line in self.session.history if not line.startswith(("sp.new_script", "sp.save", "sp.new()"))]
        self.new_script("\n".join(lines) + "\n")

    def new_graph(self) -> None:
        table = self.ctx.item.name if isinstance(self.ctx.item, Table) else None
        dialogs.PlotDialog(self.ctx, self, table=table).exec()

    def new_matrix(self) -> None:
        dialogs.MatrixDialog(self.ctx, self).exec()

    def read_instrument(self) -> None:
        if self.ctx.recorder.running:
            self.ctx.message.emit(tr("Stop the measurement that is going on first"), "error")
        else:
            InstrumentDialog(self.ctx, self).exec()

    def uncertainty(self) -> None:
        dialog = dialogs.UncertaintyDialog(self.ctx, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def export(self) -> None:
        if isinstance(self.ctx.item, (Graph, Table, Matrix)):
            dialogs.ExportDialog(self.ctx, self.ctx.item, self).exec()

    def search(self) -> None:
        found = []

        def collect(menu: QMenu, path: str) -> None:
            for action in menu.actions():
                if action.menu():
                    collect(action.menu(), f"{path} {action.text()}".replace("&", ""))
                elif action.text() and not action.isSeparator():
                    found.append((action, path))

        for action in self.menuBar().actions():
            if action.menu():
                collect(action.menu(), action.text().replace("&", ""))
        palette = dialogs.CommandPalette(self, found)
        palette.move(self.mapToGlobal(self.rect().center()) - palette.rect().center())
        palette.show()
        palette.search.setFocus()

    # files

    def _store_texts(self) -> None:
        for _, _, editor in self.workspace.editors():
            if hasattr(editor, "store") and editor.timer.isActive():
                editor.store()

    def confirm_discard(self) -> bool:
        """Ask about unsaved work. False means: stay here."""
        self._store_texts()
        if not self.ctx.project.dirty or not any(True for _ in self.ctx.project.items()):
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.NoIcon)
        box.setWindowTitle(APP_NAME)
        box.setText(tr("Save the changes to this project?"))
        box.setInformativeText(tr("If you do not save, they will be lost."))
        save = box.addButton(tr("Save"), QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton(tr("Do not save"), QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is save:
            return self.save()
        return box.clickedButton() is discard

    def new_project(self) -> None:
        if self.confirm_discard():
            self.ctx.recorder.stop()
            self.workspace.close_all()
            self.session.new()
            recovery.discard()
            self.ctx.set_range(None, None)

    def _folder(self) -> str:
        return self.ctx.settings["last_folder"] or str(Path.home())

    def open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Open project"), self._folder(), f"{APP_NAME} (*.sigma)")
        if path:
            self.load_project(Path(path))

    def load_project(self, path: Path) -> bool:
        if not self.confirm_discard():
            return False
        self.ctx.recorder.stop()
        opened = [editor.item_id for _, _, editor in self.workspace.editors()]
        self.workspace.close_all()
        if not self.ctx.do(self._load, path):
            for item_id in opened:  # the previous project is still there
                self.open_item(item_id)
            return False
        self.ctx.settings["last_folder"] = str(path.parent)
        self.ctx.settings.add_recent(path)
        self.open_first()
        return True

    def _load(self, path: Path) -> bool:
        self.session.open(path)
        return True

    def open_first(self, name: str | None = None) -> None:
        """Show a graph, by default the latest one, next to its table."""
        self.ctx.flush()
        project = self.ctx.project
        graph = project.graphs[-1] if project.graphs else None
        if name is not None:
            graph = project.by_name("graphs", name)
        data = next((t.table for _, t in graph.traces() if t.table), "") if graph else ""
        for item_id in (data or (project.tables[0].id if project.tables else ""), graph.id if graph else ""):
            if item_id:
                self.open_item(item_id)
        if not project.tables and not graph:
            for item in project.items():
                self.open_item(item.id)
                break

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        for path in self.ctx.settings["recent"]:
            self.recent_menu.addAction(Path(path).name, lambda p=path: self.load_project(Path(p))).setToolTip(path)
        self.recent_menu.setEnabled(True)

    def save(self) -> bool:
        if self.ctx.project.path is None:
            return self.save_as()
        return self._save_to(self.ctx.project.path)

    def save_as(self) -> bool:
        start = self.ctx.project.path or Path(self._folder()) / f"{tr('Untitled project')}.sigma"
        path, _ = QFileDialog.getSaveFileName(self, tr("Save project"), str(start), f"{APP_NAME} (*.sigma)")
        return self._save_to(Path(path)) if path else False

    def _save_to(self, path: Path) -> bool:
        self._store_texts()
        try:
            saved = self.ctx.do(self.session.save, path)
        except OSError as exc:
            self.ctx.message.emit(tr("The project could not be saved: {reason}", reason=exc.strerror or str(exc)), "error")
            return False
        if saved is None:
            return False
        recovery.discard()
        self.ctx.settings["last_folder"] = str(saved.parent)
        self.ctx.settings.add_recent(saved)
        self.refresh()
        return True

    def import_data(self) -> None:
        every = " ".join(f"*{s}" for group in FILTERS.values() for s in group)
        filters = [f"{tr('Data files')} ({every})", *(f"{tr(n)} ({' '.join('*' + s for s in g)})" for n, g in FILTERS.items()),
                   f"{tr('All files')} (*)"]
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Import data"), self._folder(), ";;".join(filters))
        self.import_files([Path(p) for p in paths])

    def import_files(self, paths: list[Path]) -> None:
        names = []
        for path in paths:
            if path.suffix.lower() == ".sigma":
                self.load_project(path)
                return
            names += self.ctx.do(self.session.load, path) or []
        if names:
            self.ctx.settings["last_folder"] = str(paths[-1].parent)
            for name in names[:6]:
                self.open_item(self.session._any(name).id)
            self.ctx.message.emit(tr("Imported: {names}", names=", ".join(names[:5]) + ("…" if len(names) > 5 else "")), "info")

    def import_text(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Import text"), self._folder())
        if path:
            dialog = self.ctx.do(dialogs.ImportTextDialog, self.ctx, Path(path), self)
            if dialog:
                dialog.exec()

    def example(self, index: int) -> None:
        if self.confirm_discard():
            self.ctx.recorder.stop()
            self.workspace.close_all()
            self.session.new()
            shown = self.ctx.do(EXAMPLES[index][2], self.session)
            self.ctx.project._undo.clear()
            self.ctx.project.dirty = False
            self.open_first(shown)
            self.refresh()

    # safety

    def _autosave(self) -> None:
        self._store_texts()
        if self.ctx.project.dirty and not self.console.runner.busy:
            with contextlib.suppress(OSError):
                recovery.write(self.ctx.project)

    def offer_recovery(self) -> None:
        for copy, original, when in recovery.abandoned():
            box = QMessageBox(self)
            box.setWindowTitle(APP_NAME)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setText(tr("The app closed before saving {name}.", name=Path(original).name if original else tr("Untitled project")))
            box.setInformativeText(tr("There is a copy from {time}.", time=time.strftime("%d/%m/%Y %H:%M", time.localtime(when))))
            restore = box.addButton(tr("Recover it"), QMessageBox.ButtonRole.AcceptRole)
            forget = box.addButton(tr("Delete the copy"), QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(tr("Decide later"), QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is forget:
                recovery.discard(copy)
            elif box.clickedButton() is restore:
                self.recover(copy, original)
                return

    def recover(self, copy: Path, original: str) -> None:
        self.ctx.do(self.session.project.load, copy)
        self.ctx.project.path = Path(original) if original else None
        self.ctx.project.dirty = True
        recovery.write(self.ctx.project)
        recovery.wait()  # the old copy goes only when the new one is safe
        recovery.discard(copy)
        self.open_first()
        self.refresh()

    def store_layout(self) -> None:
        values = self.ctx.settings.values
        values["geometry"] = bytes(self.saveGeometry().toHex()).decode()
        values["state"] = bytes(self.saveState().toHex()).decode()
        self.ctx.settings.write()

    def closeEvent(self, event):
        if self.console.runner.busy:
            self.console.runner.stop()
            event.ignore()
            return
        if not self.confirm_discard():
            event.ignore()
            return
        self.ctx.recorder.stop()
        self.store_layout()
        recovery.discard()
        event.accept()

    # window events

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.import_files([Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.banner.isVisible():
            self.banner.place()
