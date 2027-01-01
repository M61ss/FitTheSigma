"""The window driven the way a person does: keys, mouse, menus and dialogs."""

import json
import math
import time

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from fitthesigma import i18n
from fitthesigma.analysis import report
from fitthesigma.app import Application
from fitthesigma.io import instruments
from fitthesigma.ui import dialogs, measuring, recovery
from fitthesigma.ui.columns import pack, unpack
from fitthesigma.ui.settings import Settings
from test_instruments import answering, sending, server

Key, Mod, Left = Qt.Key, Qt.KeyboardModifier, Qt.MouseButton.LeftButton


@pytest.fixture
def application(app, monkeypatch):
    def unexpected(self, *_):
        raise AssertionError(f"Unexpected dialog: {self.windowTitle()}")

    monkeypatch.setattr(QDialog, "exec", unexpected)
    monkeypatch.setattr(QMessageBox, "exec", unexpected)
    settings = Settings()
    settings["language"], settings["theme"] = "en", "light"
    application = Application(app, settings)
    application.window.resize(1300, 850)
    application.window.show()
    yield application
    application.ctx.project.dirty = False
    application.window.close()
    application.window.deleteLater()
    application.ctx.close()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)  # only a running event loop does this by itself
    app.processEvents()
    i18n.set_language("en")


@pytest.fixture
def window(application):
    return application.window


@pytest.fixture
def messages(window):
    seen = []
    window.ctx.message.connect(lambda text, level: seen.append((level, text)))
    return seen


def settle(window):
    window.ctx.flush()
    QApplication.processEvents()


def table_editor(window, **columns):
    name = window.session.new_table("Data", columns)
    window.open_item(window.ctx.project.by_name("tables", name).id)
    settle(window)
    return window.workspace.editor(window.ctx.item_id)


def line_graph(window, n=11):
    """A graph of y = 2x + 1 next to its table; returns the figure view."""
    x = np.arange(float(n))
    window.session.new_table("Data", {"x": x, "y": 2 * x + 1})
    window.session.plot("Data", "x", "y")
    window.open_first()
    settle(window)
    view = window.workspace.editor(window.ctx.item_id).view
    view.grab()  # paints, so the geometry is known
    return view


def at(view, x, y):
    """Widget position of a data point."""
    px, py = view.geometry_list[0].to_unit(np.array([x]), np.array([y]))
    return view._to_widget(float(px[0]), float(py[0])).toPoint()


def drag(view, start, end, modifier=Mod.NoModifier):
    QTest.mousePress(view, Left, modifier, start)
    for f in (0.3, 0.6, 1.0):
        QTest.mouseMove(view, start + QPoint(int((end - start).x() * f), int((end - start).y() * f)))
    QTest.mouseRelease(view, Left, modifier, end)


def x_limits(view):
    axis = view.geometry_list[0].x
    return float(axis.value(0.0)), float(axis.value(1.0))


# tables


def test_typing_in_a_new_table(window):
    window.new_table()
    settle(window)
    editor = window.workspace.editor(window.ctx.item_id)
    grid = editor.grid
    grid.setFocus()
    grid.setCurrentIndex(editor.model.index(0, 0))
    for text in ("1,5", "2.5"):
        QTest.keyClicks(grid, text[0])
        line = grid.findChildren(dialogs.QLineEdit)[-1]
        QTest.keyClicks(line, text[1:])
        QTest.keyClick(line, Key.Key_Return)
        settle(window)
    assert list(editor.table.columns[0].values[:2]) == [1.5, 2.5]
    assert grid.currentIndex().row() == 2, "Enter goes to the cell below"


def test_paste_copy_clear_and_undo(window):
    editor = table_editor(window)
    QApplication.clipboard().setText("1\t10\n2\t20\n3\t30\n")
    editor.grid.setCurrentIndex(editor.model.index(0, 0))
    QTest.keyClick(editor.grid, Key.Key_V, Mod.ControlModifier)
    settle(window)
    assert editor.table.rows == 3 and list(editor.table.columns[1].values) == [10, 20, 30]
    editor.select_column(1)
    QTest.keyClick(editor.grid, Key.Key_C, Mod.ControlModifier)
    assert QApplication.clipboard().text() == "10\n20\n30"
    assert "mean 20" in editor.summary.text()
    QTest.keyClick(editor.grid, Key.Key_Delete)
    settle(window)
    assert np.isnan(editor.table.columns[1].values).all()
    window.undo()
    settle(window)
    assert list(editor.table.columns[1].values) == [10, 20, 30]


def test_calculated_columns_are_read_only(window):
    editor = table_editor(window, a=[1, 2, 3])
    window.session.add_column("Data", "b", formula="a^2")
    settle(window)
    assert not editor.model.flags(editor.model.index(0, 1)) & Qt.ItemFlag.ItemIsEditable
    assert editor.model.data(editor.model.index(2, 1)) == "9"


def test_plot_button_uses_the_selection(window):
    editor = table_editor(window, x=[1, 2, 3], y=[4, 5, 6], z=[7, 8, 9])
    editor.select_column(2)
    editor.plot()
    settle(window)
    graph = window.ctx.item
    assert [t.y for t in graph.panels[0].traces] == [editor.table.columns[2].id]
    assert graph.panels[0].traces[0].x == editor.table.columns[0].id
    assert window.workspace.count() == 2


def test_menus_of_a_table(window, monkeypatch):
    editor = table_editor(window, x=[3, 1, 2], y=[4, 5, 6])
    shown = []
    monkeypatch.setattr("fitthesigma.ui.table_editor.popup", lambda menu, _: shown.append(menu))
    header = editor.grid.horizontalHeader()
    editor._column_menu(QPoint(header.sectionViewportPosition(0) + 5, 5))
    next(a for a in shown[-1].actions() if a.text() == "Sort ascending").trigger()
    assert list(editor.table.columns[1].values) == [5, 6, 4]
    editor.grid.selectRow(1)
    editor._cell_menu(QPoint(5, 5))
    next(a for a in shown[-1].actions() if a.text() == "Exclude from fits").trigger()
    assert window.ctx.project.tables[0].excluded == [1]


def test_column_properties(window):
    editor = table_editor(window, x=[1.0, 2.0], y=[3.0, 4.0])
    editor.select_column(1)
    settle(window)
    page = next(p for p in window.properties.pages.values() if p.isVisibleTo(window.properties))
    page.kind.set_value("percent")
    page._kind_chosen("percent")
    page.amount.setText("10")
    page.amount.editingFinished.emit()
    settle(window)
    table = window.ctx.project.tables[0]
    assert np.allclose(table.sigma(table.columns[1]), [0.3, 0.4])


# graphs


def test_drag_pans_and_double_click_restores(window):
    view = line_graph(window)
    before = x_limits(view)
    drag(view, at(view, 5, 5), at(view, 7, 5))
    view.grab()
    after = x_limits(view)
    assert after[0] == pytest.approx(before[0] - 2, abs=0.1) and after[1] == pytest.approx(before[1] - 2, abs=0.1)
    QTest.mouseDClick(view, Left, Mod.NoModifier, at(view, 4, 15))
    view.grab()
    assert x_limits(view) == pytest.approx(before)


def test_shift_drag_zooms(window):
    view = line_graph(window)
    drag(view, at(view, 2, 5), at(view, 6, 15), Mod.ShiftModifier)
    view.grab()
    assert x_limits(view) == pytest.approx((2, 6), abs=0.1)


def test_wheel_zooms_around_the_pointer(window):
    view = line_graph(window)
    before = x_limits(view)
    where = QPointF(at(view, 5, 11))
    view.wheelEvent(QWheelEvent(where, view.mapToGlobal(where), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                                Mod.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
    view.grab()
    after = x_limits(view)
    assert after[1] - after[0] == pytest.approx(0.85 * (before[1] - before[0]), rel=1e-3)
    assert (after[0] + after[1]) / 2 == pytest.approx(5, abs=0.2)


def test_range_tool_limits_the_fit(window):
    view = line_graph(window)
    window.workspace.editor(window.ctx.item_id).set_mode("range")
    drag(view, at(view, 2, 5), at(view, 6, 5))
    low, high = window.ctx.x_range
    assert (low, high) == pytest.approx((2, 6), abs=0.1)
    window.fit_panel.fit()
    assert window.ctx.project.fits[0].stats["points"] in (3, 4, 5)
    QTest.mouseClick(view, Left, Mod.NoModifier, at(view, 4, 15))
    assert window.ctx.x_range == (None, None)


def test_exclude_tool(window):
    view = line_graph(window)
    window.workspace.editor(window.ctx.item_id).set_mode("exclude")
    QTest.mouseClick(view, Left, Mod.NoModifier, at(view, 3, 7))
    assert window.ctx.project.tables[0].excluded == [3]
    settle(window)
    view.grab()
    QTest.mouseClick(view, Left, Mod.NoModifier, at(view, 3, 7))
    assert window.ctx.project.tables[0].excluded == []


def test_hover_reads_the_nearest_point(window):
    view = line_graph(window)
    texts = []
    view.hovered.connect(texts.append)
    QTest.mouseMove(view, at(view, 4, 9))
    assert texts[-1] == "y, row 5:  x = 4   y = 9"


def test_legend_and_annotation_can_be_dragged(window):
    view = line_graph(window)
    window.session.panel(window.ctx.item.name, 0, legend="top-left")
    window.session.annotate(window.ctx.item.name, "Here", 0.5, 0.3)
    settle(window)
    view.grab()
    g = view.geometry_list[0]
    start = view._to_widget(g.legend.center().x(), g.legend.center().y()).toPoint()
    drag(view, start, start + QPoint(60, 50))
    assert window.ctx.item.panels[0].legend == "custom"
    settle(window)
    view.grab()
    g = view.geometry_list[0]
    box = next(iter(g.annotations.values())).center()
    start = view._to_widget(box.x(), box.y()).toPoint()
    drag(view, start, start + QPoint(-80, 0))
    note = window.ctx.item.panels[0].annotations[0]
    assert note.x < 0.45 and note.y == pytest.approx(0.3)
    window.undo()
    assert window.ctx.item.panels[0].annotations[0].x == 0.5


def test_graph_properties_change_the_figure(window):
    line_graph(window)
    page = window.properties.graph_page
    page.line.set_value("dash")
    page.line.chosen.emit("dash")
    settle(window)
    assert window.ctx.item.panels[0].traces[0].line == "dash"


# fits


def test_fit_from_the_panel(window):
    line_graph(window)
    panel = window.fit_panel
    panel.model.set_value("linear" if panel.model.findData("linear") >= 0 else "line")
    panel._model_changed()
    panel.residuals.setChecked(True)
    QTest.mouseClick(panel.run, Left)
    settle(window)
    fit = window.ctx.project.fits[0]
    assert fit.values() == pytest.approx([2, 1])
    assert len(window.ctx.item.panels) == 2
    assert "m" in panel.outcome.text() and panel.result.isVisibleTo(panel)


@pytest.mark.parametrize("jump, surprised", [(4.0, False), (30.0, True)])
def test_a_point_beyond_five_sigma_is_a_surprise(window, jump, surprised):
    sp = window.ctx.session
    x = np.arange(20.0)
    y = 2 * x + 1
    y[10] += jump
    sp.new_table("Run", {"x": x, "y": y})
    sp.column("Run", "y", uncertainty=1.0)
    sp.fit("Run", "x", "y", "line")
    fit = window.ctx.project.fits[0]
    assert (fit.stats["farthest"] > 5) is surprised
    assert ("What the sigma" in window.fit_panel._html(fit)) is surprised
    assert "What the sigma" not in report.as_text(fit)


def test_every_function_can_be_chosen(window):
    line_graph(window)
    panel = window.fit_panel
    keys = [panel.model.itemData(i) for i in range(panel.model.count())]
    assert {"poly", "multi_peak", "custom", "line", "gauss"} <= set(keys)
    for key in keys:
        panel.model.set_value(key)
        panel._model_changed()
        if key == "custom":
            panel.expression.set_text("a +")
            panel._model_changed()
            assert not panel.run.isEnabled()
            panel.expression.set_text("a*x + b")
            panel._model_changed()
        assert panel.run.isEnabled(), key
        assert panel.rows, key


def test_guess_previews_the_curve(window):
    line_graph(window)
    panel = window.fit_panel
    panel.model.set_value("line")
    panel._model_changed()
    panel.guess()
    assert window.ctx.preview(np.array([3.0]))[0] == pytest.approx(7, abs=0.01)
    panel.clear_start()
    assert window.ctx.preview is None


def test_repeating_a_fit_replaces_it_unless_kept(window):
    line_graph(window)
    panel = window.fit_panel
    panel.fit()
    panel.fit()
    assert len(window.ctx.project.fits) == 1
    panel.new_fit.setChecked(True)
    panel.fit()
    assert len(window.ctx.project.fits) == 2


def test_fitting_a_table_makes_the_graph(window):
    table_editor(window, x=[1, 2, 3, 4], y=[2, 4, 6, 8])
    window.fit_panel.fit()
    settle(window)
    assert len(window.ctx.project.graphs) == 1
    assert [t.kind for t in window.ctx.project.graphs[0].panels[0].traces] == ["xy", "fit"]


def test_fit_results_go_to_notes_graph_and_clipboard(window):
    line_graph(window)
    panel = window.fit_panel
    panel.fit()
    panel.to_notes()
    assert "m = " in window.ctx.project.notes[0].text
    panel.annotate()
    panel.annotate()
    graph = window.ctx.project.graphs[0]
    assert len(graph.panels[0].annotations) == 1, "the second time it is updated"
    panel.copy()
    assert "m = " in QApplication.clipboard().text()


def test_problems_are_messages(window, messages):
    table_editor(window, x=[1, 2], y=[1, 2])
    window.fit_panel.model.set_value("gauss")
    window.fit_panel._model_changed()
    window.fit_panel.fit()
    assert messages and messages[-1][0] == "error"
    assert window.ctx.project.graphs == [], "a failed command leaves nothing behind"


# analysis


def test_every_operation_has_a_working_form(window):
    from fitthesigma.analysis.operations import OPERATIONS

    x = np.arange(0, 10, 0.05)
    window.session.new_table("Data", {"x": x, "y": 2 + np.sin(3 * x), "z": 2.1 + np.sin(3 * x + 0.5), "s": np.full(len(x), 0.1)})
    window.session.column("Data", "y", uncertainty="s")
    window.open_first()
    settle(window)
    panel = window.analysis
    problems = []
    window.ctx.message.connect(lambda text, level: level == "error" and problems.append((panel.operation.currentData(), text)))
    for key in OPERATIONS:
        window.open_item(window.ctx.project.tables[0].id)
        settle(window)
        panel.choose(key)
        panel.picker.table.set_value(window.ctx.project.tables[0].id)
        panel.picker._table_chosen()
        if key == "crossings":
            panel.fields["level"].set_value(2.0)
        panel.calculate()
    assert problems == []
    assert len(window.ctx.project.tables) > 8


# console and scripts


def test_console_runs_commands_and_keeps_history(window):
    console = window.console
    console.line.setText("a = 2")
    QTest.keyClick(console.line, Key.Key_Return)
    for line in ("for i in range(2):", "    print(a + i)", ""):
        console.submit(line)
    assert "2\n3\n" in console.log.toPlainText()
    QTest.keyClick(console.line, Key.Key_Up)
    assert console.line.text() == "a = 2"
    console.submit("sp.table('missing')")
    assert 'There is no table called "missing"' in console.log.toPlainText()
    console.submit("1/0")
    assert "ZeroDivisionError" in console.log.toPlainText()


def test_console_completes_names(window):
    line = window.console.line
    line.setText("sp.new_ta")
    line.setCursorPosition(9)
    line._complete()
    assert line.text() == "sp.new_table"


def test_a_script_can_be_stopped(window):
    from PySide6.QtCore import QTimer

    QTimer.singleShot(200, window.console.runner.stop)
    started = time.monotonic()
    assert not window.console.runner.run_script("Endless", "while True:\n    pass\n")
    assert time.monotonic() - started < 5
    assert "Stopped" in window.console.log.toPlainText()


def test_script_errors_name_the_line(window):
    window.console.runner.run_script("Test", "a = 1\nsp.table('no')\n")
    assert "Line 2: There is no table" in window.console.log.toPlainText()


def test_script_from_history_repeats_the_work(window):
    line_graph(window)
    window.fit_panel.fit()
    window.script_from_history()
    code = window.ctx.project.scripts[0].code
    before = list(window.ctx.project.fits[0].values())
    window.ctx.project.dirty = False
    window.new_project()
    assert window.console.runner.run_script("Again", code), window.console.log.toPlainText()
    assert list(window.ctx.project.fits[0].values()) == before


# files


def test_save_open_and_failed_open(window, tmp_path, monkeypatch, messages):
    line_graph(window)
    path = tmp_path / "work.sigma"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    assert window.save()
    assert not window.ctx.project.dirty and window.ctx.settings["recent"][0] == str(path)
    broken = tmp_path / "broken.sigma"
    broken.write_bytes(b"nothing")
    assert not window.load_project(broken)
    assert messages[-1][0] == "error"
    settle(window)
    assert window.workspace.count() == 2, "the open project stays as it was"
    window.new_project()
    assert window.workspace.count() == 0
    assert window.load_project(path)
    assert window.workspace.count() == 2


@pytest.mark.parametrize("answer, closes", [("Cancel", False), ("Do not save", True)])
def test_closing_asks_about_unsaved_work(window, monkeypatch, answer, closes):
    line_graph(window)
    clicked = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: clicked.append(next(b for b in box.buttons() if b.text() == answer)))
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: clicked[-1])
    assert window.close() is closes
    assert clicked


def test_importing_and_dropping_files(window, tmp_path, messages):
    path = tmp_path / "run.csv"
    path.write_text("t (s);V (V)\n0;1,5\n1;2,5\n")
    window.import_files([path])
    table = window.ctx.item
    assert [c.label for c in table.columns] == ["t (s)", "V (V)"]
    assert messages[-1] == ("info", "Imported: run")
    window.import_files([tmp_path / "missing.csv"])
    assert messages[-1][0] == "error"


def test_recovery_after_a_crash(window, tmp_path):
    line_graph(window)
    recovery.write(window.ctx.project)
    recovery.wait()
    own = next(recovery.folder().glob("*.sigma"))
    assert recovery.abandoned() == [], "the running copy is not offered"
    crashed = own.with_name("999999999.sigma")
    own.rename(crashed)
    crashed.with_suffix(".json").write_text(json.dumps({"path": str(tmp_path / "lost.sigma"), "time": 1.0}))
    (copy, original, when), = recovery.abandoned()
    window.ctx.project.dirty = False
    window.new_project()
    window.recover(copy, original)
    assert window.ctx.project.graphs and window.ctx.project.dirty
    assert window.ctx.project.path == tmp_path / "lost.sigma"
    assert not crashed.exists()


# dialogs


def test_formula_dialog(window):
    table_editor(window, L=[1.0, 2.0])
    d = dialogs.FormulaDialog(window.ctx, "Data", window)
    d.name.setText("T")
    d.formula.setText("2*L +")
    assert not d.ok.isEnabled()
    d.formula.setText("2*L")
    assert d.ok.isEnabled() and "2" in d.preview.text()
    d.accept()
    assert list(window.ctx.project.tables[0].column("T").values) == [2, 4]


def test_plot_dialog(window):
    table_editor(window, x=[1, 2], y=[3, 4], z=[5, 6])
    d = dialogs.PlotDialog(window.ctx, window)
    assert d.chosen() == ["y"]
    d.y.item(1).setCheckState(Qt.CheckState.Checked)
    d.style_.set_value("both")
    d.accept()
    assert len(window.ctx.project.graphs[0].panels[0].traces) == 2


def test_fit_many_dialog(window):
    table_editor(window, x=[1, 2, 3, 4], a=[2, 4, 6, 8.1], b=[3, 5, 7, 9.1], c=[1, 1, 1, 1])
    window.fit_panel.model.set_value("line")
    window.fit_panel._model_changed()
    d = dialogs.FitManyDialog(window.ctx, window.fit_panel, window)
    assert dialogs.checked_items(d.y) == ["a", "b", "c"]
    d.y.item(2).setCheckState(Qt.CheckState.Unchecked)
    d.shared.item(0).setCheckState(Qt.CheckState.Checked)
    d.accept()
    settle(window)
    project = window.ctx.project
    assert len(project.fits) == 2 and project.fits[0].parameters[0].value == project.fits[1].parameters[0].value
    assert len(project.tables) == 2 and len(project.graphs) == 1
    window.undo()
    assert len(project.fits) == 0 and len(project.graphs) == 0


def test_import_text_dialog(window, tmp_path):
    path = tmp_path / "odd.txt"
    path.write_text("Run 12\na b\n1 2\n3 4\n")
    d = dialogs.ImportTextDialog(window.ctx, path, window)
    assert d.table.rowCount() == 2
    d.header.set_value(None)
    d._update()
    d.accept()
    assert window.ctx.project.tables[0].rows == 2


def test_export_dialog(window, tmp_path):
    line_graph(window)
    d = dialogs.ExportDialog(window.ctx, window.ctx.item, window)
    for kind, start in (("pdf", b"%PDF"), ("png", b"\x89PNG"), ("svg", b"<?xml")):
        d.kind.set_value(kind)
        assert d.save(tmp_path / "figure")
        assert (tmp_path / f"figure.{kind}").read_bytes().startswith(start)


def test_uncertainty_calculator(window):
    d = dialogs.UncertaintyDialog(window.ctx, window)
    assert d.result.text().startswith("9.80")
    d.formula.setText("a*b")
    assert "Missing value" in d.detail.text()
    for row, (value, sigma) in enumerate((("2", "1%"), ("3", "0"))):
        d.table.item(row, 1).setText(value)
        d.table.item(row, 2).setText(sigma)
    assert d.result.text() == "6.000 ± 0.060"


def test_command_palette_finds_and_runs(window, monkeypatch):
    shown = []
    monkeypatch.setattr(dialogs.CommandPalette, "exec", lambda self: shown.append(self))
    monkeypatch.setattr(dialogs.CommandPalette, "show", lambda self: shown.append(self))
    window.search()
    palette = shown[0]
    QTest.keyClicks(palette.search, "new table")
    QTest.keyClick(palette.search, Key.Key_Return)
    assert len(window.ctx.project.tables) == 1


# window


def test_shortcuts_are_unique(window):
    from PySide6.QtGui import QAction

    keys = [a.shortcut().toString() for a in window.findChildren(QAction) if not a.shortcut().isEmpty()]
    assert sorted(keys) == sorted(set(keys))


def test_language_and_theme_change_keeps_the_work(application):
    window = application.window
    line_graph(window)
    application.settings["language"], application.settings["theme"] = "it", "dark"
    application.rebuild()
    new = application.window
    assert new is not window and new.workspace.count() == 2
    assert new.menuBar().actions()[1].text() == "&Modifica"
    new.fit_panel.fit()
    assert application.ctx.project.fits


@pytest.mark.parametrize("index", range(4))
def test_examples_open(window, index):
    window.example(index)
    settle(window)
    assert not window.ctx.project.dirty and window.workspace.count() == 2
    assert not window.grab().isNull()


def test_browser_renames_and_deletes(window):
    line_graph(window)
    browser = window.browser
    node = next(n for n in browser._nodes() if n.data(0, Qt.ItemDataRole.UserRole) == window.ctx.project.graphs[0].id)
    node.setText(0, "Velocity")
    settle(window)
    assert window.ctx.project.graphs[0].name == "Velocity"
    browser.delete(window.ctx.project.graphs[0])
    settle(window)
    assert window.workspace.count() == 1
    window.undo()
    assert window.ctx.project.graphs[0].name == "Velocity"


def test_notes_are_stored(window):
    window.new_note()
    settle(window)
    editor = window.workspace.editor(window.ctx.item_id)
    editor.edit.insertPlainText("Observed drift")
    window._store_texts()
    assert window.ctx.project.notes[0].text == "Observed drift"


def test_matrix_editor_and_profile(window):
    z = np.arange(12.0).reshape(3, 4)
    name = window.session.new_matrix("M", z)
    window.open_item(window.ctx.project.by_name("matrices", name).id)
    settle(window)
    window.workspace.editor(window.ctx.item_id).plot()
    settle(window)
    assert window.ctx.project.graphs and math.isfinite(z.sum())


def test_stacking_and_simulated_errors_from_the_window(window, monkeypatch):
    x = np.linspace(0, 10, 40)
    window.session.new_table("S", {"x": x, "a": np.exp(-x / 3), "b": np.exp(-x / 2)})
    name = window.session.plot("S", "x", ["a", "b"], "line")
    window.open_item(window.ctx.project.by_name("graphs", name).id)
    window.ctx.flush()
    monkeypatch.setattr(dialogs.Dialog, "exec", lambda self: True)
    window.stack_curves()
    window.ctx.flush()
    traces = window.ctx.project.graphs[0].panels[0].traces
    assert traces[1].offset > 0
    window.properties.graph_page.offset.committed.emit(3.0)
    assert traces[0].offset == 3
    window.fit_panel.model.set_value("exp")
    window.fit_panel._model_changed()
    window.fit_panel.simulate.setChecked(True)
    window.fit_panel.fit()
    assert window.ctx.project.fits[0].stats["simulated"] == 500
    assert "68%" in window.fit_panel.outcome.text()


def test_menus_beside_the_last_column_and_on_an_empty_table(window, monkeypatch):
    from fitthesigma.ui import table_editor as module

    shown = []
    monkeypatch.setattr(module, "popup", lambda menu, position: shown.append(menu))
    editor = table_editor(window, x=[1.0, 2.0])
    header = editor.grid.horizontalHeader()
    beside = QPoint(header.length() + 50, 5)
    header.resize(header.length() + 200, header.height())
    editor._column_menu(beside)
    window.session.delete_columns("Data", ["x"])
    settle(window)
    editor._column_menu(beside)
    assert shown == []
    assert editor.model.flags(editor.model.index(-1, -1)) == Qt.ItemFlag.NoItemFlags


# cursors, names, boxes and matrices


def cursors_on(window, view, *points):
    editor = window.workspace.editor(window.ctx.item_id)
    editor.set_mode("cursors")
    for x, y in points:
        QTest.mouseClick(view, Left, Mod.NoModifier, at(view, x, y))
    return editor


def test_cursors_measure_between_points(window):
    view = line_graph(window)
    editor = cursors_on(window, view, (2, 5), (6, 13))
    text = editor.report.text()
    assert "A   x = 2   y = 5   (y, row 3)" in text and "B   x = 6   y = 13" in text
    assert "Δx = 4" in text and "Δy/Δx = 2" in text and "1/Δx = 0.25" in text and "mean y = 9" in text
    editor.use_range.click()
    assert window.ctx.x_range == (2, 6)
    view.grab()


def test_cursors_move_with_keys_and_mouse(window):
    view = line_graph(window)
    editor = cursors_on(window, view, (2, 5), (6, 13))
    QTest.keyClick(view, Key.Key_Right)
    assert view.cursors.spot("B", view.graph).x == 7
    QTest.keyClick(view, Key.Key_A)
    QTest.keyClick(view, Key.Key_Left, Mod.ShiftModifier)
    assert view.cursors.spot("A", view.graph).x == 0
    drag(view, at(view, 7, 15), at(view, 4, 2))
    assert view.cursors.spot("B", view.graph).x == 4
    QTest.mouseClick(view, Left, Mod.NoModifier, at(view, 9, 19))  # with both in place, the closest one moves
    assert view.cursors.spot("B", view.graph).x == 9 and view.cursors.spot("A", view.graph).x == 0
    QTest.keyClick(view, Key.Key_Escape)
    assert not view.cursors.marks and editor.measures.isVisible()
    editor._close_cursors()
    assert view.mode == "pan" and not editor.measures.isVisible()


def test_cursors_on_functions_and_after_changes(window):
    view = line_graph(window)
    window.session.plot_function("x^2", window.ctx.item.name)
    settle(window)
    view.grab()
    editor = cursors_on(window, view, (3, 9), (5, 11))
    a = view.cursors.spot("A", view.graph)
    assert a.row < 0 and a.y == pytest.approx(a.x**2) and abs(a.x - 3) < 0.05
    QTest.keyClick(view, Key.Key_A)
    QTest.keyClick(view, Key.Key_Up)
    assert view.cursors.spot("A", view.graph).trace.kind == "xy"
    window.session.set_cells("Data", 5, 1, [["100"]])
    settle(window)
    assert "y = 100" in editor.report.text()
    window.session.delete("Data")
    settle(window)
    view.grab()
    assert not view.cursors.spots(view.graph)


def test_cursors_need_something_to_stand_on(window, messages):
    window.session.new_table("E", {"x": [np.nan, np.nan], "y": [1.0, 2.0]})
    window.session.plot("E", "x", "y")
    window.open_first()
    settle(window)
    view = window.workspace.editor(window.ctx.item_id).view
    view.grab()
    cursors_on(window, view, (0.5, 0.5))
    assert messages[-1] == ("error", "Cursors need a curve or points to stand on")


def test_names_and_boxes_from_the_window(window):
    editor = table_editor(window, who=["a", "b", "a", "b"], v=[1.0, 2.0, 3.0, 4.0])
    editor.plot("bars")
    settle(window)
    trace = window.ctx.item.panels[0].traces[0]
    assert window.ctx.project.tables[0].find(trace.x).name == "who"
    page = window.properties.graph_page
    page.shape.set_value("box")
    page.shape.chosen.emit("box")
    settle(window)
    assert trace.shape == "box" or window.ctx.item.panels[0].traces[0].shape == "box"
    view = window.workspace.editor(window.ctx.item_id).view
    view.grab()
    texts = []
    view.hovered.connect(texts.append)
    QTest.mouseMove(view, at(view, 1, 3))
    assert texts[-1] == "b: median 3, half of the values from 2.5 to 3.5, 2 points"


def test_plot_dialog_knows_names_and_boxes(window, monkeypatch):
    table_editor(window, who=["a", "b"], v=[1.0, 2.0], w=[3.0, 4.0])
    dialog = dialogs.PlotDialog(window.ctx, window)
    assert dialog.x.currentData() == "who" and dialog.style_.currentData() == "bars"
    dialog.x.set_value("v")
    dialog.style_.set_value("box")
    dialog.style_.chosen.emit("box")
    assert dialog.x.currentData() is None and dialog.x.currentText() == "One box for each column"
    assert dialog.chosen() == ["v", "w"]
    dialog.accept()
    assert [t.shape for t in window.ctx.project.graphs[0].panels[0].traces] == ["box", "box"]


def test_matrix_from_columns_then_operation_and_profile(window):
    x, y = np.meshgrid(np.arange(12.0), np.arange(8.0))
    table_editor(window, x=x.ravel(), y=y.ravel(), z=(x + 10 * y).ravel())
    dialog = dialogs.MatrixDialog(window.ctx, window)
    dialog.accept()
    settle(window)
    assert window.ctx.project.matrices[0].values.shape == (8, 12) and window.ctx.item.panels[0].traces[0].kind == "image"
    editor = window.workspace.editor(window.ctx.item_id)
    view = editor.view
    view.grab()
    texts = []
    view.hovered.connect(texts.append)
    QTest.mouseMove(view, at(view, 3, 4))
    assert texts[-1].endswith("z = 43")
    assert editor.modes["profile"].isVisible()
    for end in ((9, 2), (9, 6)):
        editor.set_mode("profile")
        drag(view, at(view, 1, 2), at(view, *end))
        settle(window)
        assert window.ctx.item.panels[0].traces[0].kind == "xy"
        window.open_item(window.ctx.project.graphs[0].id)
        settle(window)
        view.grab()
    assert len(window.ctx.project.tables) == 2 and len(window.ctx.project.graphs) == 2
    profile = window.ctx.project.tables[1].columns
    assert profile[3].values == pytest.approx(profile[1].values + 10 * profile[2].values, abs=1e-6)
    window.actions_["matrix:gradient"].trigger()
    settle(window)
    page = next(p for p in window.properties.pages.values() if p.isVisibleTo(window.properties))
    page._calculate()
    assert window.ctx.project.matrices[1].values == pytest.approx(np.full((8, 12), np.hypot(1, 10)))


def test_every_matrix_operation_from_the_panel(window, messages):
    window.session.new_matrix("M", np.random.default_rng(0).random((9, 11)))
    settle(window)
    for key in matrix_operations():
        window.open_item(window.ctx.project.matrices[0].id)
        settle(window)
        window.actions_[f"matrix:{key}"].trigger()
        page = next(p for p in window.properties.pages.values() if p.isVisibleTo(window.properties))
        assert page.operation.currentData() == key
        page._calculate()
    assert not [m for m in messages if m[0] == "error"]
    assert len(window.ctx.project.matrices) == 1 + len(matrix_operations())


def matrix_operations():
    from fitthesigma.analysis.matrices import MATRIX_OPERATIONS

    return list(MATRIX_OPERATIONS)


def test_analysis_part_of_the_self_test(application, tmp_path):
    from fitthesigma.app import _self_test_analysis

    _self_test_analysis(application.ctx.session, tmp_path)
    assert (tmp_path / "matrix.pdf").stat().st_size > 1000


# columns dropped on a graph


def drop_columns(window, view, editor, names, position, accepted=True):
    """Carry columns from a table to a place on the graph, and let them go."""
    columns = editor.table.columns
    mime = pack(editor.table, [c for c in columns if c.name in names])
    copy, left = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton
    for event in (QDragEnterEvent(position, copy, mime, left, Mod.NoModifier), QDragMoveEvent(position, copy, mime, left, Mod.NoModifier)):
        QApplication.sendEvent(view, event)
    assert event.isAccepted() is accepted
    text = view._drop[1] if view._drop else ""
    view.grab()  # with the hint on
    if accepted:
        QApplication.sendEvent(view, QDropEvent(QPointF(position), copy, mime, left, Mod.NoModifier))
        settle(window)
        view.grab()
    assert view._drop is None or not accepted
    return text


def graph_with_spare_columns(window):
    x = np.arange(6.0)
    window.session.new_table("Data", {"x": x, "y": 2 * x, "z": 3 * x, "w": x**2})
    window.session.plot("Data", "x", "y", "line")
    window.open_first()
    settle(window)
    view = window.workspace.editor(window.ctx.item_id).view
    view.grab()
    return view, window.workspace.editor(window.ctx.project.tables[0].id)


def test_columns_dropped_on_a_graph_follow_its_x_and_its_look(window):
    view, editor = graph_with_spare_columns(window)
    assert drop_columns(window, view, editor, ["z", "w"], at(view, 2, 5)) == "Add to this graph"
    traces, ids = view.graph.panels[0].traces, [c.id for c in editor.table.columns]
    assert [t.y for t in traces] == ids[1:] and {t.x for t in traces} == {ids[0]}
    assert {(t.line, t.marker) for t in traces} == {("solid", "none")}
    assert window.ctx.item is view.graph
    window.undo()
    assert len(view.graph.panels[0].traces) == 1


def test_columns_dropped_beside_the_panel_get_their_own_axis(window):
    view, editor = graph_with_spare_columns(window)
    plot = view._rect_to_widget(view.geometry_list[0].plot)
    beside = QPointF(plot.right() + 15, plot.center().y()).toPoint()
    assert drop_columns(window, view, editor, ["w"], beside) == "Add with an axis on the right"
    assert [t.axis for t in view.graph.panels[0].traces] == ["left", "right"]


def test_a_column_dropped_on_the_axis_becomes_x(window):
    view, editor = graph_with_spare_columns(window)
    window.session.fit("Data", "x", "y", "line", graph=view.graph.name)
    settle(window)
    view.grab()
    plot = view._rect_to_widget(view.geometry_list[0].plot)
    below = QPointF(plot.center().x(), plot.bottom() + 15).toPoint()
    assert drop_columns(window, view, editor, ["w"], below) == "Use w as x"
    data, fit = view.graph.panels[0].traces
    assert data.x == editor.table.columns[3].id and not fit.visible
    drop_columns(window, view, editor, ["w"], QPoint(2, 2), accepted=False)


def test_files_dropped_on_a_graph_still_reach_the_window(window, tmp_path):
    view, _ = graph_with_spare_columns(window)
    path = tmp_path / "more.csv"
    path.write_text("a,b\n1,2\n3,4\n")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    where, copy, left = at(view, 2, 5), Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton
    enter = QDragEnterEvent(where, copy, mime, left, Mod.NoModifier)
    QApplication.sendEvent(view, enter)
    assert enter.isAccepted()
    QApplication.sendEvent(view, QDropEvent(QPointF(where), copy, mime, left, Mod.NoModifier))
    assert [t.name for t in window.ctx.project.tables] == ["Data", "more"]


def test_headings_are_dragged_only_when_selected(window, monkeypatch):
    _, editor = graph_with_spare_columns(window)
    started = []
    monkeypatch.setattr("fitthesigma.ui.table_editor.QDrag.exec", lambda self, *_: started.append(unpack(window.ctx, self.mimeData())))
    header = editor.grid.horizontalHeader()
    middle = [QPoint(header.sectionViewportPosition(i) + header.sectionSize(i) // 2, 20) for i in range(4)]
    for first in (False, True):  # the first time the column gets selected, the second it is taken along
        QTest.mousePress(header.viewport(), Left, Mod.NoModifier, middle[1])
        QTest.mouseMove(header.viewport(), middle[1] + QPoint(4, 4))
        QTest.mouseMove(header.viewport(), middle[1] + QPoint(15, 15))
        QTest.mouseRelease(header.viewport(), Left, Mod.NoModifier, middle[1] + QPoint(15, 15))
        assert len(started) == first and editor.selected_columns() == [1]
    assert started[0][1] == [1]
    editor.grid.selectAll()
    QTest.mouseClick(header.viewport(), Left, Mod.NoModifier, middle[2])
    assert editor.selected_columns() == [2], "a click on a selected column selects that one"


# cursors in the project


def test_cursors_come_back_with_the_project(window, tmp_path, monkeypatch):
    view = line_graph(window)
    cursors_on(window, view, (2, 5), (6, 13))
    assert window.isWindowModified()
    window.session.style(view.graph.name, 0, color="c3")
    QTest.keyClick(view, Key.Key_Right)
    window.undo()
    settle(window)
    assert [c.x for c in view.graph.cursors] == [2, 7], "undo does not move cursors"
    window.session.save(tmp_path / "c.sigma")
    assert window.load_project(tmp_path / "c.sigma")
    settle(window)
    QApplication.processEvents()
    editor = window.workspace.editor(window.ctx.item_id)
    assert editor.view is not view
    assert editor.measures.isVisible() and "Δx = 5" in editor.report.text()
    editor._close_cursors()
    assert editor.view.graph.cursors == []


def test_groups_are_chosen_in_the_analysis_panel(window):
    table_editor(window, who=["a", "b"] * 5, v=np.arange(10.0), w=np.arange(10.0) ** 2, s=np.ones(10))
    window.session.column("Data", "v", uncertainty="s")
    settle(window)
    panel, picker = window.analysis, window.analysis.picker
    panel.choose("anova")
    who = window.ctx.project.tables[0].columns[0]
    assert picker.x.currentData() == who.id and not picker.form.isRowVisible(picker.range_row)
    panel.calculate()
    settle(window)
    assert "Groups" in panel.outcome.text() and window.ctx.item.columns[0].name == "Group"
    window.open_item(window.ctx.project.tables[0].id)
    settle(window)
    picker.x.set_value(None)
    picker._show_groups()
    assert picker.form.isRowVisible(picker.columns) and not picker.form.isRowVisible(picker.y)
    assert picker.names() == ("Data", None, ["v", "w"]), "uncertainties are not groups"
    panel.calculate()
    settle(window)
    assert panel.text.startswith("Compare groups (ANOVA), v, w")
    panel.choose("smooth")
    assert picker.form.isRowVisible(picker.range_row) and picker.x.findText("who") < 0


def test_a_surface_is_turned_with_mouse_and_keys(window):
    window.session.new_matrix("M", np.add.outer(np.arange(8.0), np.arange(9.0)))
    window.open_item(window.ctx.project.matrices[0].id)
    settle(window)
    window.workspace.editor(window.ctx.item_id).plot(surface=True)
    settle(window)
    editor = window.workspace.editor(window.ctx.item_id)
    view, panel = editor.view, window.ctx.item.panels[0]
    view.grab()
    assert not editor.modes["profile"].isVisible()
    steps, texts = len(window.ctx.project._undo), []
    view.hovered.connect(texts.append)
    center = view._rect_to_widget(view.geometry_list[0].plot).center().toPoint()
    QTest.mouseMove(view, center)
    assert texts[-1].startswith("x = ") and "z = " in texts[-1]
    for mode in ("zoom", "range", "exclude", "cursors", "pan"):  # no tool has a meaning here: dragging always turns
        editor.set_mode(mode)
        drag(view, center, center + QPoint(-60, 30))
        view.grab()
    assert panel.azimuth != -60 and panel.elevation > 30
    drag(view, center, center + QPoint(0, 2000))
    assert panel.elevation == 90 and len(window.ctx.project._undo) == steps
    QTest.keyClick(view, Key.Key_Down)
    assert panel.elevation == 85
    settle(window)
    page = window.properties.graph_page
    page.elevation.setText("20")
    page.elevation.editingFinished.emit()
    settle(window)
    assert window.ctx.item.panels[0].elevation == 20
    QTest.mouseDClick(view, Left, Mod.NoModifier, center)
    assert (window.ctx.item.panels[0].azimuth, window.ctx.item.panels[0].elevation) == (-60, 30)
    page.surface.chosen.emit(False)
    settle(window)
    view.grab()
    assert view.geometry_list[0].view is None and editor.modes["profile"].isVisible()


# measuring


def measure(window, port, question="READ?", interval=0.02, name="Run", plot=True):
    window.ctx.recorder.start(instruments.Listener(f"socket://127.0.0.1:{port}", question=question, interval=interval), name, plot)


def wait_until(condition, seconds=8.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "nothing happened"
        QApplication.processEvents()
        time.sleep(0.01)


def test_measuring_fills_a_table_and_a_graph(window, messages):
    recorder = window.ctx.recorder
    with server(answering) as port:
        assert not window.measure_bar.isVisible()
        measure(window, port)
        wait_until(lambda: recorder.rows > 30)
        assert window.measure_bar.isVisible() and "Run" in window.measure_bar.text.text()
        QTest.mouseClick(window.measure_bar.stop, Left)
    project = window.ctx.project
    assert not recorder.running and not window.measure_bar.isVisible() and messages == []
    table = project.tables[0]
    assert [c.label for c in table.columns] == ["t (s)", "y1", "y2"]
    assert list(table.columns[1].values) == list(range(1, recorder.rows + 1))
    assert len(project.graphs[0].panels[0].traces) == 2 and window.workspace.count() == 2
    assert "rows measured" in window.session.history[-1]
    window.undo()
    assert project.tables == project.graphs == []


def test_work_goes_on_while_measuring(window, messages):
    """What is being typed and the changes undone have nothing to do with the rows that arrive."""
    recorder = window.ctx.recorder
    with server(answering) as port:
        measure(window, port)
        wait_until(lambda: recorder.rows > 5)
        window.show_tool(window.properties)
        window.ctx.select(item=recorder.table_id, columns=[recorder.columns[1]])
        settle(window)
        unit = window.properties.pages[type(recorder.table)].unit
        window.activateWindow()
        unit.setFocus()
        wait_until(unit.hasFocus)
        QTest.keyClicks(unit, "mV")
        rows = recorder.rows
        wait_until(lambda: recorder.rows > rows + 20)
        assert unit.text() == "mV"
        QTest.keyClick(unit, Key.Key_Return)
        settle(window)
        assert recorder.table.columns[1].unit == "mV"
        rows = recorder.rows
        window.undo()
        assert recorder.table.columns[1].unit == "" and recorder.table.rows >= rows
        window.session.rename("Run", "Renamed")
        window.session.delete_columns("Renamed", ["y2"])
        rows = recorder.rows
        wait_until(lambda: recorder.rows > rows + 5)
        assert recorder.running and recorder.table.name == "Renamed" and len(recorder.table.columns) == 2
        window.session.delete("Renamed")
        wait_until(lambda: not recorder.running)
    assert len(messages) == 1 and "gone" in messages[0][1]


def test_measuring_goes_on_when_the_theme_changes(application):
    recorder = application.ctx.recorder
    with server(answering) as port:
        measure(application.window, port)
        wait_until(lambda: recorder.rows > 5)
        application.settings["theme"] = "dark"
        application.rebuild()
        rows = recorder.rows
        wait_until(lambda: recorder.rows > rows + 5)
        assert application.window.measure_bar.isVisible()
        recorder.stop()
        assert not application.window.measure_bar.isVisible()


def test_a_measurement_that_fails_says_why(window, messages, monkeypatch):
    from fitthesigma.ui import recorder as module

    recorder = window.ctx.recorder
    recorder.start(instruments.Listener("COM_NOT_THERE"), "Run")
    wait_until(lambda: not recorder.running)
    assert "cannot be opened" in messages.pop()[1]
    monkeypatch.setattr(module, "SILENCE", 0.8)
    with server(sending(b"hello\n", b"ready\n")) as port:
        measure(window, port, question="")
        wait_until(lambda: messages)
        assert '"ready"' in messages.pop()[1]
        recorder.stop()
    with server(lambda c: time.sleep(1)) as port:
        measure(window, port, question="")
        wait_until(lambda: messages)
        assert "Nothing arrives" in messages.pop()[1]
        window.new_project()
        assert not recorder.running
    assert window.ctx.project.tables == []


def test_instrument_dialog(window, monkeypatch):
    monkeypatch.setattr(instruments, "serial_ports", lambda: [("COM7", "Arduino Uno")])
    monkeypatch.setattr(instruments, "visa_instruments", lambda: ["USB0::1::2::INSTR"])
    started = []
    monkeypatch.setattr(window.ctx.recorder, "start", lambda *a: started.append(a))
    dialog = measuring.InstrumentDialog(window.ctx, window)
    assert dialog.chosen() == "COM7" and dialog.form.isRowVisible(dialog.baud) and not dialog.form.isRowVisible(dialog.interval)
    dialog.search()
    assert dialog.chosen() == "COM7" and dialog.address.count() == 2
    dialog.address.setCurrentIndex(1)
    assert dialog.chosen() == "USB0::1::2::INSTR" and not dialog.form.isRowVisible(dialog.baud)
    dialog.question.setText("READ?")
    dialog.interval.set_value(None)
    dialog.accept()
    assert not started and dialog.problem.text()
    dialog.interval.set_value(0.5)
    dialog.accept()
    listener, name, plot = started[0]
    assert (listener.settings[0], listener.question, listener.interval, name, plot) == (
        "USB0::1::2::INSTR", "READ?", 0.5, "Measurement", True)
    again = measuring.InstrumentDialog(window.ctx, window)
    assert again.chosen() == "USB0::1::2::INSTR" and again.question.text() == "READ?"


def test_a_refused_name_goes_back_while_renaming(window, messages):
    table_editor(window, x=[1.0])
    tree = window.browser.tree
    node = tree.topLevelItem(0).child(0)
    node.setText(0, "")
    settle(window)
    assert messages and tree.topLevelItem(0).child(0).text(0) == "Data"
