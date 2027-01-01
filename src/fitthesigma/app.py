"""Starting the application."""

from __future__ import annotations

import importlib
import sys
import threading
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QLocale, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from fitthesigma import APP_NAME, __version__, i18n
from fitthesigma.i18n import tr
from fitthesigma.session import Session
from fitthesigma.ui import theme
from fitthesigma.ui.context import Context
from fitthesigma.ui.main_window import MainWindow
from fitthesigma.ui.settings import Settings, config_dir

RESOURCES = Path(__file__).parent / "resources"


class Application:
    """Owns the window, and replaces it when the language or the theme changes."""

    def __init__(self, qt: QApplication, settings: Settings | None = None):
        self.qt = qt
        self.settings = settings or Settings()
        self._configure()
        self.ctx = Context(self.settings)
        self.window = self._window()
        qt.styleHints().colorSchemeChanged.connect(lambda _: self.settings["theme"] == "system" and self.rebuild())

    def _configure(self) -> None:
        i18n.set_language(self.settings["language"] or QLocale.system().name()[:2])
        theme.apply(self.qt, self.settings["theme"])

    def _window(self) -> MainWindow:
        window = MainWindow(self.ctx)
        window.rebuild.connect(self.rebuild)
        return window

    def rebuild(self) -> None:
        old = self.window
        opened = [(e.item_id, old.workspace.groups.index(t)) for t, _, e in old.workspace.editors()]
        old._store_texts()
        old.store_layout()
        old.recovery_timer.stop()
        previous = self.ctx
        self._configure()
        self.ctx = Context(self.settings, previous.session, previous.recorder)
        previous.close()
        self.window = self._window()
        for item_id, _ in opened:
            self.window.open_item(item_id)
        self.window.show()
        old.hide()
        old.deleteLater()


def _report(kind, value, trace) -> None:
    """Keep running after an unexpected error, and leave a trace for a bug report."""
    text = "".join(traceback.format_exception(kind, value, trace))
    sys.__stderr__ and sys.__stderr__.write(text)
    log = config_dir() / "errors.log"
    try:
        old = log.read_text("utf-8")[-200_000:] if log.exists() else ""
        log.write_text(f"{old}\n--- {time.strftime('%Y-%m-%d %H:%M:%S')}  {__version__}\n{text}", "utf-8")
    except OSError:
        pass
    if QApplication.instance() is not None and not _report.open:
        _report.open = True
        box = QMessageBox(QMessageBox.Icon.Warning, APP_NAME, tr("Something went wrong inside the app."))
        box.setInformativeText(tr("Your project is still open: save it with a new name to be safe.\nDetails are in {path}", path=str(log)))
        box.setDetailedText(text)
        box.exec()
        _report.open = False


_report.open = False


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    if "--version" in argv:
        print(f"{APP_NAME} {__version__}")
        return 0
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FitTheSigma.App")
    qt = QApplication(argv)
    qt.setApplicationName(APP_NAME)
    qt.setApplicationVersion(__version__)
    qt.setDesktopFileName("fitthesigma")
    icon = RESOURCES / "icon.png"
    if icon.exists():
        qt.setWindowIcon(QIcon(str(icon)))
    sys.excepthook = _report
    application = Application(qt)
    application.window.show()
    files = [Path(a) for a in argv[1:] if not a.startswith("-")]
    if files:
        QTimer.singleShot(0, lambda: application.window.import_files(files))
    else:
        QTimer.singleShot(0, lambda: application.window.offer_recovery())
    QTimer.singleShot(300, lambda: threading.Thread(target=_load_libraries, daemon=True).start())
    if "--self-test" in argv:  # used to check packaged builds: open an example, draw it, quit
        QTimer.singleShot(500, lambda: _self_test(application))
    return qt.exec()


def _load_libraries() -> None:
    """SciPy takes seconds to load. The window opens without it, and this prepares it for the first fit."""
    for name in ("special", "linalg", "optimize", "signal", "ndimage", "interpolate", "stats"):
        importlib.import_module(f"scipy.{name}")


def _self_test_analysis(session: Session, folder: Path) -> None:
    """Every operation once: libraries missing from a package show up here."""
    import numpy as np

    from fitthesigma.analysis.matrices import GRID_METHODS, MATRIX_OPERATIONS
    from fitthesigma.analysis.operations import OPERATIONS

    t = np.arange(400) / 100
    y = np.sin(2 * np.pi * 3 * t) + 0.1 * np.random.default_rng(0).normal(size=400)
    session.new_table("Test", {"t (s)": t, "y": y, "z": np.cos(t) * y, "name": ["a", "b"] * 200})
    session.column("Test", "y", uncertainty=0.1)
    for key, operation in OPERATIONS.items():
        session.analyze(key, "Test", "name" if operation.needs_groups else "t", "y", second="z")
    for method, _ in GRID_METHODS:
        matrix = session.to_matrix("Test", "y", "z", "t", method=method)
    for key in MATRIX_OPERATIONS:
        session.transform(matrix, key)
    session.export(session.plot("Test", "name", "y", "box"), folder / "box.pdf")
    session.export(session.plot_matrix(matrix, contours=5), folder / "matrix.pdf")
    session.export(session.plot_matrix(matrix, surface=True), folder / "surface.pdf")


def _self_test_instruments() -> None:
    """Both ways of reaching an instrument are there. None has to be connected."""
    from fitthesigma.io import instruments

    instruments.serial_ports()
    with instruments.Instrument("loop://") as line:
        line.write("1.5")
        assert line.read() == "1.5"
    with instruments._manager() as manager:
        manager.list_resources("TCPIP?*::SOCKET")


def _self_test(application: Application) -> None:
    import tempfile

    window = application.window
    ok = False
    try:
        with tempfile.TemporaryDirectory() as folder:
            for i in range(4):
                window.example(i)
                graph = application.ctx.project.graphs[0].name
                for suffix in ("pdf", "svg", "png"):
                    application.ctx.session.export(graph, Path(folder) / f"{i}.{suffix}")
            table = application.ctx.project.tables[0].name
            for suffix in ("csv", "xlsx"):
                path = application.ctx.session.export(table, Path(folder) / f"t.{suffix}")
                application.ctx.session.load(path)
            _self_test_analysis(application.ctx.session, Path(folder))
            _self_test_instruments()
            import h5py  # noqa: F401
            import igor2  # noqa: F401
        ok = True
    finally:
        application.ctx.project.dirty = False
        QApplication.exit(0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())
