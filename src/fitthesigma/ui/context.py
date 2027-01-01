"""What every part of the window shares: the session, error reporting and change signals."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.i18n import tr
from fitthesigma.session import Session
from fitthesigma.ui.recorder import Recorder
from fitthesigma.ui.settings import Settings


class Context(QObject):
    changed = Signal()  # the project changed; sent once per batch of changes
    message = Signal(str, str)  # text, level: "info" | "error"
    open_item = Signal(str)  # show this item in a tab
    selection = Signal()  # the active document, panel, trace or column changed
    preview_changed = Signal()  # the dashed curve of the fit panel
    range_changed = Signal()  # the x range chosen for fits and analysis

    def __init__(self, settings: Settings | None = None, session: Session | None = None, recorder: Recorder | None = None):
        super().__init__()
        self.settings = settings or Settings()
        self.session = session or Session(tr)
        self.recorder = recorder or Recorder(self.session)
        self.item_id = ""  # document in the active tab
        self.panel = 0  # selected panel and trace of the active graph
        self.trace = 0
        self.columns: list[str] = []  # ids of the columns selected in the active table
        self.x_range: tuple[float | None, float | None] = (None, None)
        self.preview: Callable | None = None  # a curve to draw while choosing starting values
        self._timer = QTimer(self, singleShot=True, interval=0)
        self._timer.timeout.connect(self.changed)
        self.session.project.subscribe(self._timer.start)
        self.recorder.message.connect(self.message)
        self.recorder.opened.connect(self.open_item)

    def close(self) -> None:
        self.session.project.unsubscribe(self._timer.start)
        self.recorder.message.disconnect(self.message)
        self.recorder.opened.disconnect(self.open_item)
        self._timer.stop()

    @property
    def project(self):
        return self.session.project

    @property
    def item(self):
        return self.project.get(self.item_id)

    def flush(self) -> None:
        """Deliver a pending change notification now."""
        if self._timer.isActive():
            self._timer.stop()
            self.changed.emit()

    def do(self, action: Callable, *args, **kwargs):
        """Run a command; problems become a message instead of an exception. None on failure."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return action(*args, **kwargs)
        except FitTheSigmaError as exc:
            self.message.emit(tr(str(exc)), "error")
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def select(self, *, item: str | None = None, panel: int | None = None, trace: int | None = None,
               columns: list[str] | None = None) -> None:
        before = (self.item_id, self.panel, self.trace, self.columns)
        if item is not None and item != self.item_id:
            self.item_id, self.panel, self.trace, self.columns = item, 0, 0, []
        if panel is not None and panel != self.panel:
            self.panel, self.trace = panel, 0
        if trace is not None:
            self.trace = trace
        if columns is not None:
            self.columns = columns
        if before != (self.item_id, self.panel, self.trace, self.columns):
            self.selection.emit()

    def set_range(self, low: float | None, high: float | None) -> None:
        if (low, high) != self.x_range:
            self.x_range = (low, high)
            self.range_changed.emit()
