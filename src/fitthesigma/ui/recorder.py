"""Measuring: the readings of an instrument go to a table while the rest of the app stays usable."""

from __future__ import annotations

import contextlib
import queue
import re
import time

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.i18n import tr
from fitthesigma.io import instruments
from fitthesigma.session import Session

PAUSE, LONGEST_PAUSE = 200, 2000  # ms between two updates of the table
SILENCE = 4.0  # s without readings before saying so
MOST_AT_ONCE = 50_000  # readings added in one update


class Recorder(QObject):
    """One measurement at a time. It outlives the window, which is made again when the theme or the language changes."""

    changed = Signal()
    message = Signal(str, str)  # text, level
    opened = Signal(str)  # a table or graph to show

    def __init__(self, session: Session):
        super().__init__()
        self.session = session
        self.listener: instruments.Listener | None = None
        self.address = self.name = self.table_id = ""
        self.columns: list[str] = []  # ids, in the order of the readings; the first is the time
        self.rows, self.last, self.plot = 0, [], True
        self._heard = self._busy_from = 0.0
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self.update_table)

    @property
    def running(self) -> bool:
        return self.listener is not None

    @property
    def table(self):
        return self.session.project.get(self.table_id)

    def start(self, listener: instruments.Listener, name: str, plot: bool = True) -> None:
        self.stop()
        self.listener, self.address, self.name, self.plot = listener, listener.settings[0], name, plot
        self.table_id, self.columns, self.rows, self.last = "", [], 0, []
        self._heard = time.monotonic()
        listener.start()
        self._timer.start(PAUSE)
        self.changed.emit()

    def stop(self) -> None:
        """Keep what has arrived and let the instrument go."""
        if self.listener is None:
            return
        self.listener.stop()
        self._timer.stop()
        with contextlib.suppress(FitTheSigmaError):
            self._take()
        self.listener = None
        if self.table is not None:
            self.session._announce(f"# {self.rows} rows measured from {self.address!r} into {self.table.name!r}")
        self.changed.emit()

    def _finish(self, text: str, level: str) -> None:
        self.stop()
        self.message.emit(text, level)

    def update_table(self) -> None:
        listener = self.listener
        if listener is None:
            return
        self._busy_from = time.monotonic()
        if not self.session.project.busy:
            ended = not listener.is_alive()  # asked before emptying the queue, or the last readings could be lost
            if self.table_id and self.table is None:
                self._finish(tr("The table being measured is gone, so the measurement has stopped"), "info")
                return
            try:
                arrived = self._take()
            except FitTheSigmaError as exc:
                self._finish(tr(str(exc)), "error")
                return
            if ended and listener.readings.empty():
                self._finish(tr(str(listener.problem or "")), "error")
                return
            self._complain(arrived)
        QTimer.singleShot(0, self._again)  # after the window has shown the new rows

    def _again(self) -> None:
        """Leave at least three quarters of the time to the person, however long the drawing takes."""
        if self.running:
            self._timer.start(min(max(PAUSE, int(3000 * (time.monotonic() - self._busy_from))), LONGEST_PAUSE))

    def _complain(self, arrived: int) -> None:
        now = time.monotonic()
        if arrived:
            self._heard = now
        elif not self.rows and now - self._heard > max(SILENCE, 2 * self.listener.interval if self.listener.question else 0):
            self._heard = float("inf")  # once is enough
            if self.listener.unread:
                text = tr('There are no numbers in what {address} sends: "{line}"', address=self.address, line=self.listener.unread)
            else:
                text = tr("Nothing arrives from {address}. Check the speed, the question and the cable.", address=self.address)
            self.message.emit(text, "error")

    def _take(self) -> int:
        """Move the readings that have arrived to the table."""
        readings = []
        with contextlib.suppress(queue.Empty):
            while len(readings) < MOST_AT_ONCE:
                readings.append(self.listener.readings.get_nowait())
        if not readings:
            return 0
        if not self.table_id:
            self._create()
        table = self.table
        if table is None:
            return 0
        values = np.array([(t, *v) for t, v in readings])
        kept = {c.id: c.name for c in table.columns if not c.formula}
        new = {kept[key]: values[:, i] for i, key in enumerate(self.columns) if key in kept}
        if not new:
            raise FitTheSigmaError("The columns being measured are gone, so the measurement has stopped")
        self.session.append(table.name, new)
        self.rows += len(readings)
        self.last = readings[-1][1]
        self.changed.emit()
        return len(readings)

    def _create(self) -> None:
        names = self.listener.fields.names
        names = [n or ("y" if len(names) == 1 else f"y{i}") for i, n in enumerate(names, 1)]
        graph = None
        with self.session.group(tr("New measurement")):
            name = self.session.new_table(self.name or tr("Measurement"), {"t (s)": []})
            ids = [self.session.project.by_name("tables", name).columns[0].id]
            for column in names:
                match = re.fullmatch(r"(.+?)\s*[(\[]([^()\[\]]*)[)\]]", column)
                made = self.session.add_column(name, *([match[1]] if match else [column]), unit=match[2] if match else "")
                ids.append(self.session.project.by_name("tables", name).column(made).id)
            table = self.session.project.by_name("tables", name)
            if self.plot:
                graph = self.session.plot(name, "t", [c.name for c in table.columns[1:]], "line")
        self.table_id, self.columns = table.id, ids
        self.opened.emit(table.id)
        if graph:
            self.opened.emit(self.session.project.by_name("graphs", graph).id)
