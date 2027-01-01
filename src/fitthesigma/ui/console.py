"""Python console and script runner. Scripts see the session as ``sp`` and NumPy as ``np``."""

from __future__ import annotations

import code
import contextlib
import io
import sys
import time
import traceback

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.i18n import tr
from fitthesigma.ui import theme
from fitthesigma.ui.context import Context
from fitthesigma.ui.widgets import tool


def mono(size: int = 10) -> QFont:
    font = QFont(["Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Courier New"])
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSize(size)
    return font


class Stopped(BaseException):
    """Raised inside a script when the user presses Stop."""


class _Writer(io.TextIOBase):
    def __init__(self, emit):
        self.emit = emit

    def writable(self):
        return True

    def write(self, text):
        self.emit(text)
        return len(text)


class Runner(QObject):
    """Runs code in the interface thread, letting the window breathe so that Stop works."""

    output = Signal(str, str)  # text, kind: "out" | "error" | "command"
    running = Signal(bool)

    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        self.busy = False
        self._stop = False
        self._last = 0.0
        self.namespace: dict = {}
        self.reset()

    def reset(self) -> None:
        import numpy
        import scipy

        self.namespace.clear()
        self.namespace.update(__name__="__console__", sp=self.ctx.session, np=numpy, scipy=scipy)

    def stop(self) -> None:
        self._stop = True

    def _trace(self, frame, event, arg):
        """Called for every line of the user's code, and only of theirs."""
        if not frame.f_code.co_filename.startswith("<"):
            return None
        now = time.monotonic()
        if now - self._last > 0.05:
            self._last = now
            QApplication.processEvents()
        if self._stop:
            raise Stopped
        return self._trace

    def execute(self, compiled) -> bool:
        if self.busy:
            return False
        self.busy, self._stop, self._last = True, False, time.monotonic()
        self.running.emit(True)
        out, err = _Writer(lambda s: self.output.emit(s, "out")), _Writer(lambda s: self.output.emit(s, "error"))
        ok = False
        previous = sys.gettrace()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                sys.settrace(self._trace)
                try:
                    exec(compiled, self.namespace)  # noqa: S102 - running the user's own code is the point
                finally:
                    sys.settrace(previous)
            ok = True
        except Stopped:
            self.output.emit(tr("Stopped") + "\n", "error")
        except SystemExit:
            ok = True
        except FitTheSigmaError as exc:
            self.output.emit(self._where(exc) + tr(str(exc)) + "\n", "error")
        except BaseException as exc:
            lines = traceback.format_exception(exc)
            keep = [lines[0]] + [line for line in lines[1:-1] if 'File "<' in line] + lines[-1:]
            self.output.emit("".join(keep), "error")
        finally:
            self.busy = False
            self.running.emit(False)
        return ok

    @staticmethod
    def _where(exc) -> str:
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename.startswith("<")]
        return tr("Line {n}: ", n=frames[-1].lineno) if frames and frames[-1].filename != "<console>" else ""

    def run_script(self, name: str, source: str) -> bool:
        try:
            compiled = compile(source, f"<{name}>", "exec")
        except (SyntaxError, ValueError) as exc:
            line = getattr(exc, "lineno", None)
            self.output.emit((tr("Line {n}: ", n=line) if line else "") + f"{exc.args[0]}\n", "error")
            return False
        return self.execute(compiled)


class CommandLine(QLineEdit):
    submitted = Signal(str)

    def __init__(self, runner: Runner):
        super().__init__()
        self.runner = runner
        self.past: list[str] = []
        self.position = 0
        self.setFont(mono())
        self.setPlaceholderText(tr("Python: sp is the project, np is NumPy. Try sp.table(\"…\")"))
        self.setAccessibleName(tr("Python command"))
        self.returnPressed.connect(self._submit)

    def _submit(self) -> None:
        text = self.text()
        if text.strip():
            self.past.append(text)
        self.position = len(self.past)
        self.clear()
        self.submitted.emit(text)

    def event(self, event):
        if event.type() == event.Type.KeyPress and event.key() == Qt.Key.Key_Tab and self.text().strip():
            self._complete()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self.past:
            step = -1 if event.key() == Qt.Key.Key_Up else 1
            self.position = min(max(self.position + step, 0), len(self.past))
            self.setText(self.past[self.position] if self.position < len(self.past) else "")
        else:
            super().keyPressEvent(event)

    def _complete(self) -> None:
        import re
        import rlcompleter

        before = self.text()[: self.cursorPosition()]
        word = re.search(r"[\w.]*$", before).group(0)
        if not word:
            return
        completer = rlcompleter.Completer(self.runner.namespace)
        found: list[str] = []
        while len(found) < 60 and (match := completer.complete(word, len(found))) is not None:
            found.append(match.rstrip("()"))
        found = sorted({f for f in found if not f.split(".")[-1].startswith("_")})
        if not found:
            return
        import os

        common = os.path.commonprefix(found)
        if len(common) > len(word):
            self.insert(common[len(word) :])
        elif len(found) > 1:
            self.runner.output.emit("  ".join(f.split(".")[-1] for f in found) + "\n", "command")


class Console(QWidget):
    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        self.runner = Runner(ctx)
        self.compiler = code.InteractiveInterpreter(self.runner.namespace)
        self.pending: list[str] = []
        self.log = QPlainTextEdit()
        self.log.setObjectName("console")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(mono())
        self.log.setAccessibleName(tr("History"))
        self.prompt = QLabel(">")
        self.prompt.setFont(mono())
        self.line = CommandLine(self.runner)
        self.line.submitted.connect(self.submit)
        self.stop = tool("stop", tr("Stop"), self.runner.stop)
        self.stop.setEnabled(False)
        self.runner.running.connect(self.stop.setEnabled)
        self.runner.output.connect(self.write)
        ctx.session.on_command = lambda text: self.write(text + "\n", "command")
        row = QHBoxLayout()
        row.setContentsMargins(8, 4, 8, 6)
        row.addWidget(self.prompt)
        row.addWidget(self.line)
        row.addWidget(self.stop)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.log)
        layout.addLayout(row)

    def write(self, text: str, kind: str = "out") -> None:
        style = QTextCharFormat()
        t = theme.current
        style.setForeground(QColor({"error": t.error, "command": t.muted}.get(kind, t.ink)))
        bar = self.log.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        cursor = QTextCursor(self.log.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text, style)
        if follow:
            bar.setValue(bar.maximum())

    def submit(self, text: str) -> None:
        self.write(f"{'...' if self.pending else '>'} {text}\n", "out")
        self.pending.append(text)
        source = "\n".join(self.pending)
        try:
            compiled = code.compile_command(source, "<console>", "single")
        except (SyntaxError, ValueError, OverflowError) as exc:
            self.write(f"{exc.args[0]}\n", "error")
            compiled = False
        if compiled is None:
            self.prompt.setText("…")
            return
        self.pending = []
        self.prompt.setText(">")
        if compiled:
            self.runner.execute(compiled)
