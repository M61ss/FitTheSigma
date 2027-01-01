"""The first page: start from data, a project or an example."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from fitthesigma import APP_NAME
from fitthesigma.examples import EXAMPLES
from fitthesigma.i18n import tr
from fitthesigma.ui import icons, theme
from fitthesigma.ui.context import Context
from fitthesigma.ui.widgets import button, label


class Welcome(QWidget):
    new_table = Signal()
    import_data = Signal()
    open_project = Signal()
    open_recent = Signal(str)
    example = Signal(int)

    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        self.setMinimumWidth(420)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(56, 48, 24, 40)
        column = QVBoxLayout()
        column.setSpacing(6)
        outer.addLayout(column)
        outer.addStretch()
        column.addWidget(label(APP_NAME, "title", wrap=False))
        text = label(tr("Open your measurements, plot them, fit them, and export the figure."), "muted")
        text.setMaximumWidth(420)
        column.addWidget(text)
        column.addSpacing(14)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(button(tr("Import data…"), self.import_data.emit, "import", primary=True))
        row.addWidget(button(tr("New table"), self.new_table.emit, "table"))
        row.addWidget(button(tr("Open project…"), self.open_project.emit, "open"))
        row.addStretch()
        column.addLayout(row)
        column.addSpacing(22)
        column.addWidget(label(tr("Learn from an example"), "heading"))
        for i, (title, text, _) in enumerate(EXAMPLES):
            column.addWidget(self._link("graph", tr(title), tr(text), lambda _=False, k=i: self.example.emit(k)))
        recent = [p for p in ctx.settings["recent"] if Path(p).exists()][:5]
        if recent:
            column.addSpacing(16)
            column.addWidget(label(tr("Recent projects"), "heading"))
            for path in recent:
                column.addWidget(self._link("open", Path(path).stem, str(Path(path).parent),
                                            lambda _=False, p=path: self.open_recent.emit(p)))
        column.addStretch()
        column.addWidget(QLabel(tr("Drop a file anywhere in the window to import it. Ctrl+K finds any command.")))

    def _link(self, icon: str, title: str, detail: str, action) -> QToolButton:
        b = QToolButton()
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        b.setIcon(icons.icon(icon, theme.current.accent))
        b.setText(f"{title}   {detail}" if len(detail) < 60 else title)
        b.setToolTip(detail)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(action)
        return b

    def paintEvent(self, event):
        """Graph paper with a damped oscillation measured on it."""
        painter = QPainter(self)
        t = theme.current
        painter.fillRect(self.rect(), QColor(t.desk))
        w, h = self.width(), self.height()
        fine, bold = QColor(t.ruling), QColor(t.ruling).darker(108) if not t.dark else QColor(t.ruling).lighter(135)
        for color, step in ((fine, 12), (bold, 60)):
            painter.setPen(QPen(color, 1))
            painter.drawLines([QLineF(x + 0.5, 0, x + 0.5, h) for x in range(0, w, step)]
                              + [QLineF(0, y + 0.5, w, y + 0.5) for y in range(0, h, step)])
        left = 620
        if w - left < 160:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle, height = h * 0.5, min(h * 0.32, 210)

        def curve(x):
            s = 9.5 * (x - left) / max(w - left, 560)
            return middle - height * math.exp(-s / 4.2) * math.cos(1.9 * s)

        painter.setPen(QPen(QColor(t.accent), 2))
        painter.drawPolyline(QPolygonF([QPointF(x, curve(x)) for x in range(left, w + 3, 3)]))
        ink = QColor(t.ink)
        for i, x in enumerate(range(left + 24, w, 48)):
            y = curve(x) + 11 * math.sin(i * 2.4 + 1)
            painter.setPen(QPen(ink, 1.2))
            painter.drawLines([QLineF(x, y - 14, x, y + 14), QLineF(x - 4, y - 14, x + 4, y - 14),
                               QLineF(x - 4, y + 14, x + 4, y + 14)])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ink)
            painter.drawEllipse(QRectF(x - 3.5, y - 3.5, 7, 7))
