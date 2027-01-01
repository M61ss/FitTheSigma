"""Small building blocks used by the panels and dialogs."""

from __future__ import annotations

import html
from collections.abc import Callable, Iterable

from PySide6.QtCore import QPoint, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fitthesigma.core import times
from fitthesigma.core.numbers import parse_number
from fitthesigma.i18n import tr
from fitthesigma.plotting import colors
from fitthesigma.ui import icons, theme


def being_typed(field: QLineEdit) -> bool:
    """The project can change by itself, while measuring: that must not erase what a person is typing."""
    return field.hasFocus() and field.isModified()


class NumberEdit(QLineEdit):
    """A number typed with a point or a comma. Empty means "automatic" and gives None."""

    committed = Signal(object)

    def __init__(self, value: float | None = None, placeholder: str = "", integer: bool = False, required: bool = False):
        super().__init__()
        self.integer, self.required = integer, required
        self.kind = "number"  # or "date", "time": seconds, typed and shown as such
        self.setPlaceholderText(placeholder)
        self._last: float | None = None
        self.set_value(value)
        self.editingFinished.connect(self._commit)
        self.textEdited.connect(lambda: self._mark(self.valid()))

    def value(self) -> float | None:
        if self.kind != "number":
            return times.parse(self.text(), self.kind)
        number = parse_number(self.text())
        return int(number) if number is not None and self.integer and abs(number) < 1e15 else number

    def valid(self) -> bool:
        return self.value() is not None or (not self.text().strip() and not self.required)

    def set_value(self, value: float | None) -> None:
        if being_typed(self):
            return
        self._last = value
        self.setText("" if value is None else f"{value:.10g}" if self.kind == "number" else times.write(value, self.kind, 0))
        if self.kind != "number":  # the field is often narrower than a date
            self.setToolTip(plain_tip(self.text()))
        self.setCursorPosition(0)
        self._mark(True)

    def set_kind(self, kind: str) -> None:
        kind = kind if kind in ("date", "time") else "number"
        if kind != self.kind:
            value, self.kind = self._last, kind
            self.set_value(value)

    def _mark(self, ok: bool) -> None:
        if self.property("invalid") != (not ok):
            self.setProperty("invalid", not ok)
            self.style().unpolish(self)
            self.style().polish(self)

    def _commit(self) -> None:
        self.setModified(False)
        if not self.valid():
            self.set_value(self._last)
        elif self.value() != self._last:
            self._last = self.value()
            self.committed.emit(self._last)


class TextEdit(QLineEdit):
    """A line of text that reports a change once, when editing ends."""

    committed = Signal(str)

    def __init__(self, text: str = "", placeholder: str = ""):
        super().__init__(text)
        self._last = text
        self.setPlaceholderText(placeholder)
        self.editingFinished.connect(self._commit)

    def set_text(self, text: str) -> None:
        if being_typed(self):
            return
        if text != self.text():
            self.setText(text)
            self.setCursorPosition(0)
        self._last = text

    def _commit(self) -> None:
        self.setModified(False)
        if self.text() != self._last:
            self._last = self.text()
            self.committed.emit(self._last)


class Choice(QComboBox):
    """A combo box over (value, label) pairs."""

    chosen = Signal(object)

    def __init__(self, options: Iterable[tuple[object, str]] = ()):
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(6)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.set_options(options)
        self.activated.connect(lambda _: self.chosen.emit(self.currentData()))

    def set_options(self, options: Iterable[tuple[object, str]], keep: bool = True) -> None:
        options = list(options)
        if options == [(self.itemData(i), self.itemText(i)) for i in range(self.count())]:
            return
        value = self.currentData()
        with QSignalBlocker(self):
            self.clear()
            for data, label in options:
                self.addItem(label, data)
            if keep:
                self.set_value(value)

    def set_value(self, value) -> bool:
        index = next((i for i in range(self.count()) if self.itemData(i) == value), -1)
        if index >= 0:
            with QSignalBlocker(self):
                self.setCurrentIndex(index)
        return index >= 0

    def wheelEvent(self, event):  # scrolling a panel must not change values on the way
        event.ignore()


class Check(QCheckBox):
    chosen = Signal(bool)

    def __init__(self, text: str = "", value: bool = False):
        super().__init__(text)
        self.setChecked(value)
        self.clicked.connect(self.chosen)

    def set_value(self, value: bool) -> None:
        with QSignalBlocker(self):
            self.setChecked(value)


class ColorButton(QToolButton):
    """Pick from the palette, or any other colour."""

    chosen = Signal(str)

    def __init__(self, value: str = "c1"):
        super().__init__()
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setIconSize(QSize(34, 16))
        self.setToolTip(tr("Colour"))
        self.setAccessibleName(tr("Colour"))
        menu = QMenu(self)
        for key in [*(f"c{i}" for i in range(1, 9)), "ink"]:
            action = QAction(self._swatch(key), tr(_COLOR_NAMES[key]), menu)
            action.triggered.connect(lambda _=False, k=key: self._pick(k))
            menu.addAction(action)
        menu.addSeparator()
        menu.addAction(tr("Other colour…"), self._other)
        self.setMenu(menu)
        self.set_value(value)

    def set_value(self, value: str) -> None:
        self.value = value
        self.setIcon(self._swatch(value))

    @staticmethod
    def _swatch(value: str) -> QIcon:
        pixmap = QPixmap(68, 32)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(theme.current.line))
        painter.setBrush(QColor(colors.resolve(value, theme.current.dark)))
        painter.drawRoundedRect(QRectF(1, 1, 66, 30), 6, 6)
        painter.end()
        return QIcon(pixmap)

    def _pick(self, value: str) -> None:
        self.set_value(value)
        self.chosen.emit(value)

    def _other(self) -> None:
        color = QColorDialog.getColor(QColor(colors.resolve(self.value)), self, tr("Colour"))
        if color.isValid():
            self._pick(color.name())


_COLOR_NAMES = {"c1": "Blue", "c2": "Orange", "c3": "Teal", "c4": "Yellow", "c5": "Pink", "c6": "Green", "c7": "Violet",
                "c8": "Red", "ink": "Black"}


def add_checkable(box: QListWidget, text: str, value: str, on: bool) -> None:
    item = QListWidgetItem(text)
    item.setData(Qt.ItemDataRole.UserRole, value)
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
    box.addItem(item)


def checked_items(box: QListWidget) -> list[str]:
    items = [box.item(i) for i in range(box.count())]
    return [i.data(Qt.ItemDataRole.UserRole) for i in items if i.checkState() == Qt.CheckState.Checked]


class Section(QWidget):
    """A titled group of controls that can be folded."""

    def __init__(self, title: str, expanded: bool = True):
        super().__init__()
        self.button = QToolButton(text=title, checkable=True, checked=expanded)
        self.button.setProperty("role", "section")
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.body = QWidget()
        self.form = QFormLayout(self.body)
        self.form.setContentsMargins(4, 0, 4, 10)
        self.form.setHorizontalSpacing(10)
        self.form.setVerticalSpacing(6)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.button)
        layout.addWidget(self.body)
        self.button.toggled.connect(self._toggle)
        self._toggle(expanded)

    def _toggle(self, on: bool) -> None:
        self.body.setVisible(on)
        self.button.setIcon(icons.icon("down" if on else "right", theme.current.muted))

    def row(self, label: str, widget) -> QLabel:
        text = QLabel()
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setText(label)
        self.form.addRow(text, widget)
        if isinstance(widget, QWidget):
            text.setBuddy(widget)
            if not widget.accessibleName():
                widget.setAccessibleName(label)
        return text

    def wide(self, widget) -> None:
        self.form.addRow(widget)


def plain_tip(text: str) -> str:
    """Text for a tooltip that contains names from files. Qt would read "<img src=...>" as HTML and open the address."""
    return f"<span>{html.escape(text)}</span>".replace("\n", "<br>") if "<" in text else text


def label(text: str = "", role: str = "", wrap: bool = True, rich: bool = False) -> QLabel:
    """``rich`` allows HTML. Never use it for names or texts from files without html.escape."""
    out = QLabel()
    out.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    out.setText(text)
    out.setWordWrap(wrap)
    if role:
        out.setProperty("role", role)
    return out


def set_role(widget: QLabel, role: str) -> None:
    if widget.property("role") != role:
        widget.setProperty("role", role)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def button(text: str, action: Callable | None = None, icon: str = "", primary: bool = False, tip: str = "") -> QPushButton:
    out = QPushButton(text)
    if icon:
        out.setIcon(icons.icon(icon, theme.current.accent_ink if primary else None))
    if primary:
        out.setProperty("primary", True)
    if tip:
        out.setToolTip(tip)
    if action:
        out.clicked.connect(lambda: action())
    return out


def popup(menu: QMenu, position: QPoint) -> None:
    """Show a context menu and wait. In one place, so that tests can look at menus without waiting."""
    menu.exec(position)
    menu.deleteLater()


def tool(icon: str, tip: str, action: Callable | None = None, text: str = "", checkable: bool = False) -> QToolButton:
    out = QToolButton()
    out.setIcon(icons.icon(icon))
    out.setToolTip(tip)
    out.setAccessibleName(tip)
    out.setCheckable(checkable)
    if text:
        out.setText(text)
        out.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    if action:
        out.clicked.connect(lambda: action())
    return out
