"""Colours and style sheet of the interface, light and dark."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    dark: bool
    window: str
    panel: str
    field: str
    ink: str
    muted: str
    line: str
    accent: str
    accent_ink: str  # text on accent
    soft: str  # selection
    hover: str
    desk: str  # behind the figure page
    ruling: str  # graph-paper lines on the desk
    warning: str
    error: str


LIGHT = Theme(False, "#e8edef", "#f5f7f8", "#ffffff", "#1b2730", "#586772", "#cbd4d9", "#0b6e75", "#ffffff", "#cfe5e6",
              "#e0e8ea", "#dfe8e9", "#cbdcdd", "#8a5a00", "#b3262b")
DARK = Theme(True, "#151a1e", "#1d2429", "#12171a", "#e3e9ec", "#94a2ab", "#333e46", "#4bb8b7", "#0b1d1e", "#1f4547",
             "#28323a", "#10171a", "#1b2a2d", "#f0b955", "#ff8b87")

current = LIGHT


def wants_dark(preference: str) -> bool:
    if preference in ("light", "dark"):
        return preference == "dark"
    return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark


def apply(app: QApplication, preference: str) -> Theme:
    global current
    current = t = DARK if wants_dark(preference) else LIGHT
    app.setStyle("Fusion")
    palette = QPalette()
    role = QPalette.ColorRole
    for r, c in {role.Window: t.panel, role.WindowText: t.ink, role.Base: t.field, role.AlternateBase: t.panel,
                 role.Text: t.ink, role.Button: t.panel, role.ButtonText: t.ink, role.Highlight: t.soft,
                 role.HighlightedText: t.ink, role.ToolTipBase: t.ink, role.ToolTipText: t.panel, role.Link: t.accent,
                 role.PlaceholderText: t.muted, role.Mid: t.line, role.Accent: t.accent}.items():
        palette.setColor(r, QColor(c))
    for r in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, r, QColor(t.muted))
    app.setPalette(palette)
    app.setStyleSheet(_sheet(t))
    return t


def _picture(t: Theme, name: str, color: str) -> str:
    """Style sheets can only show images from files, so small icons are written next to the settings."""
    from fitthesigma.ui import icons
    from fitthesigma.ui.settings import config_dir

    path = config_dir() / f"{name}-{'dark' if t.dark else 'light'}.png"
    icons.pixmap(name, 24, color).save(str(path))
    return path.as_posix()


def _sheet(t: Theme) -> str:
    arrow, check = _picture(t, "down", t.muted), _picture(t, "check", t.accent_ink)
    return f"""
QMainWindow, QDialog {{ background: {t.window}; }}
QWidget#side {{ background: {t.panel}; }}
QMenuBar {{ background: {t.window}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 4px 9px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {t.hover}; }}
QMenu {{ background: {t.field}; border: 1px solid {t.line}; padding: 4px; }}
QMenu::item {{ padding: 5px 26px 5px 10px; border-radius: 3px; }}
QMenu::item:selected {{ background: {t.soft}; }}
QMenu::item:disabled {{ color: {t.muted}; }}
QMenu::separator {{ height: 1px; background: {t.line}; margin: 4px 6px; }}
QMenu::icon {{ padding-left: 6px; }}
QToolBar {{ background: {t.window}; border: none; spacing: 2px; padding: 3px 6px; }}
QToolBar::separator {{ width: 1px; background: {t.line}; margin: 5px 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 4px 7px; }}
QToolButton:hover {{ background: {t.hover}; }}
QToolButton:pressed, QToolButton:checked {{ background: {t.soft}; }}
QToolButton:focus {{ border-color: {t.accent}; }}
QToolButton::menu-indicator {{ image: none; }}
QPushButton {{ background: {t.field}; border: 1px solid {t.line}; border-radius: 5px; padding: 5px 13px; }}
QPushButton:hover {{ background: {t.hover}; }}
QPushButton:pressed {{ background: {t.soft}; }}
QPushButton:focus {{ border-color: {t.accent}; }}
QPushButton:disabled {{ color: {t.muted}; background: {t.panel}; }}
QPushButton[primary="true"] {{ background: {t.accent}; color: {t.accent_ink}; border-color: {t.accent}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {QColor(t.accent).lighter(112).name()}; }}
QPushButton[primary="true"]:focus {{ border: 2px solid {t.ink}; padding: 4px 12px; }}
QPushButton[primary="true"]:disabled {{ background: {t.line}; color: {t.muted}; border-color: {t.line}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
  background: {t.field}; border: 1px solid {t.line}; border-radius: 4px; padding: 3px 6px;
  selection-background-color: {t.soft}; selection-color: {t.ink}; }}
QLineEdit, QComboBox {{ min-height: 18px; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {t.accent}; }}
QLineEdit[invalid="true"] {{ border-color: {t.error}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {t.muted}; background: {t.panel}; }}
QPlainTextEdit#editor, QPlainTextEdit#console {{ border: none; border-radius: 0; }}
QToolButton[role="section"]:hover {{ color: {t.accent}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: url("{arrow}"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {t.field}; border: 1px solid {t.line}; selection-background-color: {t.soft};
  selection-color: {t.ink}; outline: none; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator, QListView::indicator {{ width: 14px; height: 14px; border: 1px solid {t.muted}; border-radius: 3px;
  background: {t.field}; }}
QCheckBox::indicator:hover {{ border-color: {t.accent}; }}
QCheckBox::indicator:checked, QListView::indicator:checked {{ background: {t.accent}; border-color: {t.accent};
  image: url("{check}"); }}
QCheckBox:focus {{ color: {t.accent}; }}
QTreeView, QListView, QTableView {{ background: {t.panel}; border: none; outline: none;
  selection-background-color: {t.soft}; selection-color: {t.ink}; }}
QTreeView::item {{ padding: 4px 2px; border: none; }}
QTreeView::item:hover, QListView::item:hover {{ background: {t.hover}; }}
QTreeView::item:selected, QListView::item:selected {{ background: {t.soft}; color: {t.ink}; }}
QListView::item {{ padding: 5px 6px; }}
QTableView {{ background: {t.field}; gridline-color: {QColor(t.line).lighter(108).name() if not t.dark else t.hover}; }}
QTableView#small {{ border: 1px solid {t.line}; border-radius: 4px; }}
QHeaderView {{ background: {t.panel}; }}
QHeaderView::section {{ background: {t.panel}; border: none; border-right: 1px solid {t.line};
  border-bottom: 1px solid {t.line}; padding: 4px 6px; }}
QHeaderView::section:checked {{ background: {t.soft}; }}
QTableCornerButton::section {{ background: {t.panel}; border: none; border-right: 1px solid {t.line};
  border-bottom: 1px solid {t.line}; }}
QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {t.muted}; padding: 7px 12px; border: none;
  border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {t.ink}; }}
QTabBar::tab:selected {{ color: {t.ink}; border-bottom-color: {t.accent}; }}
QTabBar::tab:focus {{ color: {t.accent}; }}
QTabWidget#documents > QTabBar::tab:selected {{ background: {t.panel}; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {t.window}; padding: 5px 8px; }}
QSplitter::handle, QMainWindow::separator {{ background: {t.line}; width: 1px; height: 1px; }}
QMainWindow::separator:hover, QSplitter::handle:hover {{ background: {t.accent}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: {t.line}; border-radius: 4px; margin: 2px; min-height: 26px; min-width: 26px; }}
QScrollBar::handle:hover {{ background: {t.muted}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none;
  width: 0; height: 0; }}
QStatusBar {{ background: {t.window}; color: {t.muted}; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background: {t.ink}; color: {t.panel}; border: none; padding: 5px 7px; }}
QLabel[role="muted"] {{ color: {t.muted}; }}
QLabel[role="heading"] {{ font-weight: 600; }}
QLabel[role="error"] {{ color: {t.error}; }}
QLabel[role="warning"] {{ color: {t.warning}; }}
QLabel[role="title"] {{ font-size: 22px; font-weight: 600; }}
QToolButton[role="section"], QToolButton[role="section"]:checked {{ background: transparent; font-weight: 600; border: none; border-top: 1px solid {t.line}; border-radius: 0;
  padding: 8px 4px; text-align: left; }}
QFrame#banner {{ background: {t.ink}; border-radius: 6px; }}
QFrame#banner QLabel {{ color: {t.panel}; }}
QFrame#banner QToolButton {{ color: {t.panel}; }}
QFrame#banner QToolButton:hover {{ background: {t.muted}; }}
"""
