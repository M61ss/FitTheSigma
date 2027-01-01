"""Line icons, drawn from short SVG paths so they follow the theme and stay sharp."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap

from fitthesigma.ui import theme

_PATHS = {
    "table": "M4 5h16v14H4zM4 10h16M4 14.5h16M10 5v14",
    "matrix": "M4 4h16v16H4zM9.3 4v16M14.7 4v16M4 9.3h16M4 14.7h16",
    "surface": "M3.500 15l8-4.500 9 3.500-8 5zM7.500 12.800c1.500-1 2-8.300 4.500-8.300s2.500 6.800 4.500 8M8 17l8-4.700",
    "graph": "M4 4v16h16M7 16c3 0 3.5-9 6.5-9s3 5 6.5 5",
    "note": "M6 3.5h9l4 4v13H6zM9 11h7M9 14.5h7M9 7.5h3",
    "script": "M8.5 7.5L4 12l4.5 4.5M15.5 7.5L20 12l-4.5 4.5M13.5 5l-3 14",
    "fit": "M4 4v16h16M7 17.5L20 6M8 12.5v.01M12 15v.01M13.5 8.5v.01M18 11v.01",
    "analysis": "M3 12h3l2.5-7 4 14 3-10 1.5 3h4",
    "import": "M12 4v11M7.5 10.5L12 15l4.5-4.5M4 19.5h16",
    "export": "M12 15V4M7.5 8.5L12 4l4.5 4.5M4 19.5h16",
    "open": "M3.5 18.5v-13h6l2 2.5h9v10.5z",
    "save": "M4.5 4.5h12l3 3v12h-15zM8 4.5v5h7v-5M8 19.5v-6h8v6",
    "new": "M6 3.5h8l4.5 4.5v12.5H6zM14 3.5V8h4.5",
    "undo": "M8 5L4 9l4 4M4 9h10a5.5 5.5 0 010 11H9",
    "redo": "M16 5l4 4-4 4M20 9H10a5.5 5.5 0 000 11h5",
    "pan": "M12 3v18M3 12h18M12 3l-2.5 2.5M12 3l2.5 2.5M12 21l-2.5-2.5M12 21l2.5-2.5M3 12l2.5-2.5M3 12l2.5 2.5M21 12l-2.5-2.5M21 12l-2.5 2.5",
    "zoom": "M10.5 4a6.5 6.5 0 100 13 6.5 6.5 0 000-13zM15.5 15.5L20.5 20.5M10.5 7.5v6M7.5 10.5h6",
    "range": "M7 4v16M17 4v16M7 12h10M9.5 9.5L7 12l2.5 2.5M14.5 9.5L17 12l-2.5 2.5",
    "exclude": "M12 4a8 8 0 100 16 8 8 0 000-16zM6.5 6.5l11 11",
    "cursors": "M8 3.5v17M16 3.5v17M5.5 14a2.5 2.500 0 105 0 2.5 2.500 0 10-5 0zM13.500 9a2.5 2.500 0 105 0 2.5 2.500 0 10-5 0z",
    "profile": "M4 4h16v16H4zM7 17L17 7M5.800 15.800l2.400 2.400M15.800 5.800l2.400 2.400",
    "text": "M5 6V4.5h14V6M12 4.5v15M9 19.5h6",
    "autoscale": "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5M8 8h8v8H8z",
    "calculator": "M5.5 3.5h13v17h-13zM8.5 7h7M9 11.5v.01M12 11.5v.01M15 11.5v.01M9 14.5v.01M12 14.5v.01M15 14.5v.01M9 17.5v.01M12 17.5v.01M15 17.5v.01",
    "plus": "M12 5v14M5 12h14",
    "close": "M6.5 6.5l11 11M17.5 6.5l-11 11",
    "run": "M7 4.5l12 7.5-12 7.5z",
    "stop": "M6.5 6.5h11v11h-11z",
    "search": "M10.5 4a6.5 6.5 0 100 13 6.5 6.5 0 000-13zM15.5 15.5L20.5 20.5",
    "check": "M5 12.5l4.5 4.5L19 7",
    "down": "M6 9.5l6 6 6-6",
    "right": "M9.5 6l6 6-6 6",
    "eye": "M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12zM12 9.3a2.7 2.7 0 100 5.4 2.7 2.7 0 000-5.4z",
    "hidden": "M4 4l16 16M6.5 7.5C4 9.300 2.500 12 2.500 12S6 18.500 12 18.500c1.800 0 3.300-.6 4.600-1.300M10 5.700c.6-.1 1.300-.2 2-.2 6 0 9.500 6.500 9.500 6.500s-.8 1.500-2.300 3.100",
    "delete": "M4.500 6.500h15M9 6.500v-2.500h6v2.500M6.500 6.500l1 14h9l1-14",
    "formula": "M17.500 5.500V4H6.500l6 8-6 8h11v-1.500",
    "console": "M4 5h16v14H4zM7.500 9.500l3 2.500-3 2.500M12.500 15h4",
    "split": "M4 5h16v14H4zM12 5v14",
    "logo": "M3.500 3.500h17v17h-17zM6 16.500c3.500 0 3.500-9 6.500-9s2.500 5.500 5.500 5.500",
}


@lru_cache(maxsize=512)
def _pixmap(name: str, color: str, size: int) -> QPixmap:
    from PySide6.QtSvg import QSvgRenderer

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{_PATHS[name]}" fill="none" '
           f'stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def icon(name: str, color: str | None = None) -> QIcon:
    out = QIcon()
    for size in (16, 20, 24, 32, 48):
        out.addPixmap(_pixmap(name, color or theme.current.ink, size))
        out.addPixmap(_pixmap(name, theme.current.line, size), QIcon.Mode.Disabled)
    return out


def pixmap(name: str, size: int, color: str | None = None) -> QPixmap:
    return _pixmap(name, color or theme.current.ink, size)
