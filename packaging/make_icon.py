"""Draws the app icon: a damped oscillation measured on graph paper.

    python packaging/make_icon.py

Writes icon.png and icon.ico in the package and icon.icns in packaging/.
"""

import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen

ROOT = Path(__file__).resolve().parent.parent
PAPER, RULE, CURVE, POINT = "#E9F2F0", "#A9CBC6", "#0B6E74", "#E4572E"


def wave(t: float) -> float:
    return 0.5 - 0.40 * math.exp(-1.25 * t) * math.cos(2 * math.pi * 1.35 * t)


def draw(size: int) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 64, size / 64)
    small = size < 40  # fewer, heavier marks where details would blur
    page = QPainterPath()
    page.addRoundedRect(QRectF(2, 2, 60, 60), 12, 12)
    p.fillPath(page, QColor(PAPER))
    p.setClipPath(page)
    p.setPen(QPen(QColor(RULE), 1.6 if small else 0.9))
    for k in range(1, 4 if small else 6):
        at = 2 + k * (60 / (4 if small else 6))
        p.drawLine(QPointF(at, 2), QPointF(at, 62))
        p.drawLine(QPointF(2, at), QPointF(62, at))
    curve = QPainterPath()
    for i in range(121):
        t = i / 120
        spot = QPointF(2 + 60 * t, 8 + 48 * wave(t))
        curve.lineTo(spot) if i else curve.moveTo(spot)
    p.setPen(QPen(QColor(CURVE), 6.5 if small else 4.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
    p.drawPath(curve)
    p.setClipping(False)
    for t, off in ((0.37, 0.0), (0.74, 0.0)) if small else ((0.17, 0.03), (0.37, -0.02), (0.56, 0.03), (0.74, -0.02)):
        x, y = 2 + 60 * t, 8 + 48 * (wave(t) + off)
        if not small:
            p.setPen(QPen(QColor(POINT), 1.8))
            p.drawLine(QPointF(x, y - 7), QPointF(x, y + 7))
            p.drawLine(QPointF(x - 2.6, y - 7), QPointF(x + 2.6, y - 7))
            p.drawLine(QPointF(x - 2.6, y + 7), QPointF(x + 2.6, y + 7))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(POINT))
        p.drawEllipse(QPointF(x, y), 5.2 if small else 3.7, 5.2 if small else 3.7)
    p.end()
    return image


def as_pil(image: QImage) -> Image.Image:
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return Image.frombytes("RGBA", (image.width(), image.height()), bytes(image.constBits()), "raw", "RGBA", image.bytesPerLine())


if __name__ == "__main__":
    app = QGuiApplication([])
    resources = ROOT / "src" / "fitthesigma" / "resources"
    sizes = (16, 20, 24, 32, 40, 48, 64, 128, 256)
    pictures = [as_pil(draw(s)) for s in sizes]
    pictures[-1].save(resources / "icon.png", optimize=True)
    pictures[-1].save(resources / "icon.ico", sizes=[(s, s) for s in sizes], append_images=pictures[:-1])
    as_pil(draw(1024)).save(ROOT / "packaging" / "icon.icns")
