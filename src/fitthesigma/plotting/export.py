"""Saving figures as PDF, SVG, PNG, JPEG or TIFF, at their real size in millimetres."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QMarginsF, QRectF, QSizeF
from PySide6.QtGui import QGuiApplication, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import Graph
from fitthesigma.plotting.figure import Figure, U, size
from fitthesigma.plotting.source import Source

FORMATS = {"PDF": ".pdf", "SVG": ".svg", "PNG": ".png", "TIFF": ".tiff", "JPEG": ".jpg"}


_app = None


def ensure_application() -> None:
    """Qt crashes when it draws text without an application object: scripts outside the app need one."""
    global _app
    if QGuiApplication.instance() is None:
        _app = QGuiApplication(["fitthesigma"])


def render(graph: Graph, source: Source, dpi: float = 150, dark: bool = False, transparent: bool = False) -> QImage:
    ensure_application()
    w, h = size(graph)
    scale = dpi / 72 / U
    pixels_w, pixels_h = max(1, round(w * scale)), max(1, round(h * scale))
    if pixels_w * pixels_h > 400_000_000:
        raise FitTheSigmaError("The image would be too large. Lower the resolution or the figure size.")
    image = QImage(pixels_w, pixels_h, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    image.setDotsPerMeterX(round(dpi / 0.0254))
    image.setDotsPerMeterY(round(dpi / 0.0254))
    painter = QPainter(image)
    try:
        painter.scale(scale, scale)
        Figure(graph, source, dark).paint(painter, 1 / scale, background=not transparent)
    finally:
        painter.end()
    return image


def export(graph: Graph, source: Source, path: str | Path, dpi: float = 300, transparent: bool = False) -> Path:
    ensure_application()
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        _pdf(graph, source, path, transparent)
    elif suffix == ".svg":
        _svg(graph, source, path, transparent)
    elif suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        image = render(graph, source, dpi, transparent=transparent and suffix not in (".jpg", ".jpeg"))
        if suffix in (".jpg", ".jpeg"):
            image = image.convertToFormat(QImage.Format.Format_RGB32)
        if suffix in (".tif", ".tiff"):
            _tiff(image, path, dpi)
        elif not image.save(str(path), quality=95 if suffix.startswith(".j") else -1):
            raise FitTheSigmaError(f"{path.name} cannot be written. Is it open in another program?")
    else:
        raise FitTheSigmaError(f"Figures cannot be saved as {suffix or 'a file without extension'}")
    return path


def _open_for_writing(path: Path):
    try:
        return path.open("wb")
    except OSError:
        raise FitTheSigmaError(f"{path.name} cannot be written. Is it open in another program?") from None


def _pdf(graph, source, path, transparent) -> None:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    writer = QPdfWriter(buffer)
    writer.setCreator("FitTheSigma")
    writer.setTitle(graph.name)
    writer.setResolution(1200)
    writer.setPageLayout(QPageLayout(QPageSize(QSizeF(graph.width, graph.height), QPageSize.Unit.Millimeter),
                                     QPageLayout.Orientation.Portrait, QMarginsF(0, 0, 0, 0)))
    painter = QPainter(writer)
    scale = 1200 / 72 / U
    painter.scale(scale, scale)
    Figure(graph, source).paint(painter, 0.06 * U, background=not transparent)
    painter.end()
    with _open_for_writing(path) as stream:
        stream.write(bytes(buffer.data()))


def _svg(graph, source, path, transparent) -> None:
    from PySide6.QtSvg import QSvgGenerator

    w, h = size(graph)
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    generator = QSvgGenerator()
    generator.setOutputDevice(buffer)
    generator.setTitle(graph.name)
    generator.setResolution(1440)  # one unit is 1/20 point
    generator.setViewBox(QRectF(0, 0, w, h))
    painter = QPainter(generator)
    Figure(graph, source).paint(painter, 0.06 * U, background=not transparent)
    painter.end()
    text = bytes(data).decode("utf-8")
    text = text.replace("<svg ", f'<svg width="{graph.width:g}mm" height="{graph.height:g}mm" ', 1)
    with _open_for_writing(path) as stream:
        stream.write(text.encode("utf-8"))


def _tiff(image: QImage, path: Path, dpi: float) -> None:
    from PIL import Image

    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    picture = Image.frombuffer("RGBA", (image.width(), image.height()), bytes(image.constBits()), "raw", "RGBA",
                               image.bytesPerLine(), 1)
    with _open_for_writing(path) as stream:
        picture.save(stream, "TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
