"""A matrix drawn as a surface in space, without perspective: parallel lines stay parallel, so heights can be compared.

The data fill a box with a square base, seen from ``azimuth`` (turning around the vertical axis) and ``elevation`` (above
the horizon). Positions inside the box are fractions of the three axes. Patches are painted from the farthest to the
nearest, so what is in front covers what is behind, in every format.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor

from fitthesigma.plotting import colors
from fitthesigma.plotting.ticks import Scale, ticks

TALL = 0.72  # height of the box, compared with the sides of its base
MOST = 90  # patches on a side: more would only make the file larger
MESHED = 45  # with more patches than this, the mesh would hide the colours


@dataclass
class View:
    """From fractions of the axes to the page."""

    azimuth: float
    elevation: float
    area: QRectF  # where the box has to fit, in figure units
    x: Scale
    y: Scale
    z: Scale
    corners: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # fractions of the points drawn, for the pointer

    def __post_init__(self):
        a, e = math.radians(self.azimuth), math.radians(self.elevation)
        self.right = np.array([-math.sin(a), math.cos(a), 0.0])
        self.up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
        self.toward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        # The largest box that fits however it is turned: otherwise it would breathe while turning.
        self.scale = max(min(self.area.width() / math.sqrt(2),
                             self.area.height() / (math.sqrt(2) * abs(math.sin(e)) + TALL * math.cos(e))), 1.0)

    def _centred(self, points) -> np.ndarray:
        return (np.asarray(points, float) - 0.5) * (1, 1, TALL)

    def project(self, points) -> np.ndarray:
        """Fractions (..., 3) to positions on the page (..., 2)."""
        p = self._centred(points)
        center = self.area.center()
        return np.stack([center.x() + p @ self.right * self.scale, center.y() - p @ self.up * self.scale], -1)

    def depth(self, points) -> np.ndarray:
        """Larger is nearer to the eye."""
        return self._centred(points) @ self.toward

    def point(self, *fractions: float) -> QPointF:
        return QPointF(*self.project(fractions).tolist())

    def nearest(self, at: QPointF, reach: float) -> tuple[float, float, float] | None:
        """Values x, y, z of the point of the surface under the pointer; the one in front if there are several."""
        if not len(self.corners):
            return None
        away = np.hypot(*(self.project(self.corners) - (at.x(), at.y())).T)
        close = np.flatnonzero(away < reach)
        if not len(close):
            return None
        best = self.corners[close[np.argmax(self.depth(self.corners[close]))]]
        return tuple(float(scale.value(f)) for scale, f in zip((self.x, self.y, self.z), best))


def area(plot: QRectF, line: float) -> QRectF:
    """What is left for the box after the numbers and the labels around it."""
    side, below = min(line * 3.2, plot.width() * 0.2), min(line * 2.6, plot.height() * 0.2)
    return plot.adjusted(side, line * 0.6, -side, -below)


def paint(figure, painter, view: View, trace, matrix, labels: tuple[str, str, str], line_width: float) -> None:
    """The walls behind, the surface, then the axes with their numbers."""
    behind = _walls(figure, painter, view)
    if trace.contours > 0:
        _floor_contours(figure, painter, view, trace, matrix)
    _patches(figure, painter, view, trace, matrix)
    _axes(figure, painter, view, behind, labels, line_width)


def _walls(figure, painter, view: View) -> tuple[float, float]:
    """The floor and the two walls behind the surface, with a grid. Returns on which side of x and y they are."""
    x, y = (0.0 if view.toward[0] > 0 else 1.0), (0.0 if view.toward[1] > 0 else 1.0)
    floor = 0.0 if view.toward[2] >= 0 else 1.0
    lines = []
    for scale, place in ((view.x, lambda f, t: ((f, t, floor), (f, y, t))), (view.y, lambda f, t: ((t, f, floor), (x, f, t))),
                         (view.z, lambda f, t: ((x, t, f), (t, y, f)))):
        for tick in _major(figure, view, scale):
            f = float(scale.fraction(tick.value))
            for start, end in zip(place(f, 0.0), place(f, 1.0)):
                lines.append(QLineF(view.point(*start), view.point(*end)))
    painter.setPen(figure._pen(QColor(colors.GRID[figure.dark]), 0.6))
    painter.drawLines(lines)
    edges = [((0, y, 0), (0, y, 1)), ((1, y, 0), (1, y, 1)), ((x, 0, 0), (x, 0, 1)), ((x, 1, 0), (x, 1, 1)),
             ((0, y, 1), (1, y, 1)), ((x, 0, 1), (x, 1, 1)), ((0, y, 0), (1, y, 0)), ((x, 0, 0), (x, 1, 0))]
    painter.setPen(figure._pen(QColor(colors.MUTED[figure.dark]), 0.6))
    painter.drawLines([QLineF(view.point(*a), view.point(*b)) for a, b in edges])
    return x, y


def _major(figure, view: View, scale: Scale):
    return ticks(scale, max(2, min(6, int(view.scale / (figure.font * 4)))))[0]


def _shrunk(values: np.ndarray, positions: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Averages of blocks, if there are more rows or columns than worth drawing."""
    step = math.ceil(len(positions) / MOST)
    if step < 2:
        return values, positions
    n = len(positions) // step
    values = np.moveaxis(values, axis, 0)[: n * step]
    values = values.reshape(n, step, -1).mean(axis=1)
    return np.moveaxis(values, 0, axis), positions[: n * step].reshape(n, step).mean(axis=1)


def _patches(figure, painter, view: View, trace, matrix) -> None:
    values, y = _shrunk(matrix.values, matrix.y, 0)
    values, x = _shrunk(values, matrix.x, 1)
    if min(values.shape) < 2:
        return
    fx, fy, fz = view.x.fraction(x), view.y.fraction(y), view.z.fraction(values)
    grid = np.stack([np.broadcast_to(fx, values.shape), np.broadcast_to(fy[:, None], values.shape), np.clip(fz, 0, 1)], -1)
    inside = np.isfinite(grid).all(-1) & (fx > -1e-9) & (fx < 1 + 1e-9) & ((fy > -1e-9) & (fy < 1 + 1e-9))[:, None]
    view.corners = grid[inside]
    whole = inside[:-1, :-1] & inside[1:, :-1] & inside[1:, 1:] & inside[:-1, 1:]
    page = np.clip(np.nan_to_num(view.project(np.nan_to_num(grid))), -1e7, 1e7)
    table = [QColor(*c) for c in colors.colormap(trace.colormap).tolist()]
    height = np.nan_to_num(np.clip(fz, 0, 1))
    shade = ((height[:-1, :-1] + height[1:, :-1] + height[1:, 1:] + height[:-1, 1:]) / 4 * 255).astype(int)
    # From the far side to the near one, along both directions of the grid.
    rows, cols = np.arange(whole.shape[0]), np.arange(whole.shape[1])
    if (fy[-1] > fy[0]) == (view.toward[1] < 0):
        rows = rows[::-1]
    if (fx[-1] > fx[0]) == (view.toward[0] < 0):
        cols = cols[::-1]
    meshed = trace.line != "none" and max(whole.shape) <= MESHED
    mesh = figure._pen(figure._color("ink", 0.45), 0.35)
    mesh.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(mesh)
    for r in rows.tolist():
        for c in cols.tolist():
            if not whole[r, c]:
                continue
            color = table[shade[r, c]]
            painter.setBrush(color)
            if not meshed:  # a border of the same colour: without it, the page would show between the patches
                painter.setPen(figure._pen(color, 0.3))
            painter.drawPolygon([QPointF(*page[i].tolist()) for i in ((r, c), (r + 1, c), (r + 1, c + 1), (r, c + 1))])


def _floor_contours(figure, painter, view: View, trace, matrix) -> None:
    import contourpy

    if min(matrix.values.shape) < 2:
        return
    generator = contourpy.contour_generator(matrix.x, matrix.y, np.ma.masked_invalid(matrix.values))
    table = colors.colormap(trace.colormap)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for f in np.linspace(0, 1, trace.contours + 2)[1:-1]:
        painter.setPen(figure._pen(QColor(*table[int(f * 255)].tolist()), 0.9))
        for line in generator.lines(float(view.z.value(f))):
            x, y = view.x.fraction(line[:, 0]), view.y.fraction(line[:, 1])
            ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
            if ok.sum() > 1:
                points = view.project(np.column_stack([x[ok], y[ok], np.zeros(ok.sum())]))
                painter.drawPolyline([QPointF(*p) for p in points.tolist()])


def _axes(figure, painter, view: View, behind: tuple[float, float], labels, line_width: float) -> None:
    """x and y along the near edges of the floor, z along the edge of the box farthest to the left."""
    near_x, near_y = 1 - behind[0], 1 - behind[1]
    sides = [(behind[0], near_y), (near_x, behind[1])]
    zx, zy = min(sides, key=lambda s: float(view.project((*s, 0.0))[0]))
    taken: list[QRectF] = []  # where numbers already stand: two axes meet at each corner
    for scale, start, end, label in (
            (view.x, (0.0, near_y, 0.0), (1.0, near_y, 0.0), labels[0]),
            (view.y, (near_x, 0.0, 0.0), (near_x, 1.0, 0.0), labels[1]),
            (view.z, (zx, zy, 0.0), (zx, zy, 1.0), labels[2])):
        _axis(figure, painter, view, scale, np.array(start), np.array(end), label, line_width, taken)


def _axis(figure, painter, view: View, scale: Scale, start, end, label: str, line_width: float, taken: list[QRectF]) -> None:
    from fitthesigma.plotting.figure import U

    a, b = view.project(start), view.project(end)
    painter.setPen(figure._pen(figure._color("ink"), line_width))
    painter.drawLine(QLineF(*a.tolist(), *b.tolist()))
    length = float(np.hypot(*(b - a)))
    if length < figure.font:  # seen from its end: no room for numbers
        return
    along = (b - a) / length
    out = np.array([-along[1], along[0]])  # square to the axis, away from the box
    middle = view.project((0.5, 0.5, 0.5))
    if (out @ ((a + b) / 2 - middle)) < 0:
        out = -out
    major, _, power = ticks(scale, max(2, min(6, int(length / (figure.font * 2.6)))))
    widest = 0.0
    for tick in major:
        f = float(scale.fraction(tick.value))
        if not -1e-6 <= f <= 1 + 1e-6:
            continue
        at = a + (b - a) * f
        painter.drawLine(QLineF(*at.tolist(), *(at + out * 3 * U).tolist()))
        block = figure._text(tick.label)
        reach = abs(out[0]) * block.width / 2 + abs(out[1]) * block.height / 2  # from the middle of the number to its border
        place = at + out * (5 * U + reach)
        box = QRectF(place[0] - block.width / 2, place[1] - block.height / 2, block.width, block.height)
        widest = max(widest, 2 * reach)
        if any(box.adjusted(-2 * U, 0, 2 * U, 0).intersects(other) for other in taken):
            continue
        block.draw(painter, box.left(), box.top(), 0.5)
        taken.append(box)
    if power:
        label = f"{label} ×10^{{{power}}}".replace("-", "−") if label else f"×10^{{{power}}}".replace("-", "−")
    if not label:
        return
    block = figure._text(label)
    angle = math.degrees(math.atan2(along[1], along[0]))
    angle = (angle + 90.5) % 180 - 90.5  # never upside down; upright labels read from the bottom
    place = (a + b) / 2 + out * (8 * U + widest + block.height / 2)
    painter.save()
    painter.translate(*place.tolist())
    painter.rotate(angle)
    block.draw(painter, -block.width / 2, -block.height / 2, 0.5)
    painter.restore()
