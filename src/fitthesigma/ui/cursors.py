"""Cursors A and B: two marks that sit on the curves of a graph and measure between them."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fitthesigma.core import times
from fitthesigma.core.model import Graph, Trace
from fitthesigma.core.numbers import format_number
from fitthesigma.i18n import tr
from fitthesigma.plotting import markup
from fitthesigma.plotting.source import Source
from fitthesigma.plotting.ticks import Scale


@dataclass
class Mark:
    trace: str  # id
    row: int  # of the data; -1 on fits and functions
    x: float


@dataclass
class Spot:
    """Where a mark is now."""

    panel: int
    trace: Trace
    row: int
    x: float
    y: float  # as measured
    drawn: float  # as drawn, with the factor and offset of the trace


def write(value: float, scale: Scale, digits: int = 7) -> str:
    """A position on an axis, in words."""
    if scale.kind == "number" or not math.isfinite(value):
        return format_number(value, digits)
    if scale.kind == "name":
        k = round(value)
        return markup.plain(scale.names[k]) if 0 <= k < len(scale.names) else ""
    return times.write(value, scale.kind, 0 if scale.high - scale.low > 60 else 3)


class Cursors:
    def __init__(self, source: Source):
        self.source = source
        self.marks: dict[str, Mark] = {}
        self.active = "A"

    def clear(self) -> None:
        self.marks.clear()
        self.active = "A"

    def attach(self, letter: str, trace: Trace, x: float, row: int = -1) -> bool:
        """Put a cursor on a trace, at a row or at the point closest to x."""
        if trace.kind in ("fit", "function"):
            row = -1
        elif trace.kind in ("xy", "residuals") and trace.shape != "box":
            s = self.source.series(trace)
            if s is None:
                return False
            if row < 0:
                away = np.where(np.isfinite(s.y), np.abs(s.x - x), np.inf)
                row = int(np.argmin(away)) if len(away) and np.isfinite(away).any() else -1
            if not 0 <= row < len(s.x):
                return False
            x = float(s.x[row])
        else:
            return False
        self.marks[letter] = Mark(trace.id, row, float(x))
        self.active = letter
        return True

    def spot(self, letter: str, graph: Graph) -> Spot | None:
        mark = self.marks.get(letter)
        if mark is None:
            return None
        for index, panel in enumerate(graph.panels):
            for trace in panel.traces:
                if trace.id != mark.trace or not trace.visible:
                    continue
                if mark.row < 0:
                    curve = self.source.curve(trace, np.array([mark.x]))
                    if curve is None:
                        return None
                    x, drawn = mark.x, float(curve[0][0])
                else:
                    s = self.source.series(trace)
                    if s is None or mark.row >= len(s.x):
                        return None
                    x, drawn = float(s.x[mark.row]), float(s.y[mark.row])
                return Spot(index, trace, mark.row, x, (drawn - trace.offset) / trace.factor, drawn)
        return None

    def spots(self, graph: Graph) -> dict[str, Spot]:
        return {k: s for k in ("A", "B") if (s := self.spot(k, graph))}

    def step(self, graph: Graph, count: int, dx: float) -> None:
        """Move the active cursor by some points, or by ``count * dx`` on a curve."""
        spot = self.spot(self.active, graph)
        if spot is None:
            return
        if spot.row < 0:
            self.marks[self.active].x += count * dx
            return
        s = self.source.series(spot.trace)
        good = np.flatnonzero(np.isfinite(s.x) & np.isfinite(s.y))
        if len(good):
            at = int(np.searchsorted(good, spot.row)) + count
            row = int(good[min(max(at, 0), len(good) - 1)])
            self.marks[self.active].row, self.marks[self.active].x = row, float(s.x[row])

    def other_trace(self, graph: Graph, direction: int) -> None:
        """Move the active cursor to the next curve of its panel, at the same x."""
        spot = self.spot(self.active, graph)
        if spot is None:
            return
        traces = [t for t in graph.panels[spot.panel].traces if t.visible and t.kind != "image" and t.shape != "box"]
        k = next(i for i, t in enumerate(traces) if t is spot.trace)
        self.attach(self.active, traces[(k + direction) % len(traces)], spot.x)

    def between(self, a: Spot, b: Spot) -> np.ndarray | None:
        """Measured values from one cursor to the other, if both are on the same data."""
        if a.trace is not b.trace or a.row < 0:
            return None
        s = self.source.series(a.trace)
        low, high = sorted((a.x, b.x))
        keep = (s.x >= low) & (s.x <= high) & np.isfinite(s.y)
        if s.excluded is not None:
            keep &= ~s.excluded
        return (s.y[keep] - a.trace.offset) / a.trace.factor

    def report(self, graph: Graph, geometry: list) -> list[str]:
        """Lines of text: the two positions, then what lies between them."""
        spots = self.spots(graph)
        spots = {k: s for k, s in spots.items() if s.panel < len(geometry)}
        lines = []
        for letter, s in spots.items():
            g = geometry[s.panel]
            scale = g.right if s.trace.axis == "right" and g.right else g.left
            name = markup.plain(self.source.label(s.trace)) + (tr(", row {row}", row=s.row + 1) if s.row >= 0 else "")
            lines.append(f"{letter}   x = {write(s.x, g.x)}   y = {write(s.y, scale)}   ({name})")
        if len(spots) < 2:
            return lines
        a, b = spots["A"], spots["B"]
        ga, gb = geometry[a.panel], geometry[b.panel]
        parts = []
        dx, dy = b.x - a.x, b.y - a.y
        if ga.x.kind != "name" and gb.x.kind != "name":
            parts.append(f"Δx = {format_number(dx, 7) if ga.x.kind == 'number' else times.write(dx, 'time', 3)}")
        else:
            dx = 0.0
        parts.append(f"Δy = {format_number(dy, 7)}")
        if dx:
            parts += [f"Δy/Δx = {format_number(dy / dx, 6)}", f"1/Δx = {format_number(1 / dx, 6)}"]
        values = self.between(a, b)
        if values is not None and len(values) > 1:
            parts.append(tr("mean y = {mean} ± {sd} ({n} points)", mean=format_number(float(values.mean()), 6),
                            sd=format_number(float(values.std(ddof=1)), 2), n=len(values)))
        return [*lines, "   ".join(parts)]
