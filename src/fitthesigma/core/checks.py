"""Limits that the rest of the app takes for granted.

Checked after every command and when a project is opened, so that neither a script nor a
damaged or hostile file can leave a graph that cannot be drawn.
"""

from __future__ import annotations

import math

import numpy as np

from fitthesigma.core.model import Annotation, Axis, Column, Cursor, Fit, Graph, Matrix, Panel, Table, Trace

RANGES = {
    Graph: {"width": (10, 2000), "height": (10, 2000), "font_size": (2, 100), "axis_width": (0, 50), "rows": (1, 200),
            "columns": (1, 200)},
    Trace: {"marker_size": (0, 500), "line_width": (0, 100), "error_cap": (0, 500), "contours": (0, 200),
            "band_level": (1e-6, 1 - 1e-9), "factor": (-1e300, 1e300), "offset": (-1e300, 1e300), "z_min": (-1e300, 1e300),
            "z_max": (-1e300, 1e300)},
    Annotation: {"size": (0, 500), "x": (-1e300, 1e300), "y": (-1e300, 1e300), "arrow_x": (-1e300, 1e300),
                 "arrow_y": (-1e300, 1e300)},
    Axis: {"min": (-1e300, 1e300), "max": (-1e300, 1e300)},
    Panel: {"legend_x": (-1e6, 1e6), "legend_y": (-1e6, 1e6), "azimuth": (-1e6, 1e6), "elevation": (-90, 90)},
    Column: {"decimals": (-1, 30)},
    Cursor: {"row": (-1, 1e15), "x": (-1e300, 1e300)},
    Matrix: {"x0": (-1e300, 1e300), "dx": (-1e300, 1e300), "y0": (-1e300, 1e300), "dy": (-1e300, 1e300)},
    Fit: {"x_origin": (-1e300, 1e300)},
}
_NUMBERS = ("points", "dof", "rss", "r2", "chi2", "chi2_reduced", "p_value", "residual_sd", "farthest")


def out_of_range(item) -> str:
    """Name of the first property of ``item`` alone with a value that cannot be used, or ""."""
    for name, (low, high) in RANGES.get(type(item), {}).items():
        value = getattr(item, name)
        if value is not None and not low <= value <= high:  # also refuses nan
            return name
    if isinstance(item, Graph) and not all(0 <= w <= 1e6 for w in item.row_weights):
        return "row_weights"
    if isinstance(item, Trace) and item.factor == 0:
        return "factor"
    if isinstance(item, Matrix) and (item.values.ndim != 2 or not item.values.size or item.values.dtype != np.float64):
        return "values"
    if isinstance(item, Matrix) and not (item.dx and item.dy):
        return "dx" if not item.dx else "dy"
    if isinstance(item, Column) and (item.values.ndim != 1 or not (item.is_text or item.values.dtype == np.float64)):
        return "values"
    return ""


def damaged(item) -> str:
    """The same for a whole item just read from a file, and for how its parts fit together."""
    parts = [item]
    if isinstance(item, Table):
        parts += item.columns
        if any(c.is_text and not set(map(type, c.values.ravel().tolist())) <= {str} for c in item.columns):
            return "values"
    elif isinstance(item, Graph):
        if not item.panels or any(not (0 <= p.row < item.rows and 0 <= p.column < item.columns) for p in item.panels):
            return "panels"
        if len({c.letter for c in item.cursors} & {"A", "B"}) != len(item.cursors):
            return "cursors"
        parts += item.cursors
        for p in item.panels:
            parts += [p, p.x, p.left, p.right, *p.traces, *p.annotations]
    elif isinstance(item, Fit):
        if not isinstance(item.model, dict) or not isinstance(item.stats, dict):
            return "model"
        if len(item.data_range) not in (0, 2) or any(len(row) != len(item.covariance) for row in item.covariance):
            return "covariance"
        if any(not isinstance(item.stats.get(k), (int, float, type(None))) for k in _NUMBERS) or any(
                p.value is None or math.isinf(p.value) for p in item.parameters):
            return "stats"
    return next((name for part in parts if (name := out_of_range(part))), "")
