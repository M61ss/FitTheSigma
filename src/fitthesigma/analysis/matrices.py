"""The catalogue of operations on matrices, and the ways in and out of them.

It works like ``operations.py``: the panel, the scripting call and the tests are driven by
the declaration of each operation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import scipy  # loaded in parts, when first used

from fitthesigma.analysis.operations import Grid, Param, checked
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.expressions import ExpressionError, parse

MAX_CELLS = 50_000_000


@dataclass(frozen=True)
class MatrixOperation:
    key: str
    label: str
    function: Callable[..., Grid]
    params: tuple[Param, ...] = ()
    help: str = ""

    def run(self, grid: Grid, others: dict[str, np.ndarray] | None = None, **values) -> Grid:
        """``others``: more matrices, by name, for formulas."""
        settings = checked(self.label, self.params, values)
        if self.key == "formula":
            settings["others"] = others or {}
        with np.errstate(all="ignore"):
            out = self.function(grid, **settings)
        return replace(out, values=np.ascontiguousarray(out.values, dtype=float))


MATRIX_OPERATIONS: dict[str, MatrixOperation] = {}


def operation(key: str, label: str, *params: Param, help: str = ""):
    def register(function):
        MATRIX_OPERATIONS[key] = MatrixOperation(key, label, function, params, help)
        return function
    return register


def mean(z: np.ndarray, **how):
    """Mean of the finite values; nan where there are none, without the warning of ``np.nanmean``."""
    good = np.isfinite(z)
    with np.errstate(all="ignore"):
        return np.sum(np.where(good, z, 0.0), **how) / np.sum(good, **how)


def _filled(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The values with holes closed by their nearest neighbour, and where the holes were."""
    holes = ~np.isfinite(z)
    if not holes.any():
        return z, holes
    if holes.all():
        raise FitTheSigmaError("The matrix is empty")
    nearest = scipy.ndimage.distance_transform_edt(holes, return_distances=False, return_indices=True)
    return z[tuple(nearest)], holes


@operation("smooth", "Smooth",
           Param("method", "Method", "gauss", "choice", (("gauss", "Gaussian"), ("median", "Median"), ("average", "Moving average"))),
           Param("size", "Size (cells)", 3.0, min=0.1, max=1000),
           help="Reduce noise. Median removes isolated spikes and keeps edges sharp.")
def smooth(g, method, size):
    z, holes = _filled(g.values)
    if method == "gauss":
        out = scipy.ndimage.gaussian_filter(z, size / 2.355, mode="nearest")  # size: full width at half maximum
    elif method == "median":
        if size > 51:
            raise FitTheSigmaError("A median works on at most 51 cells")
        out = scipy.ndimage.median_filter(z, max(int(round(size)), 1), mode="nearest")
    else:
        out = scipy.ndimage.uniform_filter(z, max(int(round(size)), 1), mode="nearest")
    return replace(g, values=np.where(holes, np.nan, out))


@operation("background", "Subtract background",
           Param("method", "Background", "plane", "choice",
                 (("mean", "Mean value"), ("plane", "Plane"), ("curved", "Curved surface"), ("rows", "Mean of each row"),
                  ("columns", "Mean of each column"))),
           help="A plane levels a tilted sample; the mean of each row removes stripes.")
def background(g, method):
    z = g.values
    if not np.isfinite(z).any():
        raise FitTheSigmaError("The matrix is empty")
    if method == "mean":
        base = mean(z)
    elif method in ("rows", "columns"):
        base = mean(z, axis=1 if method == "rows" else 0, keepdims=True)
    else:
        rows, columns = z.shape
        v, u = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, columns), indexing="ij")
        terms = [np.ones_like(u), u, v] + ([u * u, u * v, v * v] if method == "curved" else [])
        design = np.stack([t.ravel() for t in terms], axis=1)
        good = np.isfinite(z).ravel()
        base = (design @ np.linalg.lstsq(design[good], z.ravel()[good])[0]).reshape(z.shape)
    return replace(g, values=z - base)


@operation("gradient", "Slope", help="How steep the surface is in every point: edges stand out.")
def gradient(g):
    if min(g.values.shape) < 2:
        raise FitTheSigmaError("The matrix needs at least two rows and two columns")
    gy, gx = np.gradient(g.values, g.dy, g.dx)
    return replace(g, values=np.hypot(gx, gy), z_label="")


@operation("scale", "Scale values",
           Param("method", "Scale to", "range", "choice", (("range", "Range 0 to 1"), ("max", "Maximum = 1"), ("log", "Logarithm"))))
def scale(g, method):
    z = g.values
    good = z[np.isfinite(z)]
    if method == "log":
        if not (good > 0).any():
            raise FitTheSigmaError("The logarithm needs values above zero")
        return replace(g, values=np.where(z > 0, np.log10(np.where(z > 0, z, 1)), np.nan), z_label="")
    low = float(good.min()) if method == "range" and good.size else 0.0
    size = float(np.max(np.abs(good - low))) if good.size else 0.0
    if not size:
        raise FitTheSigmaError("The data cannot be scaled: they are constant or zero")
    return replace(g, values=(z - low) / size, z_label="")


@operation("bin", "Average blocks",
           Param("columns", "Columns together", 2, "int", min=1), Param("rows", "Rows together", 2, "int", min=1),
           help="Fewer and larger cells, each the mean of a block.")
def bin_(g, columns, rows):
    r, c = g.values.shape[0] // rows, g.values.shape[1] // columns
    if not r or not c:
        raise FitTheSigmaError("The groups are larger than the data")
    z = g.values[: r * rows, : c * columns].reshape(r, rows, c, columns).mean(axis=(1, 3))
    return replace(g, values=z, x0=g.x0 + g.dx * (columns - 1) / 2, dx=g.dx * columns, y0=g.y0 + g.dy * (rows - 1) / 2,
                   dy=g.dy * rows)


@operation("turn", "Turn or mirror",
           Param("method", "How", "transpose", "choice",
                 (("transpose", "Exchange x and y"), ("mirror_x", "Mirror left and right"), ("mirror_y", "Mirror top and bottom"))))
def turn(g, method):
    if method == "transpose":
        return Grid(g.values.T, g.y0, g.dy, g.x0, g.dx, g.y_label, g.x_label, g.z_label)
    return replace(g, values=g.values[:, ::-1] if method == "mirror_x" else g.values[::-1])


@operation("fft", "Fourier transform", Param("remove_mean", "Subtract the mean", True, "bool"),
           help="Amplitude for each spatial frequency, zero in the centre. Regular patterns become spots.")
def fft(g, remove_mean):
    z, _ = _filled(g.values)
    if min(z.shape) < 2:
        raise FitTheSigmaError("The matrix needs at least two rows and two columns")
    if remove_mean:
        z = z - z.mean()
    rows, columns = z.shape
    out = np.abs(np.fft.fftshift(np.fft.fft2(z))) / z.size
    dx, dy = 1 / (columns * abs(g.dx)), 1 / (rows * abs(g.dy))
    return Grid(out, -(columns // 2) * dx, dx, -(rows // 2) * dy, dy, _per(g.x_label), _per(g.y_label), g.z_label)


def _per(label: str) -> str:
    """ "x (mm)" becomes "1/x (1/mm)"."""
    name, bracket, unit = label.rpartition(" (")
    return f"1/{name} (1/{unit}" if bracket else f"1/{label}"


@operation("formula", "Formula", Param("formula", "New value", "z", "text"),
           help="z is the value of a cell, x and y its position. Other matrices of the same size go by name, for "
                "example z - [Dark].")
def formula(g, formula, others):
    expr = parse(str(formula))
    rows, columns = g.values.shape
    env = {"z": g.values, "x": np.broadcast_to(g.x0 + g.dx * np.arange(columns), g.values.shape),
           "y": np.broadcast_to((g.y0 + g.dy * np.arange(rows))[:, None], g.values.shape)}
    for name in expr.names:
        if name in env or name not in others:
            continue
        if others[name].shape != g.values.shape:
            raise FitTheSigmaError(f'Matrix "{name}" has a different size')
        env[name] = others[name]
    out = np.asarray(expr.evaluate(env), float)
    if out.ndim and out.shape != g.values.shape:
        raise ExpressionError("The formula does not give one value per cell")
    return replace(g, values=np.array(np.broadcast_to(out, g.values.shape)))


# --- from points to a matrix, and back ------------------------------------------------

GRID_METHODS = (("linear", "Linear"), ("cubic", "Cubic"), ("nearest", "Nearest point"), ("mean", "Mean of each cell"))


def _regular(v: np.ndarray) -> bool:
    steps = np.diff(v)
    return len(v) > 1 and bool(np.all(np.abs(steps - steps.mean()) <= 1e-3 * steps.mean()))


def gridded(x: np.ndarray, y: np.ndarray, z: np.ndarray, columns: int = 0, rows: int = 0, method: str = "linear") -> Grid:
    """A matrix from scattered points. With sizes 0, points already on a grid keep it."""
    if method not in [m for m, _ in GRID_METHODS]:
        raise FitTheSigmaError(f"Unknown method: {method}. Use one of {', '.join(m for m, _ in GRID_METHODS)}.")
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[good], y[good], z[good]
    if len(z) < 4:
        raise FitTheSigmaError("There are not enough points for this operation")
    if min(columns, rows) < 0 or columns == 1 or rows == 1 or max(columns, 1) * max(rows, 1) > MAX_CELLS:
        raise FitTheSigmaError("The number of rows or columns is out of range")
    ux, ix = np.unique(x, return_inverse=True)
    uy, iy = np.unique(y, return_inverse=True)
    if len(ux) < 2 or len(uy) < 2:
        raise FitTheSigmaError("The points lie on a line: they cannot fill a matrix")
    if not columns and not rows and _regular(ux) and _regular(uy) and len(ux) * len(uy) <= 4 * len(z):
        count = np.zeros((len(uy), len(ux)))
        total = np.zeros_like(count)
        np.add.at(count, (iy, ix), 1)
        np.add.at(total, (iy, ix), z)
        with np.errstate(invalid="ignore"):
            return Grid(total / count, ux[0], float(np.mean(np.diff(ux))), uy[0], float(np.mean(np.diff(uy))))
    automatic = int(np.clip(np.sqrt(len(z)) * (1 if method == "mean" else 2), 10 if method == "mean" else 30, 300))
    columns, rows = columns or automatic, rows or automatic
    gx, gy = np.linspace(ux[0], ux[-1], columns), np.linspace(uy[0], uy[-1], rows)
    dx, dy = float(gx[1] - gx[0]), float(gy[1] - gy[0])
    if method == "mean":
        c = np.clip(np.rint((x - gx[0]) / dx), 0, columns - 1).astype(int)
        r = np.clip(np.rint((y - gy[0]) / dy), 0, rows - 1).astype(int)
        cell = r * columns + c
        with np.errstate(invalid="ignore"):
            values = np.bincount(cell, z, rows * columns) / np.bincount(cell, minlength=rows * columns)
        return Grid(values.reshape(rows, columns), gx[0], dx, gy[0], dy)
    try:
        values = scipy.interpolate.griddata((x, y), z, tuple(np.meshgrid(gx, gy)), method, rescale=True)
    except scipy.spatial.QhullError as exc:
        raise FitTheSigmaError("The points lie on a line: they cannot fill a matrix") from exc
    return Grid(values, gx[0], dx, gy[0], dy)


def line_profile(g: Grid, start: tuple[float, float], end: tuple[float, float], width: float = 1.0) -> tuple[np.ndarray, ...]:
    """x, y and value along a segment, interpolated; with ``width`` cells averaged across it."""
    if len(start) != 2 or len(end) != 2 or not np.isfinite([*start, *end]).all():
        raise FitTheSigmaError("A profile needs two points, each with x and y")
    a, b = (np.array([start, end], float) - (g.x0, g.y0)) / (g.dx, g.dy)  # in cells
    length = float(np.hypot(*(b - a)))
    if length < 1e-6:
        raise FitTheSigmaError("The ends of the profile are in the same place")
    count = int(min(np.ceil(length), 1_000_000)) + 1
    t = np.linspace(0, 1, count)[:, None]
    path = a + (b - a) * t
    across = np.array([-(b - a)[1], (b - a)[0]]) / length
    lines = int(np.clip(round(width), 1, 1000))
    total, hits = np.zeros(count), np.zeros(count)
    for shift in np.arange(lines) - (lines - 1) / 2:
        c, r = (path + across * shift).T
        # Half a cell beyond the centres of the border is still inside the matrix.
        inside = (c >= -0.5) & (c <= g.values.shape[1] - 0.5) & (r >= -0.5) & (r <= g.values.shape[0] - 0.5)
        v = scipy.ndimage.map_coordinates(g.values, [r, c], order=1, mode="nearest")
        good = inside & np.isfinite(v)
        total += np.where(good, v, 0)
        hits += good
    if not hits.any():
        raise FitTheSigmaError("The profile lies outside the matrix")
    with np.errstate(invalid="ignore"):
        values = total / hits
    x, y = (path * (g.dx, g.dy) + (g.x0, g.y0)).T
    return x, y, values
