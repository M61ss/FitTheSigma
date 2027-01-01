"""The catalogue of data operations.

Each operation declares its parameters; the dialog, the scripting call and the tests are
all driven by that declaration. To add one, write a function and decorate it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy  # loaded in parts, when first used

from fitthesigma.core.errors import FitTheSigmaError


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: object
    kind: str = "float"  # float | int | choice | bool | text
    choices: tuple[tuple[str, str], ...] = ()
    min: float | None = None
    max: float | None = None
    help: str = ""


@dataclass
class Grid:
    """Values on a regular grid, as in ``core.model.Matrix``."""

    values: np.ndarray
    x0: float = 0.0
    dx: float = 1.0
    y0: float = 0.0
    dy: float = 1.0
    x_label: str = "x"
    y_label: str = "y"
    z_label: str = ""


@dataclass
class Output:
    """Result of an operation: columns as (name, unit, values) and named numbers."""

    columns: list[tuple[str, str, np.ndarray]] = field(default_factory=list)
    numbers: dict[str, object] = field(default_factory=dict)
    plot: str = ""  # line | bars | points: how to draw the second column against the first
    matrix: Grid | None = None
    table: str = ""  # set by the session: where the columns went, and their graph
    graph: str = ""


@dataclass(frozen=True)
class Data:
    """Input of an operation, already cleaned of missing and excluded rows."""

    x: np.ndarray
    y: np.ndarray
    x_name: str = "x"
    y_name: str = "y"
    x_unit: str = ""
    y_unit: str = ""
    sigma: np.ndarray | None = None
    second: np.ndarray | None = None
    second_name: str = ""
    groups: np.ndarray | None = None  # for each y, the position of its group in group_names
    group_names: tuple[str, ...] = ()


def checked(label: str, params: tuple[Param, ...], values: dict) -> dict:
    """The options of an operation: those given, checked, and the defaults of the others."""
    unknown = values.keys() - {p.name for p in params}
    if unknown:
        raise FitTheSigmaError(f'"{label}" has no option "{sorted(unknown)[0]}"')
    settings = {}
    for p in params:
        value = values.get(p.name, p.default)
        if p.kind in ("int", "float") and (value is not None or p.default is not None):
            try:
                value = (int if p.kind == "int" else float)(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise FitTheSigmaError(f"{p.label}: a number is needed") from exc
        if p.kind == "choice" and value not in [c[0] for c in p.choices]:
            raise FitTheSigmaError(f"{p.label}: choose one of {', '.join(c[0] for c in p.choices)}")
        if value is not None and p.kind in ("int", "float"):
            if value != value or (p.min is not None and value < p.min) or (p.max is not None and value > p.max):
                raise FitTheSigmaError(f"{p.label}: {value:g} is out of range")
        settings[p.name] = value
    return settings


@dataclass(frozen=True)
class Operation:
    key: str
    label: str
    group: str
    function: Callable[..., Output]
    params: tuple[Param, ...] = ()
    needs_second: bool = False
    needs_groups: bool = False  # x says which group each y belongs to
    help: str = ""

    def run(self, data: Data, **values) -> Output:
        settings = checked(self.label, self.params, values)
        if self.needs_second and data.second is None:
            raise FitTheSigmaError(f'"{self.label}" needs a second column')
        if self.needs_groups and len(data.group_names) < 2:
            raise FitTheSigmaError("At least two groups are needed")
        if len(data.y) < 2:
            raise FitTheSigmaError("There are not enough points for this operation")
        with np.errstate(all="ignore"):
            return self.function(data, **settings)


OPERATIONS: dict[str, Operation] = {}


def operation(key, label, group, *params, needs_second=False, needs_groups=False, help=""):
    def register(function):
        OPERATIONS[key] = Operation(key, label, group, function, params, needs_second, needs_groups, help)
        return function
    return register


def times(a: str, b: str) -> str:
    return "·".join(u for u in (a, b) if u)


def per(a: str, b: str) -> str:
    return f"{a or '1'}/{b}" if b else a


def with_unit(name: str, unit: str) -> str:
    return f"{name} ({unit})" if unit else name


def frequency_unit(x_unit: str) -> str:
    return {"s": "Hz", "ms": "kHz", "µs": "MHz", "us": "MHz", "ns": "GHz"}.get(x_unit, per("", x_unit))


def spacing(x: np.ndarray, tolerance: float = 0.01) -> float:
    """The constant step of x; raises if the sampling is uneven."""
    steps = np.diff(x)
    step = float(np.mean(steps)) if len(steps) else 0.0
    if step == 0 or np.max(np.abs(steps - step)) > tolerance * abs(step):
        raise FitTheSigmaError("This operation needs evenly spaced x values. Use Interpolate first.")
    return abs(step)


def ascending(d: Data) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(d.x, kind="stable")
    return d.x[order], d.y[order]


def merged(d: Data) -> tuple[np.ndarray, np.ndarray]:
    """Sorted, with repeated x values averaged: what interpolators need."""
    x, inverse = np.unique(d.x, return_inverse=True)
    return x, np.bincount(inverse, d.y) / np.bincount(inverse)


def _xy(d: Data, x, y, name, unit=None, plot="line", **numbers) -> Output:
    return Output([(d.x_name, d.x_unit, x), (name, d.y_unit if unit is None else unit, y)], numbers, plot)


# --- smoothing and filters ------------------------------------------------------------


@operation("smooth", "Smooth", "Signal",
           Param("method", "Method", "savgol", "choice",
                 (("savgol", "Savitzky–Golay"), ("average", "Moving average"), ("gauss", "Gaussian"),
                  ("median", "Median"))),
           Param("window", "Window (points)", 11, "int", min=3),
           Param("order", "Polynomial order", 2, "int", min=0, max=9, help="Savitzky–Golay only"),
           help="Reduce noise. Savitzky–Golay keeps peak heights best; median removes spikes.")
def smooth(d, method, window, order):
    x, y = ascending(d)
    window = min(window | 1, len(y) if len(y) % 2 else len(y) - 1)
    if method == "savgol":
        if order >= window:
            raise FitTheSigmaError("The window must be larger than the polynomial order")
        out = scipy.signal.savgol_filter(y, window, order)
    elif method == "average":
        out = scipy.ndimage.uniform_filter1d(y, window, mode="nearest")
    elif method == "gauss":
        out = scipy.ndimage.gaussian_filter1d(y, window / 4, mode="nearest")
    else:
        out = scipy.ndimage.median_filter(y, window, mode="nearest")
    return _xy(d, x, out, f"{d.y_name} smoothed")


@operation("filter", "Frequency filter", "Signal",
           Param("kind", "Keep", "lowpass", "choice",
                 (("lowpass", "Low frequencies"), ("highpass", "High frequencies"), ("bandpass", "A band"),
                  ("bandstop", "All but a band"))),
           Param("low", "Cutoff frequency", 1.0, min=0),
           Param("high", "Upper cutoff (bands)", 10.0, min=0),
           Param("order", "Order", 4, "int", min=1, max=10),
           help="Butterworth filter applied forwards and backwards, so it does not shift the signal.")
def frequency_filter(d, kind, low, high, order):
    x, y = ascending(d)
    rate = 1 / spacing(x)
    cut = [low, high] if kind.startswith("band") else low
    top = high if kind.startswith("band") else low
    if low <= 0 or top >= rate / 2 or (kind.startswith("band") and low >= high):
        raise FitTheSigmaError(f"Cutoffs must rise and lie between 0 and {rate / 2:.4g} (half the sampling rate)")
    sos = scipy.signal.butter(order, cut, kind, fs=rate, output="sos")
    try:
        out = scipy.signal.sosfiltfilt(sos, y)
    except ValueError as exc:
        raise FitTheSigmaError("There are too few points for this filter order") from exc
    return _xy(d, x, out, f"{d.y_name} filtered")


@operation("fft", "Fourier transform", "Signal",
           Param("output", "Show", "amplitude", "choice",
                 (("amplitude", "Amplitude"), ("power", "Power density"), ("complex", "Real and imaginary"),
                  ("phase", "Amplitude and phase"))),
           Param("window", "Window", "none", "choice",
                 (("none", "None"), ("hann", "Hann"), ("hamming", "Hamming"), ("blackman", "Blackman"))),
           Param("remove_mean", "Subtract the mean", True, "bool"),
           help="Spectrum of an evenly sampled signal. A sine of amplitude A gives a peak of height A.")
def fft(d, output, window, remove_mean):
    x, y = ascending(d)
    step = spacing(x)
    if remove_mean:
        y = y - y.mean()
    w = np.ones(len(y)) if window == "none" else scipy.signal.get_window(window, len(y))
    spectrum = np.fft.rfft(y * w)
    frequency = np.fft.rfftfreq(len(y), step)
    amplitude = 2 * np.abs(spectrum) / w.sum()
    amplitude[0] /= 2
    if len(y) % 2 == 0:
        amplitude[-1] /= 2
    funit = frequency_unit(d.x_unit)
    skip = 1 if remove_mean else 0
    numbers = {"Main frequency": float(frequency[skip + int(np.argmax(amplitude[skip:]))])}
    columns = [("Frequency", funit, frequency)]
    if output == "power":
        density = np.abs(spectrum) ** 2 * step / np.sum(w**2)
        density[1:-1 if len(y) % 2 == 0 else None] *= 2
        columns.append(("Power density", per(f"{d.y_unit}²" if d.y_unit else "", funit), density))
    elif output == "complex":
        columns += [("Real", d.y_unit, spectrum.real), ("Imaginary", d.y_unit, spectrum.imag)]
    else:
        columns.append(("Amplitude", d.y_unit, amplitude))
        if output == "phase":
            columns.append(("Phase", "rad", np.angle(spectrum)))
    return Output(columns, numbers, "line")


@operation("correlate", "Correlation", "Signal", needs_second=True,
           help="Cross-correlation of two signals, and the delay of the second one.")
def correlate(d):
    step = spacing(d.x)
    a, b = d.y - d.y.mean(), d.second - d.second.mean()
    scale = np.sqrt(np.sum(a * a) * np.sum(b * b)) or 1.0
    c = scipy.signal.correlate(b, a, "full") / scale
    lag = scipy.signal.correlation_lags(len(b), len(a)) * step
    return Output([("Delay", d.x_unit, lag), ("Correlation", "", c)],
                  {"Delay at maximum": float(lag[int(np.argmax(c))]), "Maximum": float(c.max())}, "line")


@operation("welch", "Averaged spectrum (Welch)", "Signal",
           Param("segment", "Points per segment (0 = automatic)", 0, "int", min=0),
           Param("window", "Window", "hann", "choice",
                 (("none", "None"), ("hann", "Hann"), ("hamming", "Hamming"), ("blackman", "Blackman"))),
           help="Power density averaged over half-overlapping pieces of the signal: less detail than the Fourier "
                "transform, much less noise.")
def welch(d, segment, window):
    x, y = ascending(d)
    step = spacing(x)
    size = min(segment or max(len(y) // 8, 16), len(y))
    if size < 4:
        raise FitTheSigmaError("The segments are too short")
    frequency, density = scipy.signal.welch(y, 1 / step, "boxcar" if window == "none" else window, size)
    funit = frequency_unit(d.x_unit)
    return Output([("Frequency", funit, frequency), ("Power density", per(f"{d.y_unit}²" if d.y_unit else "", funit), density)],
                  {"Main frequency": float(frequency[1 + int(np.argmax(density[1:]))]),
                   "Segments": 1 + (len(y) - size) // (size - size // 2), "Resolution": float(1 / (size * step))}, "line")


@operation("autocorrelation", "Autocorrelation", "Signal",
           help="How much a signal looks like itself after a delay. A hidden period shows up as a peak.")
def autocorrelation(d):
    x, y = ascending(d)
    step = spacing(x)
    y = y - y.mean()
    total = float(np.sum(y * y))
    if not total:
        raise FitTheSigmaError("All values are equal")
    c = scipy.signal.correlate(y, y, "full")[len(y) - 1 :] / total
    limit = float(1.96 / np.sqrt(len(y)))
    numbers = {"95% limit for noise": limit}
    below = np.flatnonzero(c < 0)
    if len(below) and len(found := scipy.signal.find_peaks(c[below[0] :])[0]):
        best = below[0] + found[int(np.argmax(c[below[0] + found]))]
        if c[best] > limit:
            numbers |= {"Period": float(best * step), "Correlation at the period": float(c[best])}
    return Output([("Delay", d.x_unit, np.arange(len(y)) * step), ("Correlation", "", c)], numbers, "line")


@operation("envelope", "Envelope", "Signal",
           help="Amplitude, phase and frequency of an oscillation at every moment (Hilbert transform). "
                "Best with a single oscillation: filter the signal first.")
def envelope(d):
    x, y = ascending(d)
    step = spacing(x)
    if len(y) < 8:
        raise FitTheSigmaError("There are not enough points for this operation")
    analytic = scipy.signal.hilbert(y - y.mean())
    phase = np.unwrap(np.angle(analytic))
    frequency = np.gradient(phase, step) / (2 * np.pi)
    size = np.abs(analytic)
    middle = slice(len(y) // 10, len(y) - len(y) // 10)  # the ends are less precise
    return Output([(d.x_name, d.x_unit, x), ("Envelope", d.y_unit, size), ("Phase", "rad", phase),
                   ("Frequency", frequency_unit(d.x_unit), frequency)],
                  {"Mean amplitude": float(size[middle].mean()), "Mean frequency": float(np.mean(frequency[middle]))}, "line")


@operation("spectrogram", "Spectrogram", "Signal",
           Param("segment", "Points per segment (0 = automatic)", 0, "int", min=0),
           Param("overlap", "Overlap (%)", 75.0, min=0, max=95),
           Param("decibel", "In decibels", True, "bool"),
           help="How the spectrum changes with time, as an image.")
def spectrogram(d, segment, overlap, decibel):
    x, y = ascending(d)
    step = spacing(x)
    size = min(segment or int(np.clip(2 * np.sqrt(len(y)), 16, 4096)), len(y))
    if size < 4:
        raise FitTheSigmaError("The segments are too short")
    shift = max(size - int(size * overlap / 100), 1)
    if (len(y) // shift + 1) * (size // 2 + 1) > 50_000_000:
        raise FitTheSigmaError("The image would be too large. Use longer segments or less overlap.")
    frequency, when, density = scipy.signal.spectrogram(y, 1 / step, "hann", size, size - shift)
    funit = frequency_unit(d.x_unit)
    unit = per(f"{d.y_unit}²" if d.y_unit else "", funit)
    if decibel:
        density = 10 * np.log10(np.maximum(density, density.max() * 1e-12 or 1e-300))
        unit = f"dB, {unit}" if unit else "dB"
    return Output(matrix=Grid(density, float(x[0] + when[0]), shift * step, 0.0, float(frequency[1]),
                              with_unit(d.x_name, d.x_unit), with_unit("Frequency", funit), with_unit("Power density", unit)),
                  numbers={"Resolution": float(frequency[1])})


# --- calculus -------------------------------------------------------------------------


@operation("derivative", "Derivative", "Calculus",
           Param("smooth", "Smoothing window (0 = none)", 0, "int", min=0),
           help="dy/dx by central differences, also for uneven spacing.")
def derivative(d, smooth):
    x, y = merged(d)
    if len(x) < 3:
        raise FitTheSigmaError("At least three different x values are needed")
    if smooth >= 5:
        y = scipy.signal.savgol_filter(y, min(smooth | 1, len(y) if len(y) % 2 else len(y) - 1), 2)
    return _xy(d, x, np.gradient(y, x), f"d{d.y_name}/d{d.x_name}", per(d.y_unit, d.x_unit))


@operation("integral", "Integral", "Calculus",
           help="Running integral by the trapezoid rule, and the total area.")
def integral(d):
    x, y = ascending(d)
    pieces = np.diff(x) * (y[1:] + y[:-1]) / 2
    total = np.concatenate([[0], np.cumsum(pieces)])
    numbers = {"Area": float(total[-1]), "Area above zero": float(np.sum(np.maximum(pieces, 0)))}
    return _xy(d, x, total, f"Integral of {d.y_name}", times(d.y_unit, d.x_unit), **numbers)


# --- reshaping ------------------------------------------------------------------------


@operation("interpolate", "Interpolate", "Reshape",
           Param("method", "Method", "linear", "choice",
                 (("linear", "Linear"), ("cubic", "Cubic spline"), ("pchip", "Monotone (PCHIP)"),
                  ("smoothing", "Smoothing spline"))),
           Param("points", "Number of points", 200, "int", min=2, max=10_000_000),
           help="Resample onto evenly spaced x values.")
def interpolate_(d, method, points):
    x, y = merged(d)
    if len(x) < (5 if method == "smoothing" else 2):
        raise FitTheSigmaError("There are not enough different x values")
    grid = np.linspace(x[0], x[-1], points)
    if method == "linear":
        out = np.interp(grid, x, y)
    elif method == "cubic":
        out = scipy.interpolate.CubicSpline(x, y)(grid)
    elif method == "pchip":
        out = scipy.interpolate.PchipInterpolator(x, y)(grid)
    else:
        out = scipy.interpolate.make_smoothing_spline(x, y)(grid)
    return _xy(d, grid, out, f"{d.y_name} interpolated")


@operation("average", "Average in groups", "Reshape",
           Param("size", "Points per group", 10, "int", min=2),
           help="Replace each group of consecutive points with its mean and the error of the mean.")
def average(d, size):
    x, y = ascending(d)
    n = len(y) // size
    if n < 1:
        raise FitTheSigmaError("The groups are larger than the data")
    gx, gy = x[: n * size].reshape(n, size), y[: n * size].reshape(n, size)
    return Output([(d.x_name, d.x_unit, gx.mean(1)), (f"{d.y_name} mean", d.y_unit, gy.mean(1)),
                   (f"σ {d.y_name}", d.y_unit, gy.std(1, ddof=1) / np.sqrt(size))],
                  {"Points left over": len(y) - n * size}, "points")


@operation("normalize", "Normalize", "Reshape",
           Param("method", "Scale to", "max", "choice",
                 (("max", "Maximum = 1"), ("range", "Range 0 to 1"), ("area", "Area = 1"),
                  ("zscore", "Mean 0, deviation 1"))))
def normalize(d, method):
    x, y = ascending(d)
    if method == "max":
        shift, scale = 0.0, np.max(np.abs(y))
    elif method == "range":
        shift, scale = y.min(), np.ptp(y)
    elif method == "area":
        shift, scale = 0.0, np.trapezoid(y, x)
    else:
        shift, scale = y.mean(), y.std(ddof=1)
    if not scale:
        raise FitTheSigmaError("The data cannot be scaled: they are constant or zero")
    return _xy(d, x, (y - shift) / scale, f"{d.y_name} normalized", "")


@operation("baseline", "Remove baseline", "Reshape",
           Param("method", "Baseline", "als", "choice",
                 (("als", "Smooth curve under the peaks"), ("line", "Line through the ends"),
                  ("mean", "Mean value"), ("poly", "Polynomial"))),
           Param("stiffness", "Stiffness (log₁₀)", 6.0, min=1, max=12, help="Smooth curve only"),
           Param("degree", "Degree", 2, "int", min=1, max=9, help="Polynomial only"),
           help="Subtract a slowly varying background.")
def baseline(d, method, stiffness, degree):
    x, y = ascending(d)
    if method == "mean":
        base = np.full_like(y, y.mean())
    elif method == "line":
        n = max(1, len(y) // 20)
        x1, x2, y1, y2 = x[:n].mean(), x[-n:].mean(), y[:n].mean(), y[-n:].mean()
        base = y1 + (x - x1) * ((y2 - y1) / (x2 - x1) if x2 != x1 else 0)
    elif method == "poly":
        base = np.polynomial.Polynomial.fit(x, y, min(degree, len(x) - 1))(x)
    else:  # asymmetric least squares: points above the curve hardly count
        n = len(y)
        if n < 5:
            raise FitTheSigmaError("At least five points are needed")
        # The penalty is the sum of the squared second differences: a matrix with five diagonals.
        bands = np.zeros((5, n))
        bands[2, :-2] += 1
        bands[2, 1:-1] += 4
        bands[2, 2:] += 1
        bands[1, 1:-1] -= 2
        bands[1, 2:] -= 2
        bands[3, :-2] -= 2
        bands[3, 1:-1] -= 2
        bands[0, 2:] = bands[4, :-2] = 1
        bands *= 10.0**stiffness
        weights = np.ones(n)
        for _ in range(20):
            system = bands.copy()
            system[2] += weights
            base = scipy.linalg.solve_banded((2, 2), system, weights * y)
            updated = np.where(y > base, 0.01, 0.99)
            if np.array_equal(updated, weights):
                break
            weights = updated
    return Output([(d.x_name, d.x_unit, x), (f"{d.y_name} corrected", d.y_unit, y - base),
                   ("Baseline", d.y_unit, base)], {}, "line")


# --- peaks and distributions ----------------------------------------------------------


@operation("peaks", "Find peaks", "Peaks and distributions",
           Param("prominence", "Minimum prominence (% of range)", 5.0, min=0, max=100),
           Param("distance", "Minimum distance (points)", 1, "int", min=1),
           Param("negative", "Look for dips instead", False, "bool"),
           help="Position, height and width of each peak.")
def peaks(d, prominence, distance, negative):
    x, y = ascending(d)
    z = -y if negative else y
    found, _ = scipy.signal.find_peaks(z, prominence=max(prominence / 100 * np.ptp(z), 1e-300), distance=distance)
    if not len(found):
        raise FitTheSigmaError("No peaks found. Try a smaller prominence.")
    _, _, left, right = scipy.signal.peak_widths(z, found, 0.5)
    index = np.arange(len(x))
    width = np.interp(right, index, x) - np.interp(left, index, x)
    # The vertex of the parabola through three points is finer than the sampling.
    before, after = x[found] - x[found - 1], x[found + 1] - x[found]
    rise, fall = (y[found] - y[found - 1]) / before, (y[found + 1] - y[found]) / after
    a, b = (fall - rise) / (before + after), (rise * after + fall * before) / (before + after)
    shift = -b / (2 * a)
    fine = np.abs(shift) <= np.maximum(before, after)
    center = np.where(fine, x[found] + shift, x[found])
    height = np.where(fine, y[found] - b * b / (4 * a), y[found])
    return Output([(d.x_name, d.x_unit, center), (d.y_name, d.y_unit, height), ("Width", d.x_unit, width)],
                  {"Peaks": len(found)}, "points")


@operation("histogram", "Histogram", "Peaks and distributions",
           Param("bins", "Bins (0 = automatic)", 0, "int", min=0, max=100_000),
           Param("density", "Show", "count", "choice", (("count", "Counts"), ("density", "Probability density"))),
           help="Distribution of the values of y. Uncertainties of the counts are their square roots.")
def histogram(d, bins, density):
    counts, edges = np.histogram(d.y, bins or min(len(np.histogram_bin_edges(d.y, "auto")) - 1, 1000))
    center, sigma, width = (edges[1:] + edges[:-1]) / 2, np.sqrt(counts), np.diff(edges)
    name, unit, values = "Counts", "", counts.astype(float)
    if density == "density":
        scale = counts.sum() * width
        name, unit, values, sigma = "Density", per("", d.y_unit), counts / scale, sigma / scale
    return Output([(d.y_name, d.y_unit, center), (name, unit, values), (f"σ {name}", unit, sigma)],
                  {"Bins": len(counts), "Bin width": float(width[0])}, "bars")


@operation("crossings", "Level crossings", "Peaks and distributions",
           Param("level", "Level", 0.0),
           Param("direction", "Direction", "both", "choice",
                 (("both", "Both"), ("up", "Rising"), ("down", "Falling"))),
           help="Where the curve crosses a level, by linear interpolation.")
def crossings(d, level, direction):
    x, y = ascending(d)
    z = y - level
    up = (z[:-1] < 0) & (z[1:] >= 0)
    down = (z[:-1] > 0) & (z[1:] <= 0)
    at = np.flatnonzero({"both": up | down, "up": up, "down": down}[direction])
    if not len(at):
        raise FitTheSigmaError("The curve never crosses this level")
    where = x[at] - z[at] * (x[at + 1] - x[at]) / (z[at + 1] - z[at])
    numbers = {"Crossings": len(at)}
    if len(at) > 1:
        numbers["Mean distance"] = float(np.mean(np.diff(where)))
    return Output([(d.x_name, d.x_unit, where), (d.y_name, d.y_unit, np.full(len(where), level))], numbers, "points")


# --- statistics -----------------------------------------------------------------------


@operation("describe", "Describe", "Statistics", help="Mean, deviation, quartiles and shape of the distribution.")
def describe(d):
    y = d.y
    q1, median, q3 = np.percentile(y, [25, 50, 75])
    numbers = {"Points": len(y), "Mean": float(y.mean()), "Standard deviation": float(y.std(ddof=1)),
               "Error of the mean": float(scipy.stats.sem(y)), "Median": float(median), "Minimum": float(y.min()),
               "Maximum": float(y.max()), "First quartile": float(q1), "Third quartile": float(q3),
               "RMS": float(np.sqrt(np.mean(y**2)))}
    if np.ptp(y) > 0 and len(y) > 3:
        numbers["Skewness"] = float(scipy.stats.skew(y))
        numbers["Kurtosis"] = float(scipy.stats.kurtosis(y))
    return Output(numbers=numbers)


@operation("weighted_mean", "Weighted mean", "Statistics",
           help="Best estimate from measurements with different uncertainties, and whether they agree.")
def weighted_mean(d):
    if d.sigma is None:
        raise FitTheSigmaError(f'Set an uncertainty for column "{d.y_name}" first')
    ok = d.sigma > 0
    if ok.sum() < 2:
        raise FitTheSigmaError("At least two values with an uncertainty above zero are needed")
    y, w = d.y[ok], 1 / d.sigma[ok] ** 2
    mean = float(np.sum(w * y) / np.sum(w))
    chi2 = float(np.sum(w * (y - mean) ** 2))
    dof = len(y) - 1
    return Output(numbers={"Points": len(y), "Weighted mean": mean, "Uncertainty": float(1 / np.sqrt(np.sum(w))),
                           "χ²": chi2, "Degrees of freedom": dof, "p-value": float(scipy.stats.chi2.sf(chi2, dof))})


@operation("correlation", "Linear correlation", "Statistics", help="Pearson and Spearman coefficients of x and y.")
def correlation(d):
    if len(d.x) < 3 or np.ptp(d.x) == 0 or np.ptp(d.y) == 0:
        raise FitTheSigmaError("Correlation needs at least three points that vary on both axes")
    r, s = scipy.stats.pearsonr(d.x, d.y), scipy.stats.spearmanr(d.x, d.y)
    return Output(numbers={"Points": len(d.x), "Pearson r": float(r.statistic), "p-value (Pearson)": float(r.pvalue),
                           "Spearman ρ": float(s.statistic), "p-value (Spearman)": float(s.pvalue)})


@operation("t_test", "t-test against a value", "Statistics", Param("expected", "Expected mean", 0.0),
           help="Is the mean compatible with an expected value?")
def t_test(d, expected):
    if np.ptp(d.y) == 0:
        raise FitTheSigmaError("All values are equal, so the test is not defined")
    r = scipy.stats.ttest_1samp(d.y, expected)
    low, high = r.confidence_interval(0.95)
    return Output(numbers={"Mean": float(d.y.mean()), "Expected mean": expected, "t": float(r.statistic),
                           "Degrees of freedom": int(r.df), "p-value": float(r.pvalue),
                           "95% interval, from": float(low), "95% interval, to": float(high)})


@operation("compare", "Compare two columns", "Statistics",
           Param("test", "Test", "welch", "choice",
                 (("welch", "t-test (Welch)"), ("paired", "Paired t-test"), ("mannwhitney", "Mann–Whitney"),
                  ("ks", "Kolmogorov–Smirnov"), ("levene", "Equal variances (Levene)"))),
           needs_second=True, help="Do two samples come from the same distribution?")
def compare(d, test):
    a, b = d.y, d.second
    result = {"welch": lambda: scipy.stats.ttest_ind(a, b, equal_var=False), "paired": lambda: scipy.stats.ttest_rel(a, b),
              "mannwhitney": lambda: scipy.stats.mannwhitneyu(a, b), "ks": lambda: scipy.stats.ks_2samp(a, b),
              "levene": lambda: scipy.stats.levene(a, b)}[test]()
    return Output(numbers={f"Mean of {d.y_name}": float(a.mean()), f"Mean of {d.second_name}": float(b.mean()),
                           "Statistic": float(result.statistic), "p-value": float(result.pvalue)})


MOST_PAIRS = 20  # groups compared two by two: beyond this the table is too long to read, and slow to calculate


@operation("anova", "Compare groups (ANOVA)", "Statistics",
           Param("test", "Test", "anova", "choice",
                 (("anova", "ANOVA"), ("welch", "ANOVA, unequal variances (Welch)"), ("kruskal", "Kruskal–Wallis (ranks)"))),
           needs_groups=True,
           help="Do several groups have the same mean? The table compares them two by two, with p-values already corrected "
                "for the number of comparisons.")
def anova(d, test):
    samples = [d.y[d.groups == k] for k in range(len(d.group_names))]
    for name, v in zip(d.group_names, samples):
        if len(v) < 2:
            raise FitTheSigmaError(f'Group "{name}" has fewer than two values')
    k, total = len(samples), len(d.y)
    n = np.array([len(v) for v in samples], float)
    mean, variance = np.array([v.mean() for v in samples]), np.array([v.var(ddof=1) for v in samples])
    spread = variance.min() if test == "welch" else variance.max()
    if not spread > 1e-28 * float(np.max(d.y**2)):  # also what rounding leaves of equal values
        raise FitTheSigmaError("The values inside a group are all equal, so the test is not defined")
    between, within = float(np.sum(n * (mean - d.y.mean()) ** 2)), float(np.sum((n - 1) * variance))
    numbers: dict[str, object] = {"Groups": k, "Points": total}
    if test == "kruskal":
        result = scipy.stats.kruskal(*samples)
        numbers |= {"H": float(result.statistic), "Degrees of freedom": k - 1, "p-value": float(result.pvalue)}
    else:
        if test == "anova":
            dof = total - k
            f = between / (k - 1) / (within / dof)
        else:
            w = n / variance
            center = np.sum(w * mean) / w.sum()
            loss = np.sum((1 - w / w.sum()) ** 2 / (n - 1))
            f = np.sum(w * (mean - center) ** 2) / (k - 1) / (1 + 2 * (k - 2) / (k * k - 1) * loss)
            dof = (k * k - 1) / (3 * loss)
        numbers |= {"F": float(f), "Degrees of freedom": k - 1, "Degrees of freedom inside the groups": dof if test == "anova" else float(dof),
                    "p-value": float(scipy.stats.f.sf(f, k - 1, dof)), "Part explained by the groups (η²)": between / (between + within)}
    if np.isfinite(equal := float(scipy.stats.levene(*samples).pvalue)):
        numbers["p-value for equal variances (Levene)"] = equal
    if k > MOST_PAIRS:
        return Output(numbers=numbers)
    later, first = _pairs(k)
    columns = [("Group", "", np.array([d.group_names[i] for i in later], object)),
               ("Compared with", "", np.array([d.group_names[i] for i in first], object))]
    if test == "kruskal":
        middle = np.array([np.median(v) for v in samples])
        p = np.array([scipy.stats.mannwhitneyu(samples[i], samples[j]).pvalue for i, j in zip(later, first)])
        return Output([*columns, ("Difference of the medians", d.y_unit, middle[later] - middle[first]), ("p-value", "", _holm(p))], numbers)
    difference = mean[later] - mean[first]
    if test == "anova":  # Tukey-Kramer
        error, dofs = np.sqrt(within / dof / 2 * (1 / n[later] + 1 / n[first])), np.full(len(later), float(dof))
    else:  # Games-Howell
        a, b = variance[later] / n[later], variance[first] / n[first]
        error, dofs = np.sqrt((a + b) / 2), (a + b) ** 2 / (a**2 / (n[later] - 1) + b**2 / (n[first] - 1))
    p = scipy.stats.studentized_range.sf(np.abs(difference) / error, k, dofs)
    reach = _studentized_limit(k, dofs) * error
    return Output([*columns, ("Difference of the means", d.y_unit, difference), ("95% interval, from", d.y_unit, difference - reach),
                   ("95% interval, to", d.y_unit, difference + reach), ("p-value", "", np.clip(p, 0, 1))], numbers)


def _pairs(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of groups once: the second with the first, the third with the first..."""
    first, later = np.triu_indices(k, 1)
    return later, first


def _holm(p: np.ndarray) -> np.ndarray:
    """p-values corrected for the number of comparisons."""
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1)
    return out


def _studentized_limit(k: int, dof: np.ndarray) -> np.ndarray:
    """95% point of the studentized range. Each takes 0.2 s, so many of them are interpolated from a few: it is smooth in 1/dof."""
    u, inverse = np.unique(1 / dof, return_inverse=True)
    if len(u) <= 7:
        return scipy.stats.studentized_range.ppf(0.95, k, 1 / u)[inverse]
    nodes = (u[0] + u[-1]) / 2 - (u[-1] - u[0]) / 2 * np.cos(np.linspace(0, np.pi, 7))
    exact = np.log(scipy.stats.studentized_range.ppf(0.95, k, 1 / nodes))
    return np.exp(scipy.interpolate.BarycentricInterpolator(nodes, exact)(1 / dof))


@operation("normality", "Normality", "Statistics", help="Shapiro–Wilk test. A small p-value means not Gaussian.")
def normality(d):
    if len(d.y) < 3 or np.ptp(d.y) == 0:
        raise FitTheSigmaError("At least three different values are needed")
    r = scipy.stats.shapiro(d.y[:5000])
    return Output(numbers={"Points": min(len(d.y), 5000), "W": float(r.statistic), "p-value": float(r.pvalue)})
