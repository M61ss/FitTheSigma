"""Fit functions: the built-in catalogue, multi-peak models and user formulas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import signal, special

from plotessa.core.errors import PlotessaError
from plotessa.core.expressions import free_parameters, parse

SQRT2PI = np.sqrt(2 * np.pi)
FWHM = 2 * np.sqrt(2 * np.log(2))


@dataclass
class Model:
    key: str
    label: str
    formula: str  # shown to the user, in figure markup
    parameters: list[str]
    function: Callable  # f(x, *parameters)
    guess: Callable[[np.ndarray, np.ndarray], list[float]]
    group: str = ""
    positive: tuple[str, ...] = ()  # parameters that only make sense above zero
    spec: dict = field(default_factory=dict)

    def __call__(self, x, *p):
        with np.errstate(all="ignore"):
            return np.asarray(self.function(np.asarray(x, float), *p), float) + 0.0 * np.asarray(x, float)


# --- helpers for starting values ------------------------------------------------------


def _line_guess(x, y):
    if len(x) < 2 or np.ptp(x) == 0:
        return [0.0, float(np.mean(y)) if len(y) else 0.0]
    m, q = np.polyfit(x, y, 1)
    return [float(m), float(q)]


def _edges(x, y):
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    n = max(1, len(xs) // 10)
    return xs, ys, float(np.mean(ys[:n])), float(np.mean(ys[-n:]))


def _exp_guess(x, y):
    """y = y0 + A exp(-x/tau), from the integral equation y = y0' - (1/tau) * integral(y)."""
    xs, ys, first, last = _edges(x, y)
    span = float(np.ptp(xs)) or 1.0
    try:
        integral = np.concatenate([[0], np.cumsum(np.diff(xs) * (ys[1:] + ys[:-1]) / 2)])
        design = np.column_stack([integral, xs, np.ones_like(xs)])
        rate = -np.linalg.lstsq(design, ys, rcond=None)[0][0]
        if not np.isfinite(rate) or rate == 0 or abs(rate) * span > 1e3 or abs(rate) * span < 1e-3:
            raise ValueError
    except (ValueError, np.linalg.LinAlgError):
        rate = 3.0 / span
    basis = np.exp(np.clip(-xs * rate, -700, 700))
    amplitude, offset = np.linalg.lstsq(np.column_stack([basis, np.ones_like(xs)]), ys, rcond=None)[0]
    if not np.isfinite(amplitude):
        amplitude, offset = first - last, last
    return [float(amplitude), float(1 / rate), float(offset)]


def _peak(x, y):
    """Baseline, signed height, centre and full width at half maximum."""
    xs, ys, first, last = _edges(x, y)
    window = max(3, len(ys) // 40 * 2 + 1)
    smooth = signal.savgol_filter(ys, window, 1) if len(ys) > window else ys
    base = float(np.median([first, last]))
    k = int(np.argmax(np.abs(smooth - base)))
    height = float(smooth[k] - base)
    above = np.abs(smooth - base) >= abs(height) / 2
    left = right = k
    while left > 0 and above[left - 1]:
        left -= 1
    while right < len(xs) - 1 and above[right + 1]:
        right += 1
    span = float(np.ptp(xs)) or 1.0
    width = float(xs[right] - xs[left]) or span / max(len(xs), 5)
    return base, height or 1.0, float(xs[k]), width


def _sine_guess(x, y):
    xs, ys, *_ = _edges(x, y)
    offset = float(np.mean(ys))
    span = float(np.ptp(xs)) or 1.0
    # Least-squares periodogram: works for uneven sampling too.
    step = np.median(np.diff(xs)) if len(xs) > 1 else span
    top = np.pi / step if step > 0 else 2 * np.pi * len(xs) / span
    omegas = np.linspace(0.5 * np.pi / span, min(top, 2 * np.pi * len(xs) / span), min(20 * len(xs) + 200, 5000))
    centered = ys - offset
    if np.allclose(centered, 0):
        return [1.0, 2 * np.pi / span, 0.0, offset]
    thin = slice(None, None, max(1, len(xs) // 4000))
    power = signal.lombscargle(xs[thin], centered[thin], omegas)
    omega = float(omegas[int(np.argmax(power))])
    design = np.column_stack([np.sin(omega * xs), np.cos(omega * xs), np.ones_like(xs)])
    s, c, offset = np.linalg.lstsq(design, ys, rcond=None)[0]
    return [float(np.hypot(s, c)), omega, float(np.arctan2(c, s)), float(offset)]


def _damped_guess(x, y):
    a, omega, phi, offset = _sine_guess(x, y)
    xs, ys, *_ = _edges(x, y)
    parts = np.array_split(np.arange(len(xs)), 4)
    if len(xs) >= 16:
        start, end = np.std(ys[parts[0]]), np.std(ys[parts[-1]])
        distance = np.mean(xs[parts[-1]]) - np.mean(xs[parts[0]])
        if start > end > 0:
            tau = float(distance / np.log(start / end))
            return [float(start * np.sqrt(2) * np.exp(np.mean(xs[parts[0]]) / tau)), tau, omega, phi, offset]
    return [a, float(np.ptp(xs)) or 1.0, omega, phi, offset]


def _power_guess(x, y):
    ok = (x > 0) & (y * np.sign(np.nanmedian(y) or 1) > 0)
    if ok.sum() < 2:
        return [1.0, 1.0]
    sign = np.sign(np.nanmedian(y)) or 1.0
    b, a = np.polyfit(np.log(x[ok]), np.log(np.abs(y[ok])), 1)
    return [float(sign * np.exp(a)), float(b)]


def _log_guess(x, y):
    ok = x > 0
    if ok.sum() < 2:
        return [1.0, 0.0]
    b, a = np.polyfit(np.log(x[ok]), y[ok], 1)
    return [float(b), float(a)]


def _sigmoid_guess(x, y):
    xs, ys, first, last = _edges(x, y)
    middle = float(xs[int(np.argmin(np.abs(ys - (first + last) / 2)))])
    return [first, last - first, middle, (float(np.ptp(xs)) or 1.0) / 10]


def _hill_guess(x, y):
    xs, ys, first, last = _edges(x, y)
    middle = float(xs[int(np.argmin(np.abs(ys - (first + last) / 2)))])
    return [first, last, middle if middle > 0 else 1.0, 1.0]


def _lognormal_guess(x, y):
    base, height, center, width = _peak(x, y)
    center = center if center > 0 else 1.0
    return [base, height, center, max(width / center / FWHM, 0.05)]


def _double_exp_guess(x, y):
    a, tau, offset = _exp_guess(x, y)
    return [a / 2, tau / 3, a / 2, tau * 1.5, offset]


# --- peak shapes ----------------------------------------------------------------------


def gaussian(x, height, center, sigma):
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def lorentzian(x, height, center, width):
    return height / (1 + (2 * (x - center) / width) ** 2)


def voigt(x, height, center, sigma, gamma):
    peak = special.voigt_profile(0.0, abs(sigma), abs(gamma))
    return height * special.voigt_profile(x - center, abs(sigma), abs(gamma)) / peak


def _hill(x, base, top, k, n):
    x = np.maximum(x, 0)
    with np.errstate(all="ignore"):
        return base + (top - base) * np.where(x > 0, 1 / (1 + (k / np.where(x > 0, x, 1)) ** n), 0.0)


CATALOGUE: list[Model] = [
    Model("line", "Line", "m x + q", ["m", "q"], lambda x, m, q: m * x + q, _line_guess, "Polynomials"),
    Model("proportional", "Line through the origin", "m x", ["m"], lambda x, m: m * x,
          lambda x, y: [float(np.sum(x * y) / (np.sum(x * x) or 1))], "Polynomials"),
    Model("constant", "Constant", "c", ["c"], lambda x, c: c + 0 * x, lambda x, y: [float(np.mean(y))],
          "Polynomials"),
    Model("exp", "Exponential decay", "A e^{-x/\\tau}", ["A", "tau"], lambda x, a, t: a * np.exp(-x / t),
          lambda x, y: _exp_guess(x, y)[:2], "Exponentials"),
    Model("exp_offset", "Exponential with offset", "y_0 + A e^{-x/\\tau}", ["A", "tau", "y0"],
          lambda x, a, t, c: c + a * np.exp(-x / t), _exp_guess, "Exponentials"),
    Model("exp_double", "Double exponential", "y_0 + A_1 e^{-x/\\tau_1} + A_2 e^{-x/\\tau_2}",
          ["A1", "tau1", "A2", "tau2", "y0"],
          lambda x, a, t, b, u, c: c + a * np.exp(-x / t) + b * np.exp(-x / u), _double_exp_guess, "Exponentials"),
    Model("gauss", "Gaussian", "y_0 + A e^{-(x-\\mu)^2/2\\sigma^2}", ["y0", "A", "mu", "sigma"],
          lambda x, c, a, m, s: c + gaussian(x, a, m, s),
          lambda x, y: (lambda b, h, c, w: [b, h, c, w / FWHM])(*_peak(x, y)), "Peaks", ("sigma",)),
    Model("lorentz", "Lorentzian", "y_0 + A / (1 + 4(x-x_0)^2/w^2)", ["y0", "A", "x0", "w"],
          lambda x, c, a, m, w: c + lorentzian(x, a, m, w), lambda x, y: list(_peak(x, y)), "Peaks", ("w",)),
    Model("voigt", "Voigt", "y_0 + A V(x-x_0; \\sigma, \\gamma)", ["y0", "A", "x0", "sigma", "gamma"],
          lambda x, c, a, m, s, g: c + voigt(x, a, m, s, g),
          lambda x, y: (lambda b, h, c, w: [b, h, c, w / FWHM / 1.6, w / 4])(*_peak(x, y)), "Peaks",
          ("sigma", "gamma")),
    Model("lognormal", "Log-normal peak", "y_0 + A e^{-ln^2(x/x_0)/2s^2}", ["y0", "A", "x0", "s"],
          lambda x, c, a, m, s: c + a * np.exp(-0.5 * (np.log(np.where(x > 0, x, np.nan) / m) / s) ** 2),
          _lognormal_guess, "Peaks", ("x0", "s")),
    Model("sine", "Sine", "y_0 + A sin(\\omega x + \\phi)", ["A", "omega", "phi", "y0"],
          lambda x, a, w, p, c: c + a * np.sin(w * x + p), _sine_guess, "Oscillations"),
    Model("damped_sine", "Damped sine", "y_0 + A e^{-x/\\tau} sin(\\omega x + \\phi)",
          ["A", "tau", "omega", "phi", "y0"],
          lambda x, a, t, w, p, c: c + a * np.exp(-x / t) * np.sin(w * x + p), _damped_guess, "Oscillations"),
    Model("power", "Power law", "A x^b", ["A", "b"],
          lambda x, a, b: a * np.power(np.where(x > 0, x, np.nan if b < 0 else 0.0), b), _power_guess, "Growth"),
    Model("log", "Logarithm", "a ln(x) + b", ["a", "b"],
          lambda x, a, b: a * np.log(np.where(x > 0, x, np.nan)) + b, _log_guess, "Growth"),
    Model("sigmoid", "Sigmoid", "y_0 + A / (1 + e^{-(x-x_0)/w})", ["y0", "A", "x0", "w"],
          lambda x, c, a, m, w: c + a * special.expit((x - m) / w), _sigmoid_guess, "Growth"),
    Model("hill", "Hill", "y_0 + (y_1-y_0) x^n / (k^n + x^n)", ["y0", "y1", "k", "n"], _hill, _hill_guess,
          "Growth", ("k",)),
]
_BY_KEY = {m.key: m for m in CATALOGUE}

PEAK_SHAPES = {
    "gauss": ("Gaussian", ["A", "mu", "sigma"], gaussian, lambda h, c, w: [h, c, w / FWHM]),
    "lorentz": ("Lorentzian", ["A", "x0", "w"], lorentzian, lambda h, c, w: [h, c, w]),
    "voigt": ("Voigt", ["A", "x0", "sigma", "gamma"], voigt, lambda h, c, w: [h, c, w / FWHM / 1.6, w / 4]),
}


def polynomial(degree: int) -> Model:
    degree = int(degree)
    if not 0 <= degree <= 12:
        raise PlotessaError("The degree of a polynomial must be between 0 and 12")
    names = [f"a{i}" for i in range(degree + 1)]
    formula = " + ".join(["a_0", "a_1 x"][: degree + 1] + [f"a_{{{i}}} x^{{{i}}}" for i in range(2, degree + 1)])

    def guess(x, y):
        if len(x) <= degree:
            return [0.0] * (degree + 1)
        poly = np.polynomial.Polynomial.fit(x, y, degree).convert()
        return list(np.pad(poly.coef, (0, degree + 1 - len(poly.coef))).astype(float))

    return Model("poly", "Polynomial", formula, names,
                 lambda x, *a: np.polynomial.polynomial.polyval(x, np.asarray(a, float)), guess, "Polynomials")


def multi_peak(shape: str, count: int, baseline: int = 0) -> Model:
    """Sum of ``count`` peaks over a polynomial baseline of the given degree."""
    if shape not in PEAK_SHAPES:
        raise PlotessaError(f"Unknown peak shape: {shape}")
    count, baseline = int(count), int(baseline)
    if not 1 <= count <= 20 or not 0 <= baseline <= 3:
        raise PlotessaError("Use 1 to 20 peaks and a baseline of degree 0 to 3")
    label, base_names, function, convert = PEAK_SHAPES[shape]
    k = len(base_names)
    names = [f"b{i}" for i in range(baseline + 1)]
    names += [f"{n}_{i + 1}" for i in range(count) for n in base_names]

    def evaluate(x, *p):
        total = np.polynomial.polynomial.polyval(x, np.asarray(p[: baseline + 1], float))
        for i in range(count):
            start = baseline + 1 + i * k
            total = total + function(x, *p[start : start + k])
        return total

    def guess(x, y):
        order = np.argsort(x)
        xs, ys = x[order], y[order].astype(float)
        base = float(np.percentile(ys, 10))
        out = [base] + [0.0] * baseline
        remaining = ys - base
        noise = max(3, len(xs) // 60 * 2 + 1)
        if len(xs) > noise:
            remaining = signal.savgol_filter(remaining, noise, 1)
        peaks = []
        for _ in range(count):  # take the tallest, subtract it, repeat
            top = int(np.argmax(remaining))
            height = float(remaining[top])
            left = right = top
            while left > 0 and remaining[left - 1] > height / 2:
                left -= 1
            while right < len(xs) - 1 and remaining[right + 1] > height / 2:
                right += 1
            # Use the narrower side, so a neighbour does not inflate the width.
            half = min((xs[top] - xs[left]) or np.inf, (xs[right] - xs[top]) or np.inf)
            width = 2 * half if np.isfinite(half) else float(np.ptp(xs)) / (5 * count)
            peaks.append((height or 1.0, float(xs[top]), float(width)))
            remaining = remaining - gaussian(xs, height, xs[top], width / FWHM)
        for height, center, width in sorted(peaks, key=lambda q: q[1]):
            out += convert(height, center, width)
        return out

    positive = tuple(n for n in names if n.split("_")[0] in ("sigma", "gamma", "w"))
    return Model("multi_peak", "Several peaks", f"baseline + \\Sigma {label}", names, evaluate, guess, "Peaks",
                 positive)


def custom(expression: str) -> Model:
    expr = parse(expression)
    if "x" not in expr.names:
        raise PlotessaError("The fit formula must contain x")
    names = free_parameters(expr)
    if not names:
        raise PlotessaError("The fit formula has no parameters to find")
    if not expr.is_elementwise:
        raise PlotessaError("A fit formula cannot use functions of the whole column, such as mean")

    def evaluate(x, *p):
        return expr.evaluate({"x": x, **dict(zip(names, p))})

    return Model("custom", "Your formula", expr.text, names, evaluate, lambda x, y: [1.0] * len(names), "Custom")


def build(spec: dict) -> Model:
    """Make a model from its saved description, e.g. {"key": "poly", "degree": 2}."""
    key = spec.get("key", "")
    if key == "poly":
        model = polynomial(spec.get("degree", 2))
    elif key == "multi_peak":
        model = multi_peak(spec.get("shape", "gauss"), spec.get("count", 2), spec.get("baseline", 0))
    elif key == "custom":
        model = custom(spec.get("expression", ""))
    elif key in _BY_KEY:
        model = _BY_KEY[key]
    else:
        raise PlotessaError(f"Unknown fit function: {key}")
    model.spec = dict(spec)
    return model


def parameter_unit(model: Model, name: str, x_unit: str, y_unit: str) -> str:
    """Unit of a parameter, worked out from the units of the data. Empty if unknown."""
    if model.key == "custom":
        return ""
    stem = name.split("_")[0].rstrip("0123456789") if name not in ("y0", "y1", "x0") else name
    if model.key in ("poly", "multi_peak") and stem in ("a", "b") and "_" not in name:
        degree = int(name[1:])
        if degree == 0:
            return y_unit
        power = {1: "", 2: "²", 3: "³"}.get(degree, f"^{degree}")
        return f"{y_unit or '1'}/{x_unit}{power}" if x_unit else ""
    if model.key == "power" or (model.key == "log" and name == "b"):
        return y_unit if model.key == "log" else ""
    if model.key == "hill" and name == "n" or name == "s":
        return ""
    if name == "m":
        return f"{y_unit or '1'}/{x_unit}" if x_unit else y_unit
    if stem in ("A", "y0", "y1", "q", "c", "a"):
        return y_unit
    if stem in ("tau", "mu", "sigma", "x0", "w", "gamma", "x", "k"):
        return x_unit
    if name == "omega":
        return f"rad/{x_unit}" if x_unit else "rad"
    return "rad" if name == "phi" else ""
