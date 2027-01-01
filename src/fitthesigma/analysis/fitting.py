"""Least-squares fitting with uncertainties on y and x."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import scipy  # loaded in parts, when first used

from fitthesigma.analysis.models import Model
from fitthesigma.core.errors import FitTheSigmaError


class FitError(FitTheSigmaError):
    pass


@dataclass
class FitResult:
    values: np.ndarray
    stderr: np.ndarray
    covariance: np.ndarray
    stats: dict
    warnings: list[str] = field(default_factory=list)


def slope(model: Model, x: np.ndarray, p) -> np.ndarray:
    span = float(np.ptp(x)) or max(abs(float(x[0])), 1.0)
    h = 1e-5 * span
    return (model(x + h, *p) - model(x - h, *p)) / (2 * h)


def parameter_gradient(model: Model, x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """df/dp at every x, one column per parameter."""
    p = np.asarray(p, float)
    out = np.empty((len(x), len(p)))
    for i, value in enumerate(p):
        h = 6e-6 * max(abs(value), 1e-8)
        up, down = p.copy(), p.copy()
        up[i], down[i] = value + h, value - h
        out[:, i] = (model(x, *up) - model(x, *down)) / (2 * h)
    return out


def usable(x, y, sigma_y, sigma_x):
    """The points that can be fitted, without missing values, and what to tell about the others."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sy = None if sigma_y is None else np.asarray(sigma_y, float)
    sx = None if sigma_x is None else np.asarray(sigma_x, float)
    ok = np.isfinite(x) & np.isfinite(y)
    warnings: list[str] = []
    for s in (sy, sx):
        if s is not None:
            ok &= np.isfinite(s)
    if sy is not None or sx is not None:
        total = np.zeros_like(x) + (0 if sy is None else sy**2) + (0 if sx is None else sx**2)
        zero = ok & (total <= 0)
        if zero.any():
            if zero.sum() == ok.sum():
                sy = sx = None
                warnings.append("All uncertainties are zero, so they were ignored.")
            else:
                warnings.append(f"{int(zero.sum())} points have zero uncertainty and were left out.")
                ok &= ~zero
    x, y = x[ok], y[ok]
    sy = None if sy is None else sy[ok]
    sx = None if sx is None else sx[ok]
    return x, y, sy, sx, warnings


def fit(model: Model, x, y, sigma_y=None, sigma_x=None, start=None, fixed=None, bounds=None,
        tolerance: float = 1e-14) -> FitResult:
    """Fit ``model`` to the data.

    With uncertainties, chi-square is minimised with the effective variance
    sigma_y^2 + (f'(x) sigma_x)^2, and parameter errors follow directly from it. Without
    them, every point weighs the same and errors are scaled to the scatter of the data.
    """
    x, y, sy, sx, warnings = usable(x, y, sigma_y, sigma_x)
    n_params = len(model.parameters)
    fixed = np.zeros(n_params, bool) if fixed is None else np.asarray(fixed, bool)
    free = ~fixed
    n_free = int(free.sum())
    if len(x) == 0:
        raise FitError("There are no points to fit in this range")
    if len(x) < n_free:
        raise FitError(f"{len(x)} points are too few for {n_free} parameters")

    p0 = np.array(model.guess(x, y) if start is None else start, float)
    if len(p0) != n_params:
        raise FitError("The number of starting values does not match the function")
    if not np.all(np.isfinite(p0)):
        raise FitError("Starting values must be numbers")
    lower, upper = np.full(n_params, -np.inf), np.full(n_params, np.inf)
    for i, name in enumerate(model.parameters):
        if name in model.positive:
            lower[i] = 0.0
            if start is None:
                p0[i] = abs(p0[i])
    if bounds is not None:
        for i, (low, high) in enumerate(bounds):
            if low is not None:
                lower[i] = max(lower[i], low)
            if high is not None:
                upper[i] = high
            if lower[i] >= upper[i]:
                raise FitError(f"Limits of {model.parameters[i]}: the minimum must be below the maximum")
    tiny = 1e-9 * np.where(np.isfinite(upper - lower), upper - lower, np.maximum(np.abs(p0), 1.0))
    p0 = np.where(free, np.clip(p0, np.where(np.isfinite(lower), lower + tiny, lower),
                                np.where(np.isfinite(upper), upper - tiny, upper)), p0)

    weighted = sy is not None or sx is not None

    def full(q):
        p = p0.copy()
        p[free] = q
        return p

    def spread(p):
        variance = np.zeros_like(x)
        if sy is not None:
            variance = variance + sy**2
        if sx is not None:
            variance = variance + (slope(model, x, p) * sx) ** 2
        return np.sqrt(np.maximum(variance, 1e-300))

    y_scale = float(np.std(y)) or max(float(np.abs(y).max()), 1.0)

    def residuals(q):
        p = full(q)
        r = (y - model(x, *p)) / (spread(p) if weighted else y_scale)
        return np.where(np.isfinite(r), r, 1e6)

    if not np.all(np.isfinite(model(x, *p0))):
        raise FitError("The function has no value at some points with these starting values. "
                       "Change them, or fit a smaller range.")

    dof = len(x) - n_free
    covariance = np.zeros((n_params, n_params))
    if n_free:
        # Parameters of very different size are normal (1e-19 next to 300), so scale by the start.
        size = np.where(np.abs(p0[free]) > 0, np.abs(p0[free]), 1.0)

        def scaled(u):
            return residuals(u * size)

        with np.errstate(all="ignore"):  # trials far from the solution may overflow
            best = scipy.optimize.least_squares(scaled, p0[free] / size, jac="3-point",
                                                bounds=(lower[free] / size, upper[free] / size), x_scale="jac",
                                                ftol=tolerance, xtol=tolerance, gtol=tolerance,
                                                max_nfev=500 * (n_free + 1))
        p = full(best.x * size)
        if best.status <= 0:
            warnings.append("The fit stopped before converging. Try better starting values.")
        jac = best.jac / size
        norm = np.linalg.norm(jac, axis=0)
        safe = np.where(norm > 0, norm, 1.0)
        _, s, vt = np.linalg.svd(jac / safe, full_matrices=False)
        if s[-1] < 1e-10 * s[0] or (norm == 0).any():
            warnings.append("Some parameters cannot be determined separately from these data. "
                            "Hold one of them fixed, or use a simpler function.")
            partial = np.full((n_free, n_free), np.inf)
        else:
            partial = (vt.T / s**2) @ vt / np.outer(safe, safe)
        at_limit = [n for n, v, lo, hi in zip(np.array(model.parameters)[free], p[free], lower[free], upper[free])
                    if (np.isfinite(lo) and v - lo <= 1e-6 * max(abs(lo), abs(v), 1e-12))
                    or (np.isfinite(hi) and hi - v <= 1e-6 * max(abs(hi), 1e-12))]
        if at_limit:
            warnings.append(f"At the limit: {', '.join(at_limit)}. The error is not reliable.")
    else:
        p, partial = p0, np.zeros((0, 0))

    predicted = model(x, *p)
    residual = y - predicted
    rss = float(np.sum(residual**2))
    distance = np.abs(residual / spread(p)) if weighted else None  # of each point from the curve, in sigmas
    chi2 = float(np.sum(distance**2)) if weighted else None
    if not weighted:
        # partial is y_scale^2 (J^T J)^-1; the scatter of the data sets the size of the errors.
        if dof <= 0:
            partial = np.full_like(partial, np.inf)
        elif np.isfinite(partial).all():
            partial = partial * (rss / dof / y_scale**2)
    covariance[np.ix_(free, free)] = partial
    if dof <= 0:
        warnings.append("As many parameters as points: the curve passes through them and the quality "
                        "of the fit cannot be judged.")
    variance = np.diag(covariance)
    stderr = np.sqrt(np.where(variance >= 0, variance, np.nan))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    out = {
        "points": len(x), "dof": dof, "rss": rss,
        "r2": 1 - rss / tss if tss > 0 else None,
        "chi2": chi2, "chi2_reduced": chi2 / dof if weighted and dof > 0 else None,
        "p_value": float(scipy.special.chdtrc(dof, chi2)) if weighted and dof > 0 else None,
        "residual_sd": float(np.sqrt(rss / dof)) if dof > 0 else None,
        "farthest": float(distance.max()) if weighted else None,
        "weighted": weighted,
    }
    return FitResult(p, stderr, covariance, out, warnings)


def simulate(model: Model, x, y, sigma_y, sigma_x, result: FitResult, fixed, bounds, count: int) -> FitResult:
    """Errors of the parameters from ``count`` simulated data sets, each fitted again.

    The usual errors suppose that the function is nearly straight around the minimum. This does
    not: it takes the fitted curve as true, scatters points around it and looks at how much the
    parameters move. The scatter comes from the uncertainties or, without them, from the
    residuals (residual bootstrap). Always the same random numbers, so results can be repeated.
    """
    if not 50 <= count <= 20_000:
        raise FitError("Simulate between 50 and 20000 data sets")
    x, y, sy, sx, _ = usable(x, y, sigma_y, sigma_x)
    free = ~np.asarray(fixed, bool)
    dof = result.stats["dof"]
    if not free.any() or dof <= 0:
        return result
    random = np.random.default_rng(0)
    truth = model(x, *result.values)
    residual = (y - truth) * np.sqrt(len(x) / dof)
    found = []
    for _ in range(count):
        if sy is None and sx is None:
            fake_x, fake_y = x, truth + random.choice(residual, len(x))
        else:
            fake_y = truth if sy is None else truth + sy * random.standard_normal(len(x))
            fake_x = x if sx is None else x + sx * random.standard_normal(len(x))
        try:
            found.append(fit(model, fake_x, fake_y, sy, sx, result.values, fixed, bounds, 1e-8).values)
        except (FitError, ValueError):  # a set of points this function cannot follow
            continue
    if len(found) < 0.9 * count:
        raise FitError("Too many of the simulated data sets cannot be fitted. Use the standard errors.")
    found = np.array(found)
    low, high = np.percentile(found, [15.865, 84.135], axis=0)
    # Half of the 68% interval, not the standard deviation, which a few extreme results can inflate.
    stderr = np.where(free, (high - low) / 2, 0.0)
    spread = found.std(axis=0)
    safe = np.where(spread > 0, spread, 1.0)
    covariance = np.atleast_2d(np.cov(found, rowvar=False)) * np.outer(stderr / safe, stderr / safe)
    intervals = {n: [float(a), float(b)] for n, a, b, f in zip(model.parameters, low, high, free) if f}
    return FitResult(result.values, stderr, covariance,
                     result.stats | {"simulated": len(found), "intervals": intervals}, result.warnings)


def fit_together(model: Model, data: list[tuple], shared: list[str], starts: list[list[float]], fixed, bounds) -> list[FitResult]:
    """Fit several curves at once, with the ``shared`` parameters equal in all of them.

    ``data`` holds (x, y, sigma_y, sigma_x) for each curve. Everything is done by one ordinary
    fit over the joined points, whose parameters are the shared ones and a set of the others for
    each curve. Each result has the values of its curve and the statistics of the whole.
    """
    warnings: list[str] = []
    clean = []
    use = []
    for k, title in ((2, "y"), (3, "x")):
        present = [d[k] is not None for d in data]
        use.append(all(present))
        if any(present) and not all(present):
            warnings.append(f"Only some of the curves have uncertainties on {title}, so these were ignored.")
    for x, y, sy, sx in data:
        columns = [np.asarray(x, float), np.asarray(y, float), np.asarray(sy, float) if use[0] else None,
                   np.asarray(sx, float) if use[1] else None]
        ok = np.isfinite(columns[0]) & np.isfinite(columns[1])
        if use[0] or use[1]:
            variance = sum((s**2 for s in columns[2:] if s is not None), np.zeros(len(ok)))
            ok &= np.isfinite(variance) & (variance > 0)
        if not ok.any():
            raise FitError("There are no points to fit in this range")
        clean.append([None if c is None else c[ok] for c in columns])
    ends = np.cumsum([len(c[0]) for c in clean])
    pieces = [slice(int(e) - len(c[0]), int(e)) for e, c in zip(ends, clean)]

    names: list[str] = []
    places = np.zeros((len(clean), len(model.parameters)), int)  # where each curve finds its parameters
    for j, name in enumerate(model.parameters):
        if name in shared:
            places[:, j] = len(names)
            names.append(name)
        else:
            places[:, j] = np.arange(len(clean)) + len(names)
            names += [f"{name} ({i + 1})" for i in range(len(clean))]
    p0, held, limits, positive = np.zeros(len(names)), np.zeros(len(names), bool), [(None, None)] * len(names), []
    for j, name in enumerate(model.parameters):
        for place in set(places[:, j]):
            of = [i for i in range(len(clean)) if places[i, j] == place]
            p0[place] = float(np.median([starts[i][j] for i in of]))
            held[place], limits[place] = fixed[j], bounds[j]
            if name in model.positive:
                positive.append(names[place])

    def joined(x, *p):
        p = np.asarray(p, float)
        return np.concatenate([model(x[piece], *p[places[i]]) for i, piece in enumerate(pieces)])

    everything = Model("together", "", "", names, joined, lambda x, y: list(p0), positive=tuple(positive))
    whole = [None if clean[0][k] is None else np.concatenate([c[k] for c in clean]) for k in range(4)]
    result = fit(everything, *whole, start=p0, fixed=held, bounds=limits)
    stats_ = result.stats | {"curves": len(clean), "shared": list(shared)}
    return [FitResult(result.values[at], result.stderr[at], result.covariance[np.ix_(at, at)], dict(stats_),
                      warnings + result.warnings) for at in places]


def band(model: Model, x, p, covariance, dof: int, weighted: bool, level: float = 0.6827,
         residual_sd: float | None = None) -> np.ndarray:
    """Half width of the confidence band; with ``residual_sd``, of the prediction band."""
    x = np.asarray(x, float)
    gradient = parameter_gradient(model, x, p)
    variance = np.einsum("ij,jk,ik->i", gradient, np.asarray(covariance, float), gradient)
    if residual_sd is not None:
        variance = variance + residual_sd**2
    tail = 0.5 + level / 2
    factor = scipy.special.ndtri(tail) if weighted or dof <= 0 else scipy.special.stdtrit(dof, tail)
    return factor * np.sqrt(np.maximum(variance, 0))


def fingerprint(*arrays) -> str:
    digest = hashlib.sha1(usedforsecurity=False)
    for a in arrays:
        digest.update(b"-" if a is None else np.ascontiguousarray(a, float).tobytes())
    return digest.hexdigest()[:16]
