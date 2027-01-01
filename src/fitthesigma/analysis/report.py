"""Fit results in words: for the results panel, for notes and for figures."""

from __future__ import annotations

import math

from fitthesigma.analysis import models
from fitthesigma.core.model import Fit
from fitthesigma.core.numbers import format_measure, format_number
from fitthesigma.core.times import format_date
from fitthesigma.plotting.markup import escape, plain


def verdict(fit: Fit) -> str:
    """What the chi-square says about the fit, in one sentence."""
    p = fit.stats.get("p_value")
    if p is None:
        return ""
    if p < 0.001:
        return "The data do not agree with this function within their uncertainties."
    if p < 0.05:
        return "The agreement is weak: check the function and the uncertainties."
    if p > 0.999:
        return "The points are closer to the curve than their uncertainties suggest: these may be overestimated."
    return "The data agree with this function within their uncertainties."


def value_text(parameter, markup: bool = False) -> str:
    if parameter.fixed:
        unit = f" {parameter.unit}" if parameter.unit else ""
        return format_number(parameter.value) + unit
    return format_measure(parameter.value, parameter.stderr, parameter.unit, markup=markup)


def numbers(fit: Fit) -> list[tuple[str, str]]:
    s = fit.stats
    rows = [("Points", str(s.get("points", ""))), ("Degrees of freedom", str(s.get("dof", "")))]
    if fit.x_origin:
        rows.append(("x is in seconds from", format_date(fit.x_origin, 0)))
    if s.get("curves"):
        rows.insert(0, ("Curves fitted together", str(s["curves"])))
    if s.get("chi2") is not None:
        rows.append(("χ²", format_number(s["chi2"], 4)))
        if s.get("chi2_reduced") is not None:
            rows += [("χ² reduced", format_number(s["chi2_reduced"], 3)), ("p-value", format_number(s["p_value"], 2))]
    if s.get("r2") is not None:
        rows.append(("R²", f"{s['r2']:.6f}".rstrip("0").rstrip(".")))
    if s.get("residual_sd") is not None:
        rows.append(("Residual deviation", format_number(s["residual_sd"], 3)))
    if s.get("simulated"):
        rows.append(("Simulated data sets", str(s["simulated"])))
        for name, (low, high) in s["intervals"].items():
            digits = max(2, math.ceil(math.log10(max(abs(low), abs(high)) / (high - low))) + 2) if high > low else 6
            rows.append((f"68% interval of {plain(escape(name))}", f"{format_number(low, digits)} … {format_number(high, digits)}"))
    return rows


def correlation(fit: Fit) -> list[list[float]]:
    c = fit.covariance
    n = len(c)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            scale = math.sqrt(c[i][i] * c[j][j]) if c[i][i] > 0 and c[j][j] > 0 else 0
            out[i][j] = c[i][j] / scale if scale and math.isfinite(scale) else float("nan")
    return out


def as_text(fit: Fit, translate=lambda s: s) -> str:
    model = models.build(fit.model)
    lines = [f"{fit.name}: y = {plain(model.formula)}", ""]
    width = max(len(p.name) for p in fit.parameters)
    lines += [f"{p.name.ljust(width)} = {value_text(p)}" + (f"  ({translate('fixed')})" if p.fixed else "")
              for p in fit.parameters]
    lines.append("")
    lines += [f"{translate(k)}: {v}" for k, v in numbers(fit)]
    if sentence := verdict(fit):
        lines += ["", translate(sentence)]
    lines += [translate(w) for w in fit.warnings]
    return "\n".join(lines)


def as_markup(fit: Fit) -> str:
    """A compact block to place on the figure."""
    lines = [f"{escape(p.name)} = {value_text(p, markup=True)}" for p in fit.parameters]
    if fit.stats.get("chi2") is not None:
        lines.append(f"\\chi^2/dof = {format_number(fit.stats['chi2'], 3)}/{fit.stats['dof']}")
    elif fit.stats.get("r2") is not None:
        lines.append(f"R^2 = {fit.stats['r2']:.4f}")
    return "\n".join(lines)
