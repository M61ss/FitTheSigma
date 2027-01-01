"""Example projects. The data are simulated, and say so."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from fitthesigma.i18n import tr
from fitthesigma.session import Session


def pendulum(sp: Session) -> str:
    rng = np.random.default_rng(7)
    length = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    period = 2 * np.pi * np.sqrt(length / 9.81) + rng.normal(0, 0.006, 9)
    table = sp.new_table(tr("Pendulum"), {"L (m)": length, "T (s)": period.round(3)})
    sp.column(table, "L", uncertainty=0.001, comment=tr("Simulated data"))
    sp.column(table, "T", uncertainty=0.006)
    sp.add_column(table, "T²", unit="s²", formula="T^2")
    graph = sp.plot(table, "L", "T²")
    fit = sp.fit(table, "L", "T²", "line", graph=graph, residuals=True, band="confidence")
    sp.panel(graph, 0, legend="bottom-right")
    g, error = 4 * np.pi**2 / fit["m"], 4 * np.pi**2 / fit["m"] ** 2 * fit.errors["m"]
    from fitthesigma.core.numbers import format_measure

    sp.annotate(graph, f"T^2 = (4\\pi^2/g) L\ng = {format_measure(g, error, 'm/s^2', markup=True)}", 0.05, 0.93)
    sp.new_note(tr("Notes"), tr("Simple pendulum, simulated data.\n\nThe slope of T² against L is 4π²/g. The column T² is "
                                "calculated by a formula, and its uncertainty is propagated from T.\nTry it: change a value in "
                                "the table and watch the graph, then fit again."))
    return graph


def discharge(sp: Session) -> str:
    rng = np.random.default_rng(3)
    t = np.arange(0, 60, 1.5)
    v = 9.0 * np.exp(-t / 12.4) + 0.12 + rng.normal(0, 0.05, len(t))
    table = sp.new_table(tr("Capacitor discharge"), {"t (s)": t, "V (V)": v.round(3)})
    sp.column(table, "V", uncertainty=0.05, comment=tr("Simulated data"))
    graph = sp.plot(table, "t", "V")
    sp.fit(table, "t", "V", "exp_offset", graph=graph, residuals=True)
    return graph


def spectrum(sp: Session) -> str:
    rng = np.random.default_rng(11)
    energy = np.linspace(100, 900, 400)
    clean = 900 * np.exp(-energy / 260) + 40
    for height, center, sigma in ((620, 356, 13), (260, 303, 12), (480, 662, 17)):
        clean += height * np.exp(-0.5 * ((energy - center) / sigma) ** 2)
    counts = rng.poisson(clean)
    table = sp.new_table(tr("Spectrum"), {"E (keV)": energy.round(2), tr("Counts"): counts})
    sp.add_column(table, "σ", formula=f"sqrt([{tr('Counts')}])", uncertainty=None)
    sp.column(table, "σ", uncertainty=None, comment=tr("Simulated data"))
    sp.column(table, tr("Counts"), uncertainty="σ")
    graph = sp.plot(table, "E", tr("Counts"))
    sp.style(graph, 0, marker_size=2.5, error_cap=0)
    sp.fit(table, "E", tr("Counts"), "multi_peak", shape="gauss", count=2, baseline=1, x_min=260, x_max=430, graph=graph)
    sp.fit(table, "E", tr("Counts"), "gauss", x_min=600, x_max=730, graph=graph)
    for trace in (1, 2):
        sp.style(graph, trace, fit_range_only=True, line_width=2)
    return graph


def diffraction(sp: Session) -> str:
    x, y = np.linspace(-6, 6, 321), np.linspace(-4, 4, 215)
    xx, yy = np.meshgrid(x, y)
    image = (np.sinc(xx * 0.55) * np.sinc(yy * 0.9)) ** 2 * np.cos(np.pi * xx * 1.35) ** 2
    image = 1000 * image + np.random.default_rng(5).exponential(1.5, image.shape)
    matrix = sp.new_matrix(tr("Diffraction (simulated)"), image, x[0], x[1] - x[0], y[0], y[1] - y[0])
    sp.matrix(matrix, x_label="x (mm)", y_label="y (mm)", z_label=tr("Intensity"))
    graph = sp.plot_matrix(matrix, colormap="magma")
    sp.style(graph, 0, z_log=True, z_min=1.0)
    sp.graph(graph, width=170, height=100)
    sp.plot(sp.profile(matrix, "x", at=0.0), "x", tr("Intensity"), "line")
    return graph


EXAMPLES: list[tuple[str, str, Callable[[Session], str]]] = [
    ("Pendulum", "Straight-line fit with propagated uncertainties", pendulum),
    ("Capacitor discharge", "Exponential fit with residuals", discharge),
    ("Spectrum", "Several Gaussian peaks over a background", spectrum),
    ("Diffraction", "Image on a logarithmic scale and its profile", diffraction),
]
