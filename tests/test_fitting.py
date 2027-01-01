"""Checks against published reference results (NIST StRD, York 1966/Pearson data)."""

import numpy as np
import pytest

from fitthesigma.analysis import fitting, models
from fitthesigma.analysis.fitting import FitError, band, fit


def test_nist_misra1a():
    y = [10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78]
    x = [77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760.0]
    r = fit(models.custom("b1*(1-exp(-b2*x))"), x, y, start=[500, 0.0001])
    assert r.values == pytest.approx([238.94212918, 5.5015643181e-04], rel=1e-7)
    assert r.stderr == pytest.approx([2.7070075241, 7.2668688436e-06], rel=1e-5)
    assert r.stats["rss"] == pytest.approx(0.12455138894, rel=1e-8)


def test_york_line_with_errors_on_both_axes():
    x = [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4]
    y = [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5]
    wx = np.array([1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1.0])
    wy = np.array([1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500])
    r = fit(models.build({"key": "line"}), x, y, 1 / np.sqrt(wy), 1 / np.sqrt(wx))
    assert r.values == pytest.approx([-0.480533, 5.479910], rel=1e-5)
    assert r.stats["chi2"] == pytest.approx(11.86635, rel=1e-5)


def test_weighted_line_matches_the_textbook_formula():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 10, 30)
    s = rng.uniform(0.1, 0.5, 30)
    y = 2 * x + 1 + rng.normal(0, s)
    w = 1 / s**2
    delta = w.sum() * (w * x * x).sum() - (w * x).sum() ** 2
    m = (w.sum() * (w * x * y).sum() - (w * x).sum() * (w * y).sum()) / delta
    r = fit(models.build({"key": "line"}), x, y, s)
    assert r.values[0] == pytest.approx(m, rel=1e-9)
    assert r.stderr == pytest.approx([np.sqrt(w.sum() / delta), np.sqrt((w * x * x).sum() / delta)], rel=1e-7)


def test_unweighted_line_matches_polyfit():
    rng = np.random.default_rng(2)
    x = np.linspace(-5, 5, 40)
    y = 3 * x - 2 + rng.normal(0, 1, 40)
    p, cov = np.polyfit(x, y, 1, cov=True)
    r = fit(models.build({"key": "line"}), x, y)
    assert r.values == pytest.approx(p)
    assert r.covariance == pytest.approx(cov, rel=1e-6)


TRUTH = {
    "line": [2, 1], "proportional": [2.5], "constant": [4], "exp": [5, 2], "exp_offset": [5, 2, 1],
    "exp_double": [4, 0.5, 3, 4, 1], "gauss": [1, 5, 4, 0.7], "lorentz": [1, 5, 4, 0.9],
    "voigt": [1, 5, 4, 0.4, 0.3], "lognormal": [0.5, 5, 3, 0.4], "sine": [2, 5, 0.5, 1],
    "damped_sine": [3, 4, 6, 0.3, 0.5], "power": [2, 1.5], "log": [2, 1], "sigmoid": [1, 4, 5, 0.6],
    "hill": [0.5, 6, 3, 3],
}


@pytest.mark.parametrize("key", [m.key for m in models.CATALOGUE])
@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e5])
def test_automatic_start_finds_every_built_in_model(key, scale):
    """Noisy synthetic data, no help with starting values, and x in very different units."""
    model = models.build({"key": key})
    x = np.linspace(0.05, 10, 300)
    clean = model(x, *TRUTH[key])
    noise = 0.01 * (np.ptp(clean) or 1)
    y = clean + np.random.default_rng(3).normal(0, noise, len(x))
    r = fit(model, x * scale, y)
    assert r.stats["residual_sd"] == pytest.approx(noise, rel=0.2)


def test_negative_gaussian_dip():
    x = np.linspace(-5, 5, 200)
    y = 10 - 3 * np.exp(-0.5 * ((x - 1) / 0.5) ** 2) + np.random.default_rng(0).normal(0, 0.05, 200)
    r = fit(models.build({"key": "gauss"}), x, y)
    assert r.values == pytest.approx([10, -3, 1, 0.5], abs=0.05)


def test_overlapping_peaks():
    x = np.linspace(0, 20, 500)
    y = (0.5 + models.gaussian(x, 10, 6, 0.8) + models.gaussian(x, 6, 9, 0.6) + models.gaussian(x, 3, 14, 1)
         + np.random.default_rng(5).normal(0, 0.1, 500))
    r = fit(models.build({"key": "multi_peak", "shape": "gauss", "count": 3, "baseline": 0}), x, y)
    assert r.values[[2, 5, 8]] == pytest.approx([6, 9, 14], abs=0.05)
    assert r.values[[1, 4, 7]] == pytest.approx([10, 6, 3], abs=0.2)


def test_fixed_and_limited_parameters():
    x = np.linspace(0, 5, 50)
    y = 2 * x + 1
    r = fit(models.build({"key": "line"}), x, y, start=[1, 0.5], fixed=[False, True])
    assert r.values[1] == 0.5 and r.stderr[1] == 0
    r = fit(models.build({"key": "line"}), x, y, start=[1, 0], bounds=[(None, 1.5), (None, None)])
    assert r.values[0] <= 1.5 and any("limit" in w for w in r.warnings)


def test_problems_are_reported():
    with pytest.raises(FitError, match="too few"):
        fit(models.build({"key": "gauss"}), [1, 2], [1, 2])
    with pytest.raises(FitError, match="no points"):
        fit(models.build({"key": "line"}), [np.nan], [1])
    r = fit(models.custom("a*b*x"), np.arange(5.0), 2 * np.arange(5.0))
    assert any("separately" in w for w in r.warnings)
    assert np.isinf(r.stderr).all()


def test_zero_uncertainty_points_are_left_out():
    r = fit(models.build({"key": "line"}), np.arange(5.0), np.arange(5.0), [0, 1, 1, 1, 1])
    assert r.stats["points"] == 4 and r.warnings


def test_nan_rows_are_skipped():
    r = fit(models.build({"key": "line"}), [0, 1, 2, np.nan, 4], [0, 1, 2, 3, np.nan])
    assert r.stats["points"] == 3


def test_confidence_band_of_a_line():
    x = np.linspace(0, 10, 20)
    y = x + np.random.default_rng(0).normal(0, 1, 20)
    model = models.build({"key": "line"})
    r = fit(model, x, y)
    grid = np.array([0.0, 5.0, 10.0])
    s = r.stats["residual_sd"]
    expected = s * np.sqrt(1 / 20 + (grid - 5) ** 2 / np.sum((x - 5) ** 2))
    got = band(model, grid, r.values, r.covariance, r.stats["dof"], False, 0.6827)
    from scipy import stats
    assert got == pytest.approx(expected * stats.t.ppf(0.84135, 18), rel=1e-5)


def test_coverage_of_parameter_errors():
    """Over many simulated experiments the quoted error must match the real scatter."""
    rng = np.random.default_rng(9)
    model = models.build({"key": "exp"})
    x = np.linspace(0, 5, 25)
    pulls = []
    for _ in range(200):
        y = model(x, 5, 2) + rng.normal(0, 0.1, 25)
        r = fit(model, x, y, np.full(25, 0.1))
        pulls.append((r.values - [5, 2]) / r.stderr)
    assert np.std(pulls, axis=0) == pytest.approx([1, 1], abs=0.15)


# several curves


def decays(seed=0, n=40):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 10, n)
    return t, [a * np.exp(-t / 3.0) + rng.normal(0, 0.05, n) for a in (2.0, 5.0, 9.0)]


def test_shared_parameter_matches_a_direct_solution():
    from scipy.optimize import curve_fit

    t, ys = decays()
    model = models.custom("A*exp(-x/tau)")
    s = np.full(len(t), 0.05)
    order = [model.parameters.index(n) for n in ("A", "tau")]
    start = [0.0, 0.0]
    start[order[0]], start[order[1]] = 3.0, 2.0
    got = fitting.fit_together(model, [(t, y, s, None) for y in ys], ["tau"], [start] * 3, [False] * 2, [(None, None)] * 2)

    def joined(_, a, b, c, tau):
        return np.concatenate([k * np.exp(-t / tau) for k in (a, b, c)])

    best, cov = curve_fit(joined, np.zeros(3 * len(t)), np.concatenate(ys), p0=[3, 3, 3, 2], sigma=np.tile(s, 3), absolute_sigma=True)
    for i, r in enumerate(got):
        assert r.values[order] == pytest.approx([best[i], best[3]], rel=1e-6)
        assert r.stderr[order] == pytest.approx(np.sqrt([cov[i, i], cov[3, 3]]), rel=1e-3)
        assert r.stats["dof"] == 3 * len(t) - 4 and r.stats["curves"] == 3


def test_nothing_shared_is_the_same_as_separate_fits():
    t, ys = decays(1)
    model, s = models.build({"key": "line"}), np.full(len(t), 0.05)
    together = fitting.fit_together(model, [(t, y, s, None) for y in ys], [], [[0.0, 1.0]] * 3, [False] * 2, [(None, None)] * 2)
    for y, r in zip(ys, together):
        alone = fitting.fit(model, t, y, s)
        assert r.values == pytest.approx(alone.values, rel=1e-6)
        assert r.stderr == pytest.approx(alone.stderr, rel=1e-4)


def test_curves_of_different_length_with_gaps_and_partial_uncertainties():
    model = models.build({"key": "line"})
    x = np.arange(6.0)
    a = (x, np.where(x == 2, np.nan, 2 * x + 1), np.ones(6), None)
    b = (x[:4], 2 * x[:4] - 3, None, None)
    one, two = fitting.fit_together(model, [a, b], ["m"], [[1.0, 0.0]] * 2, [False] * 2, [(None, None)] * 2)
    assert one.values == pytest.approx([2, 1]) and two.values == pytest.approx([2, -3])
    assert "Only some of the curves have uncertainties on y" in one.warnings[0]


def simulated(spec, x, truth, sigma, given=True, hold=()):
    m = models.build(spec)
    y = m(x, *truth) + np.random.default_rng(3).normal(0, sigma, len(x))
    data = (x, y, np.full(len(x), sigma) if given else None, None)
    fixed = [name in hold for name in m.parameters]
    bounds = [(None, None)] * len(fixed)
    plain = fitting.fit(m, *data, truth, fixed, bounds)
    return plain, fitting.simulate(m, *data, plain, fixed, bounds, 1000)


@pytest.mark.parametrize("given", [True, False])
def test_simulated_errors_agree_with_theory_for_a_line(given):
    plain, simulation = simulated({"key": "line"}, np.linspace(0, 1, 12), [2, 1], 0.05, given)
    assert simulation.stderr == pytest.approx(plain.stderr, rel=0.12)
    assert simulation.covariance[0, 1] == pytest.approx(plain.covariance[0, 1], rel=0.25)
    assert (simulation.values == plain.values).all()


def test_simulated_errors_show_asymmetry():
    m, x = models.build({"key": "exp_offset"}), np.linspace(0, 3, 12)
    y, sigma, rest = m(x, 5, 2, 1), np.full(12, 0.2), ([False] * 3, [(None, None)] * 3)
    exact = fitting.fit(m, x, y, sigma, None, [5, 2, 1], *rest)
    simulation = fitting.simulate(m, x, y, sigma, None, exact, *rest, 1000)
    low, high = simulation.stats["intervals"]["tau"]
    assert high - 2 > 1.3 * (2 - low) > 0


def test_simulation_leaves_fixed_parameters_alone():
    _, simulation = simulated({"key": "line"}, np.linspace(0, 1, 12), [2, 1], 0.05, hold=("q",))
    assert simulation.stderr[1] == 0 and not simulation.covariance[1].any() and "q" not in simulation.stats["intervals"]
    with pytest.raises(fitting.FitError):
        fitting.simulate(models.build({"key": "line"}), [0, 1, 2], [0, 1, 2], None, None, simulation, [False] * 2, [], 3)


@pytest.mark.parametrize("key", [m.key for m in models.CATALOGUE])
def test_units_and_number_of_points_do_not_matter(key):
    """Signals of 1e-12 or times of 1e6, 25 or 40 000 points: always the same curve."""
    rng = np.random.default_rng(4)
    model = models.build({"key": key})
    for n, x_unit, y_unit in ((25, 1e6, 1e-12), (2500, 1e-9, 1e5), (2500, 1e6, 1e5), (40_000, 1.0, 1e-12)):
        x = np.sort(rng.uniform(0.05, 10, n))
        clean = model(x, *TRUTH[key])
        noise = 0.01 * (np.ptp(clean) or 1)
        y = clean + rng.normal(0, noise, n)
        order = rng.permutation(n)
        r = fit(model, x[order] * x_unit, y[order] * y_unit)
        assert r.stats["rss"] <= 1.02 * np.sum((y - clean) ** 2) * y_unit**2, (n, x_unit, y_unit)


def test_few_periods_in_many_points():
    """The frequency was looked for in steps too large when there were many points."""
    x = np.arange(200_000) / 1e4
    y = np.sin(x) + np.random.default_rng(1).normal(0, 0.1, len(x))
    assert fit(models.build({"key": "sine"}), x, y).values[:2] == pytest.approx([1, 1], abs=2e-3)
