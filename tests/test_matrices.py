"""Matrices: operations with a known answer, points to a grid, profiles."""

import numpy as np
import pytest

from fitthesigma.analysis.matrices import MATRIX_OPERATIONS, gridded, line_profile
from fitthesigma.analysis.operations import Grid
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.session import Session


def surface(function, rows=20, columns=30, x0=-1.0, dx=0.1, y0=2.0, dy=0.2):
    x, y = np.meshgrid(x0 + dx * np.arange(columns), y0 + dy * np.arange(rows))
    return Grid(function(x, y) + 0.0 * x, x0, dx, y0, dy, "x (mm)", "y (mm)", "h (nm)")


def run(key, grid, **options):
    return MATRIX_OPERATIONS[key].run(grid, **options)


def test_background_of_known_surfaces():
    tilted = surface(lambda x, y: 3 * x - 2 * y + 7)
    assert run("background", tilted).values == pytest.approx(np.zeros((20, 30)), abs=1e-9)
    curved = surface(lambda x, y: x * x - x * y + 0.5 * y * y)
    assert run("background", curved, method="curved").values == pytest.approx(np.zeros((20, 30)), abs=1e-9)
    assert run("background", surface(lambda x, y: np.sin(9 * y)), method="rows").values == pytest.approx(np.zeros((20, 30)))
    assert run("background", surface(lambda x, y: np.sin(9 * x)), method="columns").values == pytest.approx(np.zeros((20, 30)))


def test_background_ignores_holes():
    g = surface(lambda x, y: 3 * x - 2 * y)
    g.values[3:6, 4:9] = np.nan
    out = run("background", g).values
    assert np.isnan(out).sum() == 15 and np.nanmax(np.abs(out)) < 1e-9


def test_slope_uses_the_steps_of_the_axes():
    assert run("gradient", surface(lambda x, y: 3 * x + 4 * y)).values == pytest.approx(np.full((20, 30), 5.0))


def test_smoothing_keeps_constants_and_holes():
    g = surface(lambda x, y: 5.0)
    g.values[0, 0] = np.nan
    for method in ("gauss", "median", "average"):
        out = run("smooth", g, method=method).values
        assert np.isnan(out[0, 0]) and np.nanmax(np.abs(out - 5)) < 1e-9


def test_median_removes_a_spike():
    g = surface(lambda x, y: x)
    clean = g.values.copy()
    g.values[10, 10] = 1e6
    assert run("smooth", g, method="median").values[10, 10] == pytest.approx(clean[10, 10], abs=0.11)


def test_bin_moves_the_centres():
    g = surface(lambda x, y: x + y)
    out = run("bin", g, columns=3, rows=2)
    x, y = np.meshgrid(out.x0 + out.dx * np.arange(10), out.y0 + out.dy * np.arange(10))
    assert out.values == pytest.approx(x + y)


def test_transpose_and_mirror():
    g = surface(lambda x, y: x)
    t = run("turn", g)
    assert t.values.shape == (30, 20) and (t.x0, t.dx, t.y_label) == (g.y0, g.dy, "x (mm)")
    assert run("turn", g, method="mirror_x").values[0, 0] == g.values[0, -1]


def test_transform_finds_a_pattern():
    g = surface(lambda x, y: np.cos(2 * np.pi * 2 * x), rows=16, columns=50, dx=0.05)
    out = run("fft", g)
    row, column = np.unravel_index(np.argmax(out.values), out.values.shape)
    assert abs(out.x0 + column * out.dx) == pytest.approx(2) and out.y0 + row * out.dy == pytest.approx(0)
    assert out.values.max() == pytest.approx(0.5) and out.x_label == "1/x (1/mm)"


def test_formula_with_position_and_other_matrices():
    sp = Session()
    sp.new_matrix("Light", [[5.0, 6.0], [7.0, 8.0]], x0=1, dx=2)
    sp.new_matrix("Dark", [[1.0, 1.0], [2.0, 2.0]])
    sp.new_matrix("Small", [[1.0]])

    def values(formula):
        return sp.project.by_name("matrices", sp.transform("Light", "formula", formula=formula)).values.tolist()

    assert values("z - [Dark]") == [[4, 5], [5, 6]]
    assert values("x + 10*y") == [[1, 3], [11, 13]]
    assert values("2") == [[2, 2], [2, 2]]
    with pytest.raises(FitTheSigmaError, match="different size"):
        values("z + Small")
    with pytest.raises(FitTheSigmaError, match="Unknown name"):
        values("z + Nothing")


@pytest.mark.parametrize("key", MATRIX_OPERATIONS)
@pytest.mark.parametrize("values", [np.full((3, 3), np.nan), np.zeros((1, 1)), np.full((2, 3), np.inf), np.zeros((4, 1))])
def test_poor_matrices_give_a_message_or_a_result(key, values):
    try:
        out = run(key, Grid(values))
    except FitTheSigmaError:
        return
    assert out.values.ndim == 2


def test_points_on_a_grid_are_placed_not_interpolated():
    x, y = np.meshgrid(np.arange(4) * 0.5, np.arange(3) + 10.0)
    z = np.random.default_rng(0).random(12)
    order = np.random.default_rng(1).permutation(12)
    g = gridded(x.ravel()[order], y.ravel()[order], z[order])
    assert g.values == pytest.approx(z.reshape(3, 4)) and (g.x0, g.dx, g.y0, g.dy) == (0, 0.5, 10, 1)


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_scattered_points_follow_a_plane(method):
    rng = np.random.default_rng(2)
    x, y = rng.random(300) * 1e-3, rng.random(300) * 1e4  # very different sizes
    g = gridded(x, y, 2e3 * x + 1e-4 * y, 25, 15, method)
    xx, yy = np.meshgrid(g.x0 + g.dx * np.arange(25), g.y0 + g.dy * np.arange(15))
    assert g.values.shape == (15, 25) and np.isfinite(g.values).mean() > 0.7
    assert np.nanmax(np.abs(g.values - 2e3 * xx - 1e-4 * yy)) < 1e-6


def test_mean_of_each_cell():
    g = gridded(np.array([0, 0, 1, 1.0]), np.array([0, 0, 0, 1.0]), np.array([1, 3, 5, 7.0]), 2, 2, "mean")
    assert g.values[0].tolist() == [2, 5] and np.isnan(g.values[1, 0]) and g.values[1, 1] == 7


def test_points_that_cannot_make_a_matrix():
    t = np.arange(10.0)
    for x, y, message in ((t, t, "line"), (t, t * 0, "line"), (t[:2], t[:2], "enough"), (t * np.nan, t, "enough")):
        with pytest.raises(FitTheSigmaError, match=message):
            gridded(x, y, x)
    with pytest.raises(FitTheSigmaError, match="out of range"):
        gridded(t, t * t, t, 1_000_000, 1_000_000)


def test_profile_in_any_direction():
    g = surface(lambda x, y: 3 * x + y)
    for width in (1, 4):
        x, y, z = line_profile(g, (-0.5, 3.0), (1.0, 4.5), width)
        assert z == pytest.approx(3 * x + y) and (x[0], y[-1]) == pytest.approx((-0.5, 4.5))
    x, y, z = line_profile(g, (-5, 3), (5, 3))  # beyond the border there is nothing
    assert np.isnan(z[0]) and np.isfinite(z[len(z) // 2])


def test_profile_messages():
    g = surface(lambda x, y: x)
    for ends, message in ((((0, 0), (0, 0)), "same place"), (((50, 50), (60, 50)), "outside"), (((0,), (1, 1)), "two points"),
                          (((0, np.nan), (1, 1)), "two points")):
        with pytest.raises(FitTheSigmaError, match=message):
            line_profile(g, *ends)


def test_commands_name_units_and_replace():
    sp = Session()
    rng = np.random.default_rng(3)
    x, y = rng.random(200), rng.random(200)
    sp.new_table("P", {"x (mm)": x, "y (mm)": y, "h (nm)": x + y})
    name = sp.to_matrix("P", "x", "y", "h", columns=20, rows=10)
    m = sp.project.by_name("matrices", name)
    assert m.values.shape == (10, 20) and (m.x_label, m.z_label) == ("x (mm)", "h (nm)")
    profile = sp.line_profile(name, (0.2, 0.2), (0.8, 0.6))
    t = sp.table(profile)
    assert t.columns == ["Distance", "x", "y", "h"] and t["Distance"][-1] == pytest.approx(np.hypot(0.6, 0.4))
    assert sp.line_profile(name, (0.2, 0.2), (0.4, 0.2), replace=profile) == profile
    assert len(sp.table(profile)) < 10 and len(sp.project.tables) == 2
    sp.undo()
    assert len(sp.table(profile)) > 10
    sp.matrix(name, y_label="t (s)")
    assert sp.table(sp.line_profile(name, (0.2, 0.2), (0.8, 0.6))).columns == ["x", "t", "h"]
