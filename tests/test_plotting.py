import math

import numpy as np
import pytest
from PySide6.QtGui import QImage, QPainter

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import (
    Annotation,
    Axis,
    Column,
    Fit,
    FitParameter,
    Graph,
    Matrix,
    Panel,
    Table,
    Trace,
    Uncertainty,
    frozen,
)
from fitthesigma.core.project import Project
from fitthesigma.plotting import markup
from fitthesigma.plotting.export import export, render
from fitthesigma.plotting.figure import Figure, size
from fitthesigma.plotting.source import Source
from fitthesigma.plotting.ticks import Scale, automatic_limits, make_scale, ticks
from fitthesigma.session import Session


@pytest.fixture
def project():
    p = Project()
    x = np.linspace(0, 10, 20)
    t = Table("T", [Column("x", frozen(x), "s"), Column("y", frozen(np.sin(x)), "V")])
    t.columns[1].uncertainty = Uncertainty("constant", 0.1)
    p.tables.append(t)
    p.matrices.append(Matrix("M", frozen(np.outer(np.arange(30.0), np.arange(40.0)))))
    p.fits.append(Fit("Line", {"key": "line"}, t.id, t.columns[0].id, t.columns[1].id,
                      parameters=[FitParameter("m", 0.1), FitParameter("q", 0)],
                      covariance=[[0.01, 0], [0, 0.01]], stats={"dof": 18, "residual_sd": 0.5}, data_range=[0, 10]))
    return p


def xy(project, **kw):
    t = project.tables[0]
    return Trace(table=t.id, x=t.columns[0].id, y=t.columns[1].id, **kw)


class TestTicks:
    @pytest.mark.parametrize("low,high,labels", [
        (0, 10, ["0", "2", "4", "6", "8", "10"]),
        (-1, 1, ["−1.0", "−0.5", "0.0", "0.5", "1.0"]),
        (0, 1, ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"]),
    ])
    def test_linear(self, low, high, labels):
        assert [t.label for t in ticks(Scale(low, high), 5)[0]] == labels

    def test_large_and_small_values_share_a_power(self):
        major, _, power = ticks(Scale(0, 3e-7), 4)
        assert power == -7 and [t.label for t in major] == ["0", "1", "2", "3"]
        assert ticks(Scale(0, 2.5e6), 5)[2] == 6

    @pytest.mark.parametrize("span", [1e-12, 1e-3, 1.0, 7.3, 1e9])
    @pytest.mark.parametrize("offset", [0.0, 5.0, -100.0])
    def test_labels_always_differ_and_match_positions(self, span, offset):
        if offset and span < 1e-6:
            return
        major, _, power = ticks(Scale(offset, offset + span), 6)
        assert len({t.label for t in major}) == len(major) >= 2
        for t in major:
            assert float(t.label.replace("−", "-")) * 10.0**power == pytest.approx(t.value, abs=span * 1e-6)

    def test_log(self):
        major, minor, _ = ticks(Scale(0.5, 2000, log=True), 6)
        assert [t.value for t in major] == [1, 10, 100, 1000]
        assert 20 in minor and 10 not in minor
        assert len(ticks(Scale(1, 1e30, log=True), 5)[0]) <= 8
        assert len(ticks(Scale(3.1, 3.4, log=True), 5)[0]) >= 2

    def test_scale_round_trip(self):
        for s in (Scale(1, 5), Scale(1, 500, log=True), Scale(2, 9, reversed=True)):
            assert float(s.value(s.fraction(3.0))) == pytest.approx(3)
        assert math.isnan(Scale(1, 10, log=True).fraction(-1))

    def test_limits(self):
        assert automatic_limits(5, 5, False) == (4.5, 5.5)
        assert automatic_limits(None, None, True) == (1, 10)
        s = make_scale(Axis(min=9, max=1), 0, 1)
        assert (s.low, s.high, s.reversed) == (1, 9, True)
        assert make_scale(Axis(scale="log", min=-1), 1, 100).low > 0


class TestMarkup:
    @pytest.mark.parametrize("text,runs", [
        ("x^2", [("x", 0), ("2", 1)]),
        ("V_{max} (V)", [("V", 0), ("max", -1), (" (V)", 0)]),
        (r"\alpha t", [("α t", 0)]),
        (r"10^{-3}", [("10", 0), ("-3", 1)]),
        (r"a\_b", [("a_b", 0)]),
        (r"\unknown", [(r"\unknown", 0)]),
        ("x_", [("x_", 0)]),
        ("^{", [("^{", 0)]),
        ("2 * 3 * 4", [("2 * 3 * 4", 0)]),
        (r"e^{-x/\tau}", [("e", 0), ("-x/τ", 1)]),
    ])
    def test_parse(self, text, runs):
        assert [(r.text, r.level) for r in markup.parse(text)] == runs

    def test_column_names(self):
        assert markup.plain(markup.escape("my_data_file")) == "my_data_file"
        assert markup.parse(markup.escape("V_in"))[1] == markup.Run("in", -1)
        assert markup.plain(markup.escape("theta")) == "θ"
        assert markup.plain(markup.escape(r"a^b\c{d}")) == r"a^b\c{d}"


class TestFigure:
    def ink(self, image):
        """Share of pixels that are not paper."""
        a = np.frombuffer(bytes(image.constBits()), np.uint8).reshape(image.height(), image.bytesPerLine())
        return float(np.mean(a[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[..., :3].min(2) < 250))

    @pytest.mark.parametrize("options", [
        {}, {"line": "dash", "marker": "none"}, {"shape": "step", "line": "solid"}, {"shape": "bars"},
        {"shape": "stems"}, {"fill": True, "line": "solid"}, {"marker": "star", "marker_open": True},
        {"marker": "cross"}, {"axis": "right"},
    ])
    @pytest.mark.parametrize("scale", ["linear", "log"])
    def test_every_style_draws(self, project, options, scale):
        g = Graph("G", [Panel(traces=[xy(project, **options)], left=Axis(scale=scale), right=Axis(scale=scale))])
        with_trace = self.ink(render(g, Source(project), 60))
        g.panels[0].traces[0].visible = False
        g.panels[0].traces.append(Trace(kind="function", expression="nan*x", axis=options.get("axis", "left")))
        assert with_trace > 0.01

    def test_fits_residuals_functions_images(self, project):
        g = Graph("G", [
            Panel(traces=[xy(project), Trace(kind="fit", fit=project.fits[0].id, band="prediction")],
                  annotations=[Annotation("m = 1", arrow=True, arrow_x=5, arrow_y=0)]),
            Panel(row=1, traces=[Trace(kind="residuals", fit=project.fits[0].id)]),
            Panel(column=1, traces=[Trace(kind="image", matrix=project.matrices[0].id, contours=4)]),
            Panel(row=1, column=1, traces=[Trace(kind="function", expression="sin(x)/x")]),
        ], rows=2, columns=2, share_x=True)
        for dark in (False, True):
            assert self.ink(render(g, Source(project), 60, dark=dark)) > 0.05

    def test_missing_data_do_not_break_the_page(self, project):
        g = Graph("G", [Panel(traces=[Trace(table="gone", y="gone"), Trace(kind="fit", fit="gone"),
                                      Trace(kind="image", matrix="gone"), Trace(kind="function", expression="1/")])])
        render(g, Source(project), 60)
        project.tables[0].columns[1].values = frozen(np.full(20, np.nan))
        render(Graph("G", [Panel(traces=[xy(project)])]), Source(project), 60)
        project.tables[0].columns[1].values = frozen(np.full(20, 3.0))
        render(Graph("G", [Panel(traces=[xy(project)])]), Source(project), 60)
        render(Graph("G", [], width=5, height=5), Source(project), 60)

    def test_thinning_keeps_spikes(self, project):
        f = Figure(Graph("G"), Source(project))
        f.pixel = 1.0
        x = np.linspace(0, 100, 100_000)
        y = np.zeros_like(x)
        y[54_321] = 7
        tx, ty = f._thin(x, y, True)
        assert len(tx) < 1000 and ty.max() == 7

    def test_geometry_round_trip(self, project):
        from PySide6.QtCore import QPointF

        f = Figure(Graph("G", [Panel(traces=[xy(project)])]), Source(project))
        (g,) = f.layout()
        x, y = g.to_unit(3.0, 0.5)
        assert g.to_data(QPointF(float(x), float(y))) == pytest.approx((3.0, 0.5))

    def test_shared_axis_uses_all_panels(self, project):
        t = project.tables[0]
        t.columns.append(Column("x2", frozen(np.linspace(0, 50, 20))))
        g = Graph("G", [Panel(traces=[xy(project)]),
                        Panel(row=1, traces=[Trace(table=t.id, x=t.columns[2].id, y=t.columns[1].id)])],
                  rows=2, share_x=True)
        a, b = Figure(g, Source(project)).layout()
        assert a.x.high == b.x.high > 50 and a.plot.left() == b.plot.left()


class TestExport:
    def test_all_formats(self, project, tmp_path):
        g = Graph("G", [Panel(traces=[xy(project)])], width=100, height=80)
        for ext, magic in {"pdf": b"%PDF", "svg": b"<?xml", "png": b"\x89PNG", "tiff": b"II", "jpg": b"\xff\xd8"}.items():
            path = export(g, Source(project), tmp_path / f"a.{ext}", 100)
            assert path.read_bytes().startswith(magic)
        assert 'width="100mm"' in (tmp_path / "a.svg").read_text("utf-8")

    def test_bitmap_size_follows_resolution(self, project):
        image = render(Graph("G", width=25.4, height=50.8), Source(project), 300)
        assert (image.width(), image.height()) == (300, 600)

    def test_problems_are_explained(self, project, tmp_path):
        with pytest.raises(FitTheSigmaError):
            export(Graph("G"), Source(project), tmp_path / "a.doc")
        with pytest.raises(FitTheSigmaError):
            export(Graph("G"), Source(project), tmp_path / "missing" / "a.pdf")
        with pytest.raises(FitTheSigmaError):
            render(Graph("G"), Source(project), 100_000)


def test_plain_text_keeps_powers_readable():
    assert markup.plain("A e^{-x/\\tau}") == "A e^(-x/τ)"
    assert markup.plain("m/s^{-2} T^2 x_0 e^x") == "m/s⁻² T² x0 e^x"


def test_automatic_label_for_several_curves():
    sp = Session()
    sp.new_table("T", {"t (s)": [1, 2], "V 300 K (V)": [1, 2], "V 350 K (V)": [2, 3], "I (A)": [1, 1], "U (V)": [1, 1]})
    names = [c.id for c in sp.project.tables[0].columns]
    from fitthesigma.core.model import Trace

    def label(*columns):
        return sp.source.axis_label([Trace(table=sp.project.tables[0].id, x=names[0], y=names[i]) for i in columns], "y")

    assert label(1) == "V 300 K (V)"
    assert label(1, 2) == "V (V)"
    assert label(1, 4) == "V 300 K, U (V)"
    assert label(3, 4) == "I (A), U (V)"
    assert sp.source.axis_label([Trace(table=sp.project.tables[0].id, x=names[0], y=names[1])], "x") == "t (s)"


def test_every_bar_is_drawn_however_many():
    session = Session()
    x = np.arange(100_000.0)
    session.new_table("T", {"x": x, "y": 1 + x / 1e5})
    for shape in ("bars", "stems"):
        graph = session.plot("T", "x", "y", shape)
        image = render(session.project.by_name("graphs", graph), session.source, 72)
        row = int(image.height() * 0.7)
        filled = [image.pixelColor(c, row).blue() > image.pixelColor(c, row).red() + 40 for c in range(image.width())]
        assert sum(filled) > 0.7 * image.width(), shape


def test_only_what_changed_is_calculated_again():
    session = Session()
    session.new_table("T", {"x": [1.0, 2, 3], "y": [1.0, 4, 9]})
    session.column("T", "y", uncertainty=0.1)
    session.add_column("T", "z", formula="2*y")
    graph = session.plot("T", "x", "z")
    trace = session.project.graphs[0].panels[0].traces[0]
    before = session.source.series(trace)
    session.style(graph, 0, color="c3")
    assert session.source.series(session.project.graphs[0].panels[0].traces[0]) is before
    session.column("T", "y", uncertainty=0.2)
    assert session.source.series(trace).sy == pytest.approx([0.4] * 3)
    session.set_cells("T", 0, 1, [["5"]])
    assert session.source.series(trace).y == pytest.approx([10, 8, 18])
    session.undo()
    assert session.source.series(session.project.graphs[0].panels[0].traces[0]).y == pytest.approx([2, 8, 18])
    session.style(graph, 0, offset=1)
    assert session.source.series(session.project.graphs[0].panels[0].traces[0]).y == pytest.approx([3, 9, 19])
    session.exclude("T", [0])
    assert session.source.series(trace).excluded.tolist() == [True, False, False]


def test_residuals_disappear_when_x_becomes_text(tmp_path):
    session = Session()
    session.new_table("T", {"x": [1.0, 2, 3], "y": [1.0, 2, 3.5]})
    graph = session.plot("T", "x", "y")
    session.fit("T", "x", "y", graph=graph, residuals=True)
    session.set_column("T", "x", ["a", "b", "c"])
    assert session.export(graph, tmp_path / "a.png").exists()


class TestNames:
    """Text along x, bars side by side and box plots."""

    @pytest.fixture
    def sp(self):
        sp = Session()
        sp.new_table("S", {"who": ["a_1", "b", "", "a_1", "c*"], "v": [1.0, 2, 3, 4, 5], "w": [5.0, 4, 3, 2, 1]})
        return sp

    @staticmethod
    def geometry(sp, graph):
        return Figure(sp.project.by_name("graphs", graph), sp.source).layout()[0]

    def test_text_becomes_positions(self, sp):
        g = sp.plot("S", "who", "v")
        s = sp.source.series(sp.project.graphs[0].panels[0].traces[0])
        assert s.x[[0, 1, 3, 4]].tolist() == [0, 1, 0, 2] and np.isnan(s.x[2])
        scale = self.geometry(sp, g).x
        assert (scale.kind, scale.low, scale.high) == ("name", -0.5, 2.5)
        assert [markup.plain(t.label) for t in ticks(scale, 10)[0]] == ["a_1", "b", "c*"]

    def test_bars_stand_side_by_side(self, sp):
        sp.plot("S", "who", ["v", "w"], "bars")
        a, b = (sp.source.series(t) for t in sp.project.graphs[0].panels[0].traces)
        assert a.x[1] + a.width / 2 == pytest.approx(b.x[1] - b.width / 2) and a.x[1] + b.x[1] == pytest.approx(2)
        sp.style(sp.project.graphs[0].name, 1, visible=False)
        assert sp.source.series(sp.project.graphs[0].panels[0].traces[0]).x[1] == 1

    def test_names_of_several_tables_share_the_axis(self, sp):
        sp.new_table("T", {"who": ["c*", "new"], "v": [1.0, 2]})
        g = sp.plot("S", "who", "v")
        sp.plot("T", "who", "v", graph=g)
        assert self.geometry(sp, g).x.names == ("a\\_1", "b", "c\\*", "new")
        assert sp.source.series(sp.project.graphs[0].panels[0].traces[1]).x.tolist() == [2, 3]

    def test_changing_a_name_moves_the_points(self, sp):
        g = sp.plot("S", "who", "v")
        sp.set_cells("S", 0, 0, [["z"]])
        assert self.geometry(sp, g).x.names == ("z", "b", "a\\_1", "c\\*")
        assert sp.source.series(sp.project.graphs[0].panels[0].traces[0]).x[3] == 2

    def test_box_summary(self):
        sp = Session()
        sp.new_table("B", {"a": [1.0, 2, 3, 4, 100], "b": [5.0, np.nan, 5, 5, 5]})
        g = sp.plot("B", None, ["a", "b"], "box")
        a, b = (sp.source.boxes(t)[0] for t in sp.project.graphs[0].panels[0].traces)
        assert (a.x, a.low, a.q1, a.median, a.q3, a.high, a.outliers.tolist()) == (0, 1, 2, 3, 4, 4, [100])
        assert (b.x, b.count, b.low, b.high) == (1, 4, 5, 5)
        assert self.geometry(sp, g).x.names == ("a", "b")
        sp.exclude("B", [4])
        assert sp.source.boxes(sp.project.graphs[0].panels[0].traces[0])[0].outliers.size == 0

    def test_boxes_in_groups(self, sp):
        sp.new_table("N", {"T": [10.0, 10, 20, 20], "v": [1.0, 3, 5, 7]})
        sp.plot("S", "who", "v", "box")
        sp.plot("N", "T", "v", "box")
        first, second = (sp.source.boxes(g.panels[0].traces[0]) for g in sp.project.graphs)
        assert [(b.x, b.count) for b in first] == [(0, 2), (1, 1), (2, 1)]
        assert [(b.x, b.median) for b in second] == [(10, 2), (20, 6)]

    @pytest.mark.parametrize("scale", ["linear", "log"])
    @pytest.mark.parametrize("style", ["points", "both", "bars", "step", "stems", "box"])
    def test_every_style_is_drawn(self, sp, style, scale):
        for x in ("who", None):
            g = sp.plot("S", x, ["v", "w"], style)
            sp.axis(g, "left", scale=scale)
            sp.axis(g, "x", scale=scale)
            graph = sp.project.by_name("graphs", g)
            blank = render(Graph("empty"), sp.source, 60)
            assert render(graph, sp.source, 60) != blank

    @pytest.mark.parametrize("count", [1, 7, 40, 3000])
    def test_labels_never_run_into_each_other(self, count):
        sp = Session()
        sp.new_table("L", {"n": [f"a rather long name {i}" for i in range(count)], "v": np.arange(float(count))})
        graph = sp.project.by_name("graphs", sp.plot("L", "n", "v", "bars"))
        figure = Figure(graph, sp.source)
        g = figure.layout()[0]
        axes = figure._axes[g.panel.id]
        at = [float(g.x.fraction(t.value)) * g.plot.width() for t in axes.ticks["x"][0]]
        block = figure._text(axes.ticks["x"][0][0].label)
        assert len(at) == min(count, len(at)) > 0
        assert all(b - a >= (block.height if axes.slanted else block.width) for a, b in zip(at, at[1:]))
        assert g.plot.height() > 0.4 * graph.height * 72 / 25.4 * 20

    def test_text_cannot_be_y_and_missing_columns_draw_nothing(self, sp):
        with pytest.raises(FitTheSigmaError, match="contains text"):
            sp.plot("S", "v", "who")
        g = sp.plot("S", "who", ["v", "w"], "box")
        sp.delete_columns("S", ["who"])
        render(sp.project.by_name("graphs", g), sp.source, 60)


# surfaces


def surface(**settings):
    sp = Session()
    x, y = np.linspace(-3, 3, 25), np.linspace(-2, 2, 21)
    z = np.exp(-(x - 1) ** 2 - y[:, None] ** 2)  # one hill, at (1, 0)
    m = sp.new_matrix("Hill", z, x[0], x[1] - x[0], y[0], y[1] - y[0])
    g = sp.plot_matrix(m, surface=True)
    sp.style(g, 0, **settings)
    return sp, sp.project.graphs[0]


def drawn(sp, graph, dark=False):
    w, h = size(graph)
    image = QImage(600, int(600 * h / w), QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    painter.scale(600 / w, 600 / w)
    geometry = Figure(graph, sp.source, dark).paint(painter, w / 600)
    painter.end()
    return image, geometry


def test_a_surface_fits_in_its_panel_however_it_is_turned():
    sp, graph = surface()
    box = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    for azimuth in range(-180, 181, 45):
        for elevation in (0, 20, 60, 90):
            sp.view(graph.name, 0, turn=(azimuth, elevation))
            _, (g,) = drawn(sp, graph)
            page = g.view.project(box)
            assert (page[:, 0] >= g.plot.left()).all() and (page[:, 0] <= g.plot.right()).all()
            assert (page[:, 1] >= g.plot.top()).all() and (page[:, 1] <= g.plot.bottom()).all()


def test_the_pointer_reads_the_summit_of_a_surface():
    sp, graph = surface()
    _, (g,) = drawn(sp, graph)
    top = [float(g.x.fraction(1.0)), float(g.left.fraction(0.0)), 1.0]
    assert g.view.nearest(g.view.point(*top), 50) == pytest.approx((1, 0, 1), abs=1e-9)
    assert g.view.nearest(g.plot.topLeft(), 50) is None
    assert (g.x.low, g.x.high) == pytest.approx((-3, 3)), "the corners are the values, without half a cell around"


def test_the_hill_hides_what_is_behind_it():
    """The same hill seen from both sides: its colour at the summit never gets covered by the plain."""
    from fitthesigma.plotting.colors import colormap

    for azimuth in (-60, 30, 120, -150):
        sp, graph = surface(line="none")
        sp.view(graph.name, 0, turn=(azimuth, 25))
        image, (g,) = drawn(sp, graph)
        summit = g.view.point(float(g.x.fraction(1.0)), float(g.left.fraction(0.0)), 0.97)
        scale = 600 / size(graph)[0]
        found = image.pixelColor(int(summit.x() * scale), int(summit.y() * scale))
        top = np.array(colormap("viridis")[-1], int)
        assert np.abs(np.array([found.red(), found.green(), found.blue()]) - top).max() < 40, azimuth


def test_surfaces_with_holes_limits_logarithms_and_every_format(tmp_path):
    sp = Session()
    z = np.random.default_rng(0).lognormal(size=(200, 7))
    z[50:80, 2:4] = np.nan
    z[0, 0] = -1
    m = sp.new_matrix("Rough", z, 0, 1, 0, -0.1)
    g = sp.plot_matrix(m, surface=True, contours=3)
    sp.axis(g, "x", min=1, max=4, reversed=True)
    sp.style(g, 0, z_log=True, z_max=2)
    sp.annotate(g, "Here", 2, -10, coords="data")
    sp.layout(g, 2, 1)
    sp.graph(g, share_x=True)
    for suffix in ("pdf", "svg", "png"):
        assert sp.export(g, tmp_path / f"s.{suffix}").stat().st_size > 2000
    for name, values in (("Line", np.ones((1, 5))), ("Empty", np.full((3, 3), np.nan)), ("Flat", np.ones((3, 3)))):
        sp.export(sp.plot_matrix(sp.new_matrix(name, values), surface=True), tmp_path / f"{name}.png")


def test_residuals_of_a_fit_without_its_parameters_are_not_drawn(tmp_path):
    sp = Session()
    sp.new_table("D", {"x": [1.0, 2, 3], "y": [1.0, 2, 4]})
    g = sp.plot("D", "x", "y")
    sp.fit("D", "x", "y", "line", graph=g, residuals=True)
    sp.project.fits[0].parameters = []
    sp.project.notify()
    assert sp.export(g, tmp_path / "r.png").exists()
