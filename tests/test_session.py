import os
import subprocess
import sys

import numpy as np
import pytest

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import to_dict
from fitthesigma.session import Session


@pytest.fixture
def sp():
    s = Session()
    x = np.linspace(0, 10, 50)
    y = 2 * x + 1 + np.random.default_rng(0).normal(0, 0.1, 50)
    s.new_table("Data", {"t (s)": x, "V (V)": y})
    s.column("Data", "V", uncertainty=0.1)
    return s


def shape(session):
    """Project contents without random ids."""
    ids = {}

    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return [None if isinstance(x, float) and np.isnan(x) else x for x in v.tolist()]
        if isinstance(v, str) and len(v) == 12 and all(c in "0123456789abcdef" for c in v):
            return ids.setdefault(v, len(ids))
        return v
    return clean([to_dict(i) for i in session.project.items()])


def test_history_is_a_script_that_repeats_the_session():
    a = Session()
    a.new_table("Data", {"t (s)": [0, 1, 2, 3], "V (V)": [1.0, 3.1, 4.9, 7.2]})
    a.add_column("Data", "P", formula="V^2", unit="V²")
    a.column("Data", column="V", uncertainty="5%", name="U")
    a.set_cells("Data", 4, 0, [["4", "9,1"]])
    a.exclude("Data", [1])
    g = a.plot("Data", "t", ["U", "P"], style="both")
    a.fit("Data", "t", "U", "line", graph=g, residuals=True, band="confidence", start={"m": 1})
    a.fit("Data", "t", "P", "poly", degree=2, hold={"a0": 1})
    a.axis(g, "left", scale="log", label="U")
    a.style(g, 0, color="#112233")
    a.annotate(g, "hello", 0.1, 0.2)
    a.analyze("derivative", "Data", "t", "U", plot=True)
    a.sort("Data", "t", descending=True)
    a.rename("Data", "Run 1")
    b = Session()
    exec("\n".join(a.history), {"sp": b, "np": np})
    assert shape(a) == shape(b)


def test_every_step_can_be_undone(sp):
    before = shape(sp)
    g = sp.plot("Data", "t", "V")
    sp.fit("Data", "t", "V", graph=g)
    sp.undo()
    sp.undo()
    assert shape(sp) == before


def test_failed_commands_leave_no_trace(sp):
    before, history = shape(sp), list(sp.history)
    for action in (lambda: sp.plot("Data", "t", "nope"), lambda: sp.fit("Data", "t", "V", "gauss", hold={"q": 1}),
                   lambda: sp.column("Data", "V", formula="1 +"), lambda: sp.style("nope"),
                   lambda: sp.column("Data", "V", color="red"), lambda: sp.rename("Data", " ")):
        with pytest.raises(FitTheSigmaError):
            action()
    assert shape(sp) == before and sp.history == history


def test_fit_results_units_and_refit(sp):
    g = sp.plot("Data", "t", "V")
    f = sp.fit("Data", "t", "V", name="F", graph=g, residuals=True)
    assert f["m"] == pytest.approx(2, abs=0.05) and f.stats["p_value"] > 0.001
    assert [p.unit for p in sp.project.fits[0].parameters] == ["V/s", "V"]
    assert f(0) == pytest.approx(f["q"])
    sp.fit("Data", "t", "V", "poly", name="F", graph=g, residuals=True, degree=2)
    assert len(sp.project.fits) == 1
    assert len(sp.project.graphs[0].panels) == 2 and len(sp.project.graphs[0].panels[0].traces) == 2


def test_fit_becomes_outdated_when_data_change(sp):
    sp.fit("Data", "t", "V")
    fit = sp.project.fits[0]
    assert not sp.outdated(fit)
    sp.column("Data", "V", unit="mV")
    assert not sp.outdated(sp.project.fits[0])
    sp.exclude("Data", [3])
    assert sp.outdated(sp.project.fits[0])


def test_excluded_rows_and_range_are_respected(sp):
    sp.exclude("Data", [0, 1])
    assert sp.fit("Data", "t", "V", x_max=5).stats["points"] == 23


def test_deleting_a_table_cleans_graphs_and_fits(sp):
    g = sp.plot("Data", "t", "V")
    sp.fit("Data", "t", "V", graph=g)
    sp.delete("Data")
    assert not sp.project.fits and not sp.project.graphs[0].panels[0].traces


def test_cells(sp):
    sp.set_cells("Data", 60, 2, [["a", "1"], ["b"]])
    t = sp.project.tables[0]
    assert t.rows == 62 and t.columns[2].is_text and not t.columns[3].is_text
    with pytest.raises(FitTheSigmaError, match="not a number"):
        sp.set_cells("Data", 0, 0, [["abc"]])
    sp.add_column("Data", "f", formula="t*2")
    with pytest.raises(FitTheSigmaError, match="formula"):
        sp.set_cells("Data", 0, 4, [["1"]])


def test_rows_and_exclusions_move_together(sp):
    sp.exclude("Data", [5, 10])
    sp.delete_rows("Data", [0, 7])
    assert sp.project.tables[0].excluded == [4, 8]
    sp.insert_rows("Data", 5, 2)
    assert sp.project.tables[0].excluded == [4, 10] and sp.project.tables[0].rows == 50
    marked = sp.table("Data")["t"][4]
    sp.sort("Data", "t", descending=True)
    values = sp.table("Data")["t"][sp.project.tables[0].excluded]
    assert marked in values
    assert np.isnan(sp.table("Data")["t"][-1])


def test_layout_and_panels(sp):
    g = sp.plot("Data", "t", "V")
    sp.layout(g, 2, 2)
    assert len(sp.project.graphs[0].panels) == 4 and sp.project.graphs[0].panels[0].traces
    sp.plot("Data", "t", "V", graph=g, panel=3)
    with pytest.raises(FitTheSigmaError):
        sp.layout(g, 1, 1)
    sp.layout(g, 1, 2)
    assert [len(p.traces) for p in sp.project.graphs[0].panels] == [1, 1]


def test_script_view_of_tables(sp):
    t = sp.table("Data")
    t["W"] = t["V"] * 2
    assert t.columns == ["t", "V", "W"] and len(t) == 50
    t["V"][0] = 99  # a copy: the project is not touched
    assert t["V"][0] != 99
    source = np.zeros(50)
    t["Z"] = source
    source[0] = 5
    assert t["Z"][0] == 0


def test_analysis_creates_tables_and_plots(sp):
    out = sp.analyze("histogram", "Data", None, "V", plot=True, bins=7)
    table = sp.project.by_name("tables", out.table)
    assert table.rows == 7 and table.sigma(table.columns[1]) is not None
    assert sp.project.by_name("graphs", out.graph)
    assert sp.analyze("describe", "Data", "t", "V").numbers["Points"] == 50


def test_matrix_profile_and_plot(sp):
    sp.new_matrix("M", np.outer([1, 2, 3], [1, 10]))
    sp.plot_matrix("M", contours=3)
    assert sp.table(sp.profile("M", "x", at=2))["z"].tolist() == [3, 30]
    assert sp.table(sp.profile("M", "y"))["z"].tolist() == [5.5, 11, 16.5]


def test_export_without_an_application(tmp_path):
    """Using the package from a plain Python script must not crash."""

    code = ("from fitthesigma.session import Session; s = Session(); s.new_table('T', {'x': [1, 2], 'y': [1, 2]});"
            f"s.export(s.plot('T', 'x', 'y'), {str(tmp_path / 'a.pdf')!r})")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60,
                   env={**os.environ, "PYTHONPATH": "src"})
    assert (tmp_path / "a.pdf").stat().st_size > 1000


def test_save_open_export(sp, tmp_path):
    g = sp.plot("Data", "t", "V")
    sp.fit("Data", "t", "V", graph=g)
    before = shape(sp)
    sp.save(tmp_path / "p.sigma")
    other = Session()
    other.open(tmp_path / "p.sigma")
    assert shape(other) == before and not other.outdated(other.project.fits[0])
    other.export(g, tmp_path / "f.pdf")
    other.export("Data", tmp_path / "d.csv")
    assert other.load(tmp_path / "d.csv") == ["d"]


def test_group_is_one_undo_step_and_fails_as_a_whole():
    sp = Session()
    sp.new_table("T", {"x": [1, 2, 3], "y": [1, 2, 3]})
    history = len(sp.history)
    with pytest.raises(FitTheSigmaError), sp.group("Both"):
        sp.plot("T", "x", "y")
        sp.fit("T", "x", "no such column", "line")
    assert sp.project.graphs == [] and len(sp.history) == history
    with sp.group("Both"):
        graph = sp.plot("T", "x", "y")
        sp.fit("T", "x", "y", "line", graph=graph)
    assert len(sp.history) == history + 2
    sp.undo()
    assert sp.project.graphs == [] and sp.project.fits == []


def test_history_with_arrays_and_gaps_can_be_run_again():
    sp = Session()
    sp.new_table("T", {"x": np.arange(3.0), "y": [1.0, np.nan, np.inf], "z": np.array([1, 2, 3])})
    again = Session()
    exec("\n".join(sp.history), {"sp": again, "np": np})
    a, b = sp.project.tables[0], again.project.tables[0]
    assert all(np.array_equal(p.values, q.values, equal_nan=True) for p, q in zip(a.columns, b.columns, strict=True))


def cooling() -> Session:
    sp = Session()
    t = np.linspace(0, 5, 30)
    sp.new_table("T", {"t (s)": t} | {f"V {k} K (V)": k / 100 * np.exp(-t / 2) + 0.001 * np.sin(40 * t) for k in (300, 350, 400)})
    return sp


def test_fit_many_with_summary_and_graph():
    sp = cooling()
    names = [c for c in sp.table("T").columns if c != "t"]
    graph = sp.plot("T", "t", names)
    fits = sp.fit_many("T", "t", names, "A*exp(-t/tau)".replace("t/", "x/"), shared=["tau"], graph=graph, summary=True)
    assert [round(f["A"], 2) for f in fits] == [3.0, 3.5, 4.0] and len({f["tau"] for f in fits}) == 1
    p = sp.project.graphs[0].panels[0]
    assert [t.color for t in p.traces[3:]] == [t.color for t in p.traces[:3]]
    summary = sp.project.tables[1]
    assert list(summary.column("Number").values) == [300, 350, 400]
    assert summary.sigma(summary.column("A")) == pytest.approx([f.errors["A"] for f in fits])
    ids = [c.id for c in summary.columns]
    sp.fit_many("T", "t", names, "A*exp(-x/tau)", summary=True)
    assert len(sp.project.fits) == 3 and len(sp.project.tables) == 2, "repeating updates"
    assert [c.id for c in sp.project.tables[1].columns] == ids


def test_fit_many_names_the_curve_that_failed():
    sp = Session()
    sp.new_table("T", {"x": [1, 2, 3], "a": [1, 2, 3], "b": [np.nan] * 3})
    with pytest.raises(FitTheSigmaError, match='The fit of "b" failed'):
        sp.fit_many("T", "x", ["a", "b"])
    assert sp.project.fits == []


def test_assigning_a_column_understands_the_unit():
    sp = Session()
    sp.new_table("Run", {"V (V)": [1.0, 2.0]})
    t = sp.table("Run")
    for factor in (2, 3):  # the second time it replaces the values
        t["V2 (mV)"] = factor * t["V"]
    t["V (mV)"] = 1000 * t["V"]  # not the same column as V in volts
    columns = [(c.name, c.unit) for c in sp.project.tables[0].columns]
    assert columns == [("V", "V"), ("V2", "mV"), ("V (mV)", "")]
    assert list(t["V2"]) == [3, 6] and list(t["V"]) == [1, 2]


def stacked():
    sp = Session()
    x = np.linspace(0, 10, 50)
    sp.new_table("S", {"x": x, **{f"y{i}": 1 + i * 0.1 + np.exp(-((x - 5) ** 2)) for i in range(3)}})
    sp.column("S", "y1", uncertainty=0.1)
    return sp, sp.plot("S", "x", ["y0", "y1", "y2"], "line")


def test_stacked_curves_do_not_cross():
    sp, graph = stacked()
    sp.fit("S", "x", "y1", "gauss", graph=graph)
    before = sp.table("S")["y1"]
    step = sp.stack(graph)
    traces = sp.project.graphs[0].panels[0].traces
    a, b, c = (sp.source.series(t).y for t in traces[:3])
    assert (b > a).all() and (c > b).all()
    assert [t.offset for t in traces] == [0, step, 2 * step, step]  # the fit follows its curve
    x = np.array([5.0])
    assert sp.source.curve(traces[3], x)[0][0] == pytest.approx(2.1 + step, abs=1e-3)
    assert (sp.table("S")["y1"] == before).all()
    sp.stack(graph, 0)
    assert all(t.offset == 0 for t in sp.project.graphs[0].panels[0].traces)


def test_stacking_multiplies_on_a_logarithmic_axis():
    sp, graph = stacked()
    sp.axis(graph, "left", scale="log")
    step = sp.stack(graph)
    traces = sp.project.graphs[0].panels[0].traces
    assert [t.factor for t in traces] == pytest.approx([1, step, step**2]) and step > 1
    s = sp.source.series(traces[1])
    assert s.sy[0] == pytest.approx(0.1 * step)
    with pytest.raises(FitTheSigmaError):
        sp.style(graph, 0, factor=0)


def test_changing_x_hides_the_old_fits(sp):
    sp.add_column("Data", "t2", formula="t^2")
    g = sp.plot("Data", "t", "V")
    sp.fit("Data", "t", "V", "line", graph=g, residuals=True)
    sp.view(g, 0, x=(1, 2))
    sp.against(g, "Data", "t2")
    graph = sp.project.graphs[0]
    data, fit = graph.panels[0].traces
    assert data.x == sp.project.tables[0].column("t2").id
    assert not fit.visible and not graph.panels[1].traces[0].visible
    assert graph.panels[0].x.min is None
    sp.against(g, "Data", None)
    assert graph.panels[0].traces[0].x == ""
    sp.new_table("Other", {"a": [1]})
    with pytest.raises(FitTheSigmaError, match="no curve of table"):
        sp.against(g, "Other", "a")


def test_cursors_are_kept_with_the_graph(sp, tmp_path):
    g = sp.plot("Data", "t", "V")
    sp.plot_function("x^2", g)
    steps = len(sp.project._undo)
    sp.cursor(g, "B", 0, x=5.0)
    sp.cursor(g, "A", 1, x=2.5)
    assert len(sp.project._undo) == steps and sp.project.dirty
    a, b = sp.project.graphs[0].cursors
    assert (a.letter, a.row, a.x) == ("A", -1, 2.5)
    assert b.row >= 0 and abs(b.x - 5) < 0.11
    sp.save(tmp_path / "p.sigma")
    other = Session()
    other.open(tmp_path / "p.sigma")
    assert other.project.graphs[0].cursors == [a, b]
    sp.cursor(g, "A", None)
    assert [c.letter for c in sp.project.graphs[0].cursors] == ["B"]
    for letter, trace, x in (("C", 0, 1.0), ("A", 1, float("nan"))):
        with pytest.raises(FitTheSigmaError):
            sp.cursor(g, letter, trace, x)


def test_groups_from_a_column_or_from_several(sp):
    sp.new_table("Long", {"who": ["a", "a", "b", "b", "b", "", "a"], "n": [2, 2, 1, 1, 1, np.nan, 2], "v (m)": [1.0, 2, 4, 5, 6, 99, 50]})
    sp.exclude("Long", [6])
    sp.new_table("Wide", {"a (m)": [1.0, 2, np.nan], "b (m)": [4.0, 5, 6]})
    by_name, by_column = sp.analyze("anova", "Long", "who", "v"), sp.analyze("anova", "Wide", None, ["a", "b"])
    assert by_name.numbers == by_column.numbers and by_name.numbers["Points"] == 5
    table = sp.project.by_name("tables", by_name.table)
    assert list(table.column("Group").values) == ["b"] and table.column("Difference of the means").unit == "m"
    assert sp.analyze("anova", "Long", "n", "v").numbers["Groups"] == 2
    for arguments in (("Long", "who", ["v", "n"]), ("Long", None, ["who"]), ("Long", None, [])):
        with pytest.raises(FitTheSigmaError):
            sp.analyze("anova", *arguments)
    with pytest.raises(FitTheSigmaError, match="one column at a time"):
        sp.analyze("smooth", "Long", None, ["v", "n"])
