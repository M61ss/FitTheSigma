import math

import numpy as np
import pytest

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.expressions import ExpressionError, parse, propagate, rename_in_formula
from fitthesigma.core.model import Column, Graph, Panel, Table, Trace, Uncertainty
from fitthesigma.core.numbers import format_measure, parse_number
from fitthesigma.core.project import Project


def table(**columns):
    return Table("T", [Column(k, np.asarray(v, float)) for k, v in columns.items()])


class TestExpressions:
    def test_arithmetic_and_caret(self):
        assert parse("2*x^2 + 1").evaluate({"x": 3.0}) == 19

    def test_bracket_names(self):
        e = parse("[Period (s)]^2 / 4")
        assert e.names == ("Period (s)",)
        assert e.evaluate({"Period (s)": 4.0}) == 4

    def test_column_may_shadow_a_constant(self):
        assert parse("e + 1").evaluate({"e": 1.0}) == 2

    @pytest.mark.parametrize("bad", [
        "__import__('os')", "x.__class__", "(lambda: 1)()", "(c for c in x)", "open('a')", "x if x else 1",
        "'a'*9", "sin(x=1)", "x[0]", "f'{x}'", "__f_sin", "x := 1", "", "2 +", "exec(x)", "sin.__call__(1)",
    ])
    def test_rejects_everything_else(self, bad):
        with pytest.raises(ExpressionError):
            parse(bad)

    def test_builtins_are_unreachable(self):
        with pytest.raises(ExpressionError):
            parse("open").evaluate({})

    def test_huge_powers_do_not_hang(self):
        with pytest.raises(ExpressionError):
            parse("9**9**9**9").evaluate({})

    def test_log_is_refused_as_ambiguous(self):
        with pytest.raises(ExpressionError, match="ln"):
            parse("log(x)")

    def test_complex_result_is_nan(self):
        assert math.isnan(parse("(-8)^0.5").evaluate({}))

    def test_rename(self):
        assert rename_in_formula("x + sin(x) + xx + [x]", "x", "t") == "t + sin(t) + xx + t"
        assert rename_in_formula("a*2", "a", "Mass (g)") == "[Mass (g)]*2"
        assert rename_in_formula("[Mass (g)]*2", "Mass (g)", "m") == "m*2"


class TestPropagation:
    def test_product(self):
        e = parse("a*b")
        value, sigma, parts = propagate(e.evaluate, {"a": 3.0, "b": 4.0}, {"a": 0.1, "b": 0.2})
        assert value == 12
        assert sigma == pytest.approx(math.hypot(0.4, 0.6), rel=1e-6)
        assert float(parts["a"]) == pytest.approx(0.4, rel=1e-6)

    def test_zero_value_and_zero_sigma(self):
        e = parse("a + b")
        assert propagate(e.evaluate, {"a": 0.0, "b": 0.0}, {"a": 0.0, "b": 0.5})[1] == pytest.approx(0.5)

    def test_large_offset_small_sigma(self):
        e = parse("sin(a)")
        _, sigma, _ = propagate(e.evaluate, {"a": 1e6}, {"a": 1e-3})
        assert sigma == pytest.approx(abs(math.cos(1e6)) * 1e-3, rel=1e-5)


class TestTable:
    def test_formula_columns_follow_dependencies(self):
        t = table(x=[1, 2, 3])
        t.columns.insert(0, Column("c", formula="b + 1"))
        t.columns.append(Column("b", formula="2*x"))
        t.recalculate()
        assert t.column("c").values.tolist() == [3, 5, 7]

    def test_circular_formula_reports_error(self):
        t = table(x=[1.0])
        t.columns += [Column("a", formula="b"), Column("b", formula="a")]
        t.recalculate()
        assert t.column("a").error and t.column("b").error
        assert np.isnan(t.column("a").values).all()

    def test_automatic_uncertainty(self):
        t = table(x=[10, 20])
        t.column("x").uncertainty = Uncertainty("constant", 0.5)
        t.columns.append(Column("y", formula="x^2", uncertainty=Uncertainty("auto")))
        t.recalculate()
        assert t.sigma(t.column("y")) == pytest.approx([10, 20])

    def test_chained_formulas_keep_correlations(self):
        t = table(x=[5.0], y=[3.0])
        for name in "xy":
            t.column(name).uncertainty = Uncertainty("constant", 0.1)
        auto = lambda: Uncertainty("auto")  # noqa: E731
        t.columns += [Column("a", formula="x + y", uncertainty=auto()),
                      Column("b", formula="x - y", uncertainty=auto()),
                      Column("c", formula="a - b", uncertainty=auto())]
        t.recalculate()
        assert t.sigma(t.column("c")) == pytest.approx([0.2])  # c = 2y exactly

    def test_aggregate_formula_has_no_automatic_uncertainty(self):
        t = table(x=[1.0, 2.0])
        t.column("x").uncertainty = Uncertainty("constant", 0.1)
        t.columns.append(Column("y", formula="x - mean(x)", uncertainty=Uncertainty("auto")))
        t.recalculate()
        assert t.sigma(t.column("y")) is None

    def test_rename_updates_formulas(self):
        t = table(x=[1.0])
        t.columns.append(Column("y", formula="x*2"))
        t.rename_column(t.column("x"), "time")
        t.recalculate()
        assert t.column("y").values.tolist() == [2]
        with pytest.raises(FitTheSigmaError):
            t.rename_column(t.column("y"), "time")

    def test_short_columns_are_padded(self):
        t = table(x=[1, 2, 3], y=[1])
        t.recalculate()
        assert len(t.column("y").values) == 3 and np.isnan(t.column("y").values[2])


class TestNumbers:
    @pytest.mark.parametrize("text,value", [
        ("1.5", 1.5), ("1,5", 1.5), ("1.234,5", 1234.5), ("1,234.5", 1234.5), ("-3e-4", -3e-4),
        ("1,5e3", 1500), ("1.5×10^3", 1500), (" 7 ", 7), ("−2", -2), ("1.5D+02", 150), ("1,234,567", 1234567),
    ])
    def test_parse(self, text, value):
        assert parse_number(text) == pytest.approx(value)

    @pytest.mark.parametrize("text", ["", "abc", "1_000", "12a", "--1"])
    def test_not_numbers(self, text):
        assert parse_number(text) is None

    @pytest.mark.parametrize("value,sigma,expected", [
        (9.8123, 0.0321, "9.812 ± 0.032"),
        (9.8123, 0.0996, "9.81 ± 0.10"),
        (1234567.0, 1234.0, "(1.2346 ± 0.0012) × 10⁶"),
        (6.6261e-34, 1.2e-36, "(6.626 ± 0.012) × 10⁻³⁴"),
        (0.0, 0.5, "0.00 ± 0.50"),
        (100.0, 25.0, "100 ± 25"),
        (0.3, 12.0, "0 ± 12"),
    ])
    def test_measure(self, value, sigma, expected):
        assert format_measure(value, sigma) == expected

    def test_measure_with_unit(self):
        assert format_measure(9.81, 0.02, "m/s²") == "(9.810 ± 0.020) m/s²"


class TestProject:
    def make(self):
        p = Project()
        with p.edit("Add table"):
            p.tables.append(table(x=[1, 2, np.nan], y=[4, 5, 6]))
            p.tables[0].columns.append(Column("n", np.array(["a", "è", ""], dtype=object)))
            p.graphs.append(Graph("G", [Panel(traces=[Trace(table=p.tables[0].id)])]))
        return p

    def test_undo_and_redo(self):
        p = self.make()
        with p.edit("Change"):
            p.tables[0].column("x").values = np.array([9.0, 9.0, 9.0])
        p.undo()
        assert p.tables[0].column("x").values[0] == 1
        p.redo()
        assert p.tables[0].column("x").values[0] == 9

    def test_failed_edit_changes_nothing(self):
        p = self.make()
        with pytest.raises(ValueError), p.edit("Bad"):
            p.tables.clear()
            raise ValueError
        assert len(p.tables) == 1 and p.undo_label == "Add table"

    def test_snapshots_share_arrays(self):
        p = self.make()
        assert p.snapshot()["tables"][0]["columns"][0]["values"] is p.tables[0].columns[0].values

    def test_save_and_load(self, tmp_path):
        p = self.make()
        path = p.save(tmp_path / "lab")
        assert path.suffix == ".sigma" and not p.dirty
        q = Project()
        q.load(path)
        assert q.tables[0].column("x").values[:2].tolist() == [1, 2]
        assert q.tables[0].column("n").values.tolist() == ["a", "è", ""]
        assert q.graphs[0].panels[0].traces[0].table == p.tables[0].id
        assert [f.name for f in tmp_path.iterdir()] == ["lab.sigma"]

    def test_bad_files_are_explained_and_leave_the_project_alone(self, tmp_path):
        p = self.make()
        bad = tmp_path / "bad.sigma"
        bad.write_bytes(b"nonsense")
        for path in (bad, tmp_path / "missing.sigma"):
            with pytest.raises(FitTheSigmaError):
                p.load(path)
        assert len(p.tables) == 1
