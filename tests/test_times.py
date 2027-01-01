"""Columns of dates and durations, from the file to the axis."""

import datetime

import numpy as np
import pytest

from fitthesigma.core import times
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.plotting.figure import Figure
from fitthesigma.plotting.ticks import Scale, ticks
from fitthesigma.session import Session, _show

LOG = "Time;T (°C)\n" + "".join(f"2026-03-01 10:{m:02d}:00;{20 + 5 * np.exp(-m / 10):.4f}".replace(".", ",") + "\n" for m in range(0, 60, 2))


def read(cells):
    found = times.read_column(cells)
    return found and [times.write(v, found[0]) for v in found[1]]


@pytest.mark.parametrize("text, expected", [
    ("2026-03-01T10:05:07.25Z", "2026-03-01 10:05:07.25"), ("2026/3/1", "2026-03-01"), ("31.12.1969 23:59", "1969-12-31 23:59:00"),
    ("31/12/99", "1999-12-31"), ("1/13/2026 12:05 AM", "2026-01-13 00:05:00"), ("30:00:01,5", "30:00:01.5"), ("-0:01", "-0:01:00"),
])
def test_ways_to_write_time(text, expected):
    assert read([text]) == [expected]


@pytest.mark.parametrize("text", ["2026-13-01", "30/02/2026", "10:61", "1.5", "2026", "1-2", "25/12/2026 24:00", "v1.2"])
def test_not_times(text):
    assert read([text]) is None


def test_order_of_day_and_month():
    assert read(["03/04/2026", "13/04/2026"]) == ["2026-04-03", "2026-04-13"]
    assert read(["03/04/2026", "03/14/2026"]) == ["2026-03-04", "2026-03-14"]
    assert read(["03/04/2026", "03/05/2026", "03/06/2026"]) == ["2026-03-04", "2026-03-05", "2026-03-06"]  # consecutive days
    assert read(["03/04/2026"]) == ["2026-04-03"]
    assert read(["13/04/2026", "04/13/2026"]) is None


def test_clock_change_in_a_file_with_time_zones():
    assert read(["2026-03-29T01:59:00+01:00", "2026-03-29T03:00:00+02:00"]) == ["2026-03-29 01:59:00", "2026-03-29 02:00:00"]


@pytest.fixture
def sp(tmp_path):
    session = Session()
    (tmp_path / "log.csv").write_text(LOG, "utf-8")
    session.load(tmp_path / "log.csv")
    return session


def test_log_file_to_fit_and_axis(sp):
    time = sp.project.tables[0].columns[0]
    assert (time.name, time.display) == ("Time", "date")
    graph = sp.plot("log", "Time", "T")
    fit = sp.fit("log", "Time", "T", "exp_offset", graph=graph, residuals=True)
    assert fit["tau"] == pytest.approx(600, rel=1e-3)  # seconds from the first point
    assert fit(time.values[5]) == pytest.approx(sp.table("log")["T"][5], abs=1e-3)
    assert "2026-03-01 10:00:00" in repr(fit) and " s" in repr(fit)
    figure = Figure(sp.project.graphs[0], sp.source)
    x = figure.layout()[0].x
    assert x.kind == "date"
    assert ticks(x, 5)[0][0].label == "10:00\n2026-03-01"
    residuals = sp.source.series(next(t for p in sp.project.graphs[0].panels for t in p.traces if t.kind == "residuals"))
    assert np.abs(residuals.y).max() < 1e-3


def test_analysis_keeps_dates(sp):
    out = sp.analyze("smooth", "log", "Time", "T")
    column = sp.project.by_name("tables", out.table).columns[0]
    assert column.display == "date" and (column.values == sp.table("log")["Time"]).all()


@pytest.mark.parametrize("suffix", [".csv", ".xlsx", ".sigma"])
def test_round_trip(sp, tmp_path, suffix):
    sp.table("log")["Elapsed"] = np.arange(30) * np.timedelta64(1500, "ms")
    if suffix == ".sigma":
        path, again = sp.save(tmp_path / "p.sigma"), Session()
        again.open(path)
    else:
        path, again = sp.export("log", tmp_path / f"out{suffix}"), Session()
        again.load(path)
    before, after = sp.project.tables[0].columns, again.project.tables[0].columns
    assert [c.display for c in after] == [c.display for c in before] == ["date", "number", "time"]
    for a, b in zip(before, after):
        assert a.values == pytest.approx(b.values, abs=1e-6)


def test_dates_from_scripts_can_be_replayed():
    sp = Session()
    days = [datetime.datetime(2026, 1, d) for d in (1, 2, 3)]
    sp.new_table("D", {"day": days, "np": np.array(days, "datetime64[us]"), "y": [1, 2, 3]})
    assert [c.display for c in sp.project.tables[0].columns] == ["date", "date", "number"]
    sp.add_column("D", "gap", [datetime.timedelta(minutes=5)] * 3)
    assert sp.table("D")["gap"][0] == 300

    again = Session()
    again.new_table("D", eval(_show({"day": days, "gap": np.array([300, 1], "m8[s]")}), {"np": np}))
    assert (again.table("D")["day"] == sp.table("D")["day"]).all()
    with pytest.raises(FitTheSigmaError):
        sp.add_column("D", "mixed", [days[0], datetime.timedelta(1), days[1]])


def test_typing_dates():
    sp = Session()
    sp.new_table("D")
    sp.set_cells("D", 0, 0, [["31/12/2026 10:00"], ["2027-01-01"]])
    column = sp.project.tables[0].columns[0]
    assert column.display == "date"
    with pytest.raises(FitTheSigmaError, match="not a date"):
        sp.set_cells("D", 0, 0, [["12"]])
    sp.set_cells("D", 0, 0, [[""], [""]])
    sp.set_cells("D", 0, 0, [["12"]])
    column = sp.project.tables[0].columns[0]
    assert column.display == "number" and column.values[0] == 12


def test_text_column_shown_as_dates():
    sp = Session()
    sp.new_table("D", {"when": ["1/2/2026", "2/2/2026"], "other": ["a", "b"]})
    sp.column("D", "when", display="date")
    assert np.diff(sp.table("D")["when"])[0] == 86400
    with pytest.raises(FitTheSigmaError):
        sp.column("D", "other", display="date")


@pytest.mark.parametrize("kind", ["date", "time"])
def test_ticks_at_every_zoom(kind):
    start = times.parse_date("2026-01-30 09:13:20") if kind == "date" else 100.0
    for span in np.geomspace(0.02, 3e9, 150):
        major, minor, power = ticks(Scale(start, start + span, kind=kind), 5)
        assert 1 <= len(major) <= 9 and power == 0 and len(minor) < 80, span
        labels = [t.label for t in major]
        assert all(a != b for a, b in zip(labels, labels[1:])), (span, labels)  # 12:00 can come back the day after
        assert all(start <= v <= start + span for v in [t.value for t in major] + minor)


def test_dates_above_the_data_are_not_data(tmp_path):
    head = "Instrument;TC-08\nDate;2026-03-01\nStart;10:00:00\n\nTime;T (°C)\n"
    text = tmp_path / "logger.csv"
    text.write_text(head + "10:00:00;20,5\n10:00:10;20,7\n10:00:20;20,9\n", "utf-8")
    import openpyxl

    book = openpyxl.Workbook()
    for row in (["Date", datetime.datetime(2026, 3, 1)], ["Time", "T (°C)"], [datetime.time(10), 20.5], [datetime.time(10, 0, 10), 20.7],
                [datetime.time(10, 0, 20), 20.9]):
        book.active.append(row)
    book.save(tmp_path / "logger.xlsx")
    for path in (text, tmp_path / "logger.xlsx"):
        sp = Session()
        sp.load(path)
        time, t = sp.project.tables[0].columns
        assert (time.name, time.display, t.name, t.unit) == ("Time", "time", "T", "°C")
        assert list(time.values) == [36000, 36010, 36020] and list(t.values) == [20.5, 20.7, 20.9]


@pytest.mark.parametrize("low, high", [(-1e13, 1e13), (0, 3e11), (-7e10, 0)])
def test_axis_beyond_the_calendar(low, high):
    assert len(ticks(Scale(low, high, kind="date"), 5)[0]) >= 2


@pytest.mark.parametrize("kind", ["date", "time"])
@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_absurd_dates_can_be_exported(tmp_path, kind, suffix):
    sp = Session()
    sp.new_table("D", {"t": [0, 1e18, np.nan]})
    sp.column("D", "t", display=kind)
    assert sp.export("D", tmp_path / f"d{suffix}").stat().st_size > 0
