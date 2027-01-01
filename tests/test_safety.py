"""Files made to do harm, or damaged, end in a message: no code, no crash, no memory filled."""

import io
import json
import random
import zipfile

import numpy as np
import pytest

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.expressions import FUNCTIONS, USAGE, ExpressionError, parse
from fitthesigma.examples import EXAMPLES
from fitthesigma.io import readers
from fitthesigma.session import Session
from fitthesigma.ui.widgets import plain_tip


def pack(path, document, arrays=None):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("project.json", document if isinstance(document, str) else json.dumps(document))
        for key, data in (arrays or {}).items():
            archive.writestr(f"arrays/{key}.npy", data)
    return path


def one_column(values):
    return {"format": "fitthesigma", "version": 1, "tables": [{"name": "T", "columns": [{"name": "a", "values": values}]}]}


def npy(shape: str, data: bytes = b"", kind: str = "<f8") -> bytes:
    header = f"{{'descr': '{kind}', 'fortran_order': False, 'shape': {shape}, }}".encode().ljust(117) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + data


@pytest.mark.parametrize("text", ["sin(x, x)", "hypot(x, x, x)", "exp(1, x)", "where(x > 1)", "min()", "gauss(x)", "sum(x, x)"])
def test_functions_refuse_the_wrong_number_of_values(text):
    """NumPy would write the result into the last argument."""
    with pytest.raises(ExpressionError, match="Wrong number of values"):
        parse(text)


def test_the_usage_of_every_function_works():
    x = np.array([1.0, 2.0, 3.0])
    names = {"condition": "(x > 1)", "[decimals]": "1", "[x]": "x", "...": "x", "n": "1"}
    for name in FUNCTIONS:
        usage = USAGE.get(name, f"{name}(x)")
        arguments = [names.get(a, "x") for a in usage[usage.index("(") + 1 : -1].split(", ")]
        before = x.copy()
        parse(f"{name}({', '.join(arguments)})").evaluate({"x": x})
        assert np.array_equal(x, before), name
    assert parse("round(x / 3, 2)").evaluate({"x": x}) == pytest.approx([0.33, 0.67, 1.0])


@pytest.mark.parametrize("document,arrays", [
    ('{"format": "fitthesigma", "tables": ' + "[" * 100_000 + "]" * 100_000 + "}", {}),
    (one_column({"$array": "a0"}), {"a0": npy("(1000000000000,)")}),
    (one_column({"$array": "a0"}), {"a0": npy("(1, 2)", bytes(16))}),
    (one_column({"$array": "a0"}), {"a0": npy("(1,)", bytes(16), "<c16")}),
    (one_column({"$array": "a0"}), {"a0": npy("(1,)", bytes(8), "|O")}),
    (one_column({"$array": "missing"}), {}),
    (one_column(5), {}),
    (one_column(["a", {"b": 1}]), {}),
], ids=["nesting", "huge shape", "two dimensions", "complex", "pickle", "missing", "number", "object as text"])
def test_hostile_projects_are_refused(tmp_path, document, arrays):
    session = Session()
    session.new_note("Mine")
    with pytest.raises(FitTheSigmaError, match="damaged"):
        session.open(pack(tmp_path / "h.sigma", document, arrays))
    assert [n.name for n in session.project.notes] == ["Mine"], "the open project stays"


def test_an_array_used_many_times_is_read_once(tmp_path):
    data = io.BytesIO()
    np.save(data, np.zeros(1000))
    document = one_column({"$array": "a0"})
    document["tables"][0]["columns"] *= 50
    session = Session()
    session.open(pack(tmp_path / "h.sigma", document, {"a0": data.getvalue()}))
    assert len({c.values.__array_interface__["data"][0] for c in session.project.tables[0].columns}) == 1


def names_and_boxes(sp):
    sp.new_table("S", {"who": ["a", "b", "", "a", "c*"], "v": [1.0, 2, 3, 4, 5], "w": [5.0, 4, 3, 2, 1]})
    graph = sp.plot("S", "who", ["v", "w"], "bars")
    sp.layout(graph, 2, 1)
    sp.plot("S", "who", ["v", "w"], "box", graph=graph, panel=1)
    sp.plot("S", None, ["v", "w"], "box")


SAMPLES = [*(make for _, _, make in EXAMPLES), names_and_boxes]


@pytest.mark.parametrize("example", range(len(SAMPLES)))
def test_damaged_projects_never_crash(tmp_path, example):
    """Random values in random places of a real project: it opens and draws, or it is refused."""
    session = Session()
    SAMPLES[example](session)
    original = session.save(tmp_path / "e.sigma")
    with zipfile.ZipFile(original) as archive:
        text = archive.read("project.json")
        arrays = {n[7:-4]: archive.read(n) for n in archive.namelist() if n.startswith("arrays")}
    rng = random.Random(example)

    def places(value):
        for key, inner in list(value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()):
            yield value, key
            yield from places(inner)

    for _ in range(40):
        document = json.loads(text)
        for owner, key in rng.sample(list(places(document)), 2):
            owner[key] = rng.choice([None, -1, 0, 1e308, float("nan"), float("inf"), "", "x", [], {}, [[]], True, 10**30, "box",
                                     {"$array": "a0"}, {"$text": 5}, [1, "a"], "log", "fit"])
        damaged = Session()
        try:
            damaged.open(pack(tmp_path / "d.sigma", document, arrays))
            for graph in damaged.project.graphs:
                damaged.export(graph.name, tmp_path / "d.png", dpi=30)
            for fit in damaged.project.fits:
                damaged.outdated(fit)
            damaged.save(tmp_path / "again.sigma")
        except FitTheSigmaError:
            pass


def test_scripts_cannot_leave_a_graph_that_cannot_be_drawn():
    session = Session()
    session.new_table("T", {"x": [1, 2], "y": [1, 2]})
    graph = session.plot("T", "x", "y")
    for settings in ({"marker_size": -1}, {"line_width": float("nan")}, {"contours": 10**9}, {"offset": float("inf")}):
        with pytest.raises(FitTheSigmaError, match="out of range"):
            session.style(graph, 0, **settings)
    with pytest.raises(FitTheSigmaError):
        session.new_matrix("M", np.zeros((0, 3)))


def test_hdf5_does_not_follow_paths_to_other_folders(tmp_path):
    import h5py

    secret = tmp_path / "secret.bin"
    secret.write_bytes(np.arange(4.0).tobytes())
    (tmp_path / "in").mkdir()
    with h5py.File(tmp_path / "in" / "a.h5", "w") as file:
        file["good"] = np.arange(3.0)
        file.create_dataset("outside", (4,), "f8", external=[(str(secret), 0, 32)])
        layout = h5py.VirtualLayout((4,), "f8")
        layout[:] = h5py.VirtualSource("//server/share/b.h5", "x", (4,))
        file.create_virtual_dataset("network", layout)
    names = [c[0] for item in readers.read(tmp_path / "in" / "a.h5") for c in item.columns]
    assert names == ["good"]


def test_excel_texts_do_not_become_formulas(tmp_path):
    import openpyxl

    session = Session()
    session.new_table("T", {"=1+1": ["=HYPERLINK(\"http://x\")", "bell\x07", "+1"], "n": [1.5, np.nan, 3]})
    sheet = openpyxl.load_workbook(session.export("T", tmp_path / "t.xlsx")).active
    cells = [[(c.value, c.data_type) for c in row] for row in sheet.rows]
    assert [row[0] for row in cells] == [("=1+1", "s"), ('=HYPERLINK("http://x")', "s"), ("bell", "s"), ("+1", "s")]
    assert [row[1][0] for row in cells] == ["n", 1.5, None, 3]


def test_names_from_files_are_not_read_as_html():
    from PySide6.QtGui import QTextDocument

    hostile = 'V <img src="//server/share/a.png">\nsecond line'
    page = QTextDocument()
    page.setHtml(plain_tip(hostile))
    assert page.toPlainText() == hostile and "<img" not in plain_tip(hostile)
    assert plain_tip("a & b") == "a & b"
