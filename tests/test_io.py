import numpy as np
import pytest

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import Column, Matrix, Table, Uncertainty
from fitthesigma.io import readers
from fitthesigma.io.readers import default_name, read
from fitthesigma.io.writers import write_matrix, write_table


def load(tmp_path, content, name="run.csv", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(content.encode(encoding))
    (item,) = read(path)
    return item.columns


CASES = {
    "comma": ("t (s),V (mV)\n0,1.5\n1,2.5\n2,3.5\n", ["t", "V"], ["s", "mV"], [1.5, 2.5, 3.5]),
    "italian": ("t (s);V (mV)\n0;1,5\n1;2,5\n2;3,5\n", ["t", "V"], ["s", "mV"], [1.5, 2.5, 3.5]),
    "italian tab": ("t\tV\n0,0\t1,5\n1,0\t2,5\n2,0\t3,5\n", ["t", "V"], ["", ""], [1.5, 2.5, 3.5]),
    "spaces": ("  0   1.5\n  1   2.5\n  2   3.5\n", ["A", "B"], ["", ""], [1.5, 2.5, 3.5]),
    "comment header": ("# Run 7\n# made by hand\n# t V\n0 1.5\n1 2.5\n2 3.5\n", ["t", "V"], ["", ""], [1.5, 2.5, 3.5]),
    "unit row": ("time,signal\n(s),(V)\n0,1.5\n1,2.5\n2,3.5\n", ["time", "signal"], ["s", "V"], [1.5, 2.5, 3.5]),
    "slash unit": ("t/s,V/mV\n0,1.5\n1,2.5\n2,3.5\n", ["t", "V"], ["s", "mV"], [1.5, 2.5, 3.5]),
    "trailing separator": ("a,b,\n0,1.5,\n1,2.5,\n2,3.5,\n", ["a", "b"], ["", ""], [1.5, 2.5, 3.5]),
    "missing": ("a,b\n0,1.5\n1,\n2,3.5\n", ["a", "b"], ["", ""], [1.5, np.nan, 3.5]),
    "blank lines": ("a,b\n\n0,1.5\n\n1,2.5\n2,3.5\n\n", ["a", "b"], ["", ""], [1.5, 2.5, 3.5]),
    "thousands": ("a;b\n0;1.001,5\n1;2.002,5\n2;3.003,5\n", ["a", "b"], ["", ""], [1001.5, 2002.5, 3003.5]),
}


@pytest.mark.parametrize("case", CASES)
def test_text_formats(tmp_path, case):
    content, names, units, second = CASES[case]
    columns = load(tmp_path, content)
    assert [c[0] for c in columns] == names
    assert [c[1] for c in columns] == units
    np.testing.assert_allclose(columns[0][2], [0, 1, 2])
    np.testing.assert_allclose(columns[1][2], second)


def test_encodings_line_ends_and_text_columns(tmp_path):
    columns = load(tmp_path, "sample,Δ (µm)\r\nè,1\r\nb,2\r\n", encoding="utf-8")
    assert columns[0][2].tolist() == ["è", "b"] and columns[1][:2] == ("Δ", "µm")
    assert load(tmp_path, "à,b\n1,2\n", encoding="cp1252")[0][0] == "à"
    assert load(tmp_path, "a\tb\n1\t2\n", encoding="utf-16")[1][2].tolist() == [2]


def test_single_column_and_duplicate_names(tmp_path):
    assert load(tmp_path, "V\n1\n2\n")[0][2].tolist() == [1, 2]
    assert [c[0] for c in load(tmp_path, "a,a\n1,2\n")] == ["a", "a 2"]


def test_large_file_is_fast(tmp_path):
    import time

    rng = np.random.default_rng(0)
    path = tmp_path / "big.csv"
    np.savetxt(path, rng.normal(size=(200_000, 3)), delimiter=",", header="a,b,c", comments="")
    start = time.perf_counter()
    (item,) = read(path)
    assert len(item.columns[0][2]) == 200_000
    assert time.perf_counter() - start < 3


def test_excel_round_trip(tmp_path):
    t = Table("Run: 1", [Column("t", np.array([0.0, 1.0]), "s", uncertainty=Uncertainty("constant", 0.1)),
                         Column("who", np.array(["x", "y"], dtype=object))])
    (item,) = read(write_table(t, tmp_path / "a.xlsx"))
    assert [c[0] for c in item.columns] == ["t", "σ t", "who"]
    assert item.columns[1][2].tolist() == [0.1, 0.1]
    assert item.columns[2][2].tolist() == ["x", "y"]


@pytest.mark.parametrize("decimal", [".", ","])
def test_csv_round_trip(tmp_path, decimal):
    t = Table("T", [Column("x", np.array([0.1, np.nan, 1e-20]), "V"), Column("y", np.array([1.0, 2.5, 3.0]))])
    (item,) = read(write_table(t, tmp_path / "a.csv", decimal))
    np.testing.assert_array_equal(item.columns[0][2], t.columns[0].values)
    assert item.columns[0][:2] == ("x", "V")


def test_numpy_hdf5_matlab(tmp_path):
    import h5py
    from scipy.io import savemat

    x, z = np.arange(20.0), np.random.default_rng(0).normal(size=(30, 40))
    np.savez(tmp_path / "a.npz", x=x, y=x**2, z=z)
    savemat(tmp_path / "a.mat", {"x": x, "y": x**2, "z": z})
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["run/x"], f["run/y"], f["run/z"] = x, x**2, z
    for name in ("a.npz", "a.mat", "a.h5"):
        items = read(tmp_path / name)
        table = next(i for i in items if i.matrix is None)
        assert len(table.columns) == 2 and table.columns[1][2][3] == 9
        np.testing.assert_array_equal(next(i for i in items if i.matrix is not None).matrix, z)


def test_image_rows_run_upwards(tmp_path):
    from PIL import Image

    Image.fromarray(np.array([[0, 0], [255, 255]], np.uint8)).save(tmp_path / "a.png")
    assert read(tmp_path / "a.png")[0].matrix.tolist() == [[255, 255], [0, 0]]


ITX = """IGOR
WAVES/D/O volts, 'my amps'
BEGIN
\t1\t10
\t2\tNaN
\t3\t30
END
X SetScale/P x 5,0.5,"s", volts
X SetScale d 0,0,"V", volts
WAVES/D/N=(2,3) img
BEGIN
\t1\t2\t3
\t4\t5\t6
END
X SetScale/I x 0,1,"m", img
"""


def test_igor_text(tmp_path):
    path = tmp_path / "a.itx"
    path.write_text(ITX, encoding="utf-8")
    items = {i.name: i for i in read(path)}
    x, y = items["volts"].columns
    assert x[1] == "s" and x[2].tolist() == [5, 5.5, 6]
    assert y == ("volts", "V", y[2]) and y[2].tolist() == [1, 2, 3]
    assert items["img"].matrix.tolist() == [[1, 4], [2, 5], [3, 6]] and items["img"].x_scale == (0, 1)
    assert np.isnan(next(i for i in items.values() if i.columns and i.columns[0][0] == "my amps").columns[0][2][1])


def test_problems_are_explained(tmp_path):
    (tmp_path / "empty.csv").write_text("")
    (tmp_path / "binary.dat").write_bytes(bytes(range(256)) * 4)
    (tmp_path / "bad.xlsx").write_text("no")
    for name in ("empty.csv", "binary.dat", "bad.xlsx", "missing.csv"):
        with pytest.raises(FitTheSigmaError):
            read(tmp_path / name)


def test_pickles_are_never_loaded(tmp_path):
    np.save(tmp_path / "a.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(FitTheSigmaError):
        read(tmp_path / "a.npy")


def test_matrix_export_and_names(tmp_path):
    m = Matrix("m", np.arange(6.0).reshape(2, 3))
    assert np.loadtxt(write_matrix(m, tmp_path / "m.csv"), delimiter=",").tolist() == m.values.tolist()
    assert [default_name(i) for i in (0, 25, 26, 701, 702)] == ["A", "Z", "AA", "ZZ", "AAA"]


def test_a_title_with_a_number_is_not_data():
    fmt = readers.detect("Run 12\na b\n1 2\n3 4\n")
    assert (fmt.header_row, fmt.first_row) == (1, 2)
    assert readers.detect("1 2\n").first_row == 0
