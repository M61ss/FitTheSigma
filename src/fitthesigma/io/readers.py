"""Reading data files. Every reader returns plain ``Loaded`` objects, never UI or project state."""

from __future__ import annotations

import csv
import datetime
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fitthesigma.core import times
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.numbers import parse_number


@dataclass
class Loaded:
    """A table (``columns`` as name, unit, values) or a matrix (``matrix``).

    Dates and durations are datetime64 and timedelta64 arrays.
    """

    name: str
    columns: list[tuple[str, str, np.ndarray]] = field(default_factory=list)
    matrix: np.ndarray | None = None
    x_scale: tuple[float, float] = (0.0, 1.0)
    y_scale: tuple[float, float] = (0.0, 1.0)


FILTERS = {
    "Text": (".csv", ".txt", ".dat", ".tsv", ".asc", ".prn"),
    "Excel": (".xlsx", ".xlsm"),
    "Igor Pro": (".ibw", ".pxp", ".itx"),
    "HDF5": (".h5", ".hdf5", ".nxs"),
    "MATLAB": (".mat",),
    "NumPy": (".npy", ".npz"),
    "Images": (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"),
}
MAX_TEXT_COLUMNS = 2000


def read(path: str | Path) -> list[Loaded]:
    path = Path(path)
    suffix = path.suffix.lower()
    reader = {
        **{s: read_excel for s in FILTERS["Excel"]}, **{s: read_hdf5 for s in FILTERS["HDF5"]},
        **{s: read_image for s in FILTERS["Images"]}, ".ibw": read_igor, ".pxp": read_igor, ".itx": read_itx,
        ".mat": read_matlab, ".npy": read_numpy, ".npz": read_numpy,
    }.get(suffix, read_text)
    try:
        loaded = reader(path)
    except FitTheSigmaError:
        raise
    except FileNotFoundError:
        raise FitTheSigmaError(f"File not found: {path}") from None
    except PermissionError:
        raise FitTheSigmaError(f"{path.name} cannot be read. Is it open in another program?") from None
    except Exception as exc:  # third-party parsers raise anything on damaged files
        raise FitTheSigmaError(f"{path.name} cannot be read: {exc}") from exc
    if not loaded:
        raise FitTheSigmaError(f"{path.name} contains no data that can be plotted")
    return loaded


# --- text -----------------------------------------------------------------------------


@dataclass
class TextFormat:
    delimiter: str = ","  # "" means any run of spaces
    decimal: str = "."
    header_row: int = -1  # -1: no names
    unit_row: int = -1
    first_row: int = 0
    encoding: str = "utf-8"


_NUMBER = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eEdD][+-]?\d+)?$")
_NAME_UNIT = re.compile(r"^(.*\S)\s*[\[(]([^\[\]()]*)[\])]$")
_SLASH_UNIT = re.compile(r"^(\S+)\s*/\s*([A-Za-zµμΩ°%][\w°²³/·^-]*)$")
MISSING = {"", "nan", "na", "n/a", "-", "--", "null", "none", "inf", "-inf"}


def decode(data: bytes) -> tuple[str, str]:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16"), "utf-16"
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise FitTheSigmaError("The text encoding of this file is not recognised")


def split(line: str, delimiter: str) -> list[str]:
    if delimiter == "":
        return line.split()
    if '"' in line:
        return [c.strip() for c in next(csv.reader([line], delimiter=delimiter), [])]
    return [c.strip() for c in line.split(delimiter)]


def _is_number(cell: str) -> bool:
    return bool(_NUMBER.match(cell.replace("−", "-")))


def _is_value(cell: str) -> bool:
    return _is_number(cell) or times.looks_like_time(cell)


def _mostly_values(filled: list, is_number, is_value) -> bool:
    """True for a row of data. Dates count only in rows that begin with a value: "Date;2026-01-31" is a remark."""
    if not filled:
        return False
    test = is_value if is_value(filled[0]) else is_number
    return sum(map(test, filled)) >= max(1, len(filled) / 2)


def detect(text: str) -> TextFormat:
    """Guess delimiter, decimal separator and header from the beginning of a file."""
    lines = text.splitlines()[:400]
    body = [line for line in lines if line.strip()]
    if not body:
        raise FitTheSigmaError("The file is empty")
    best, best_score = "", -1.0
    for delimiter in ("\t", ";", ",", "|", ""):
        rows = [split(line, delimiter) for line in body[-200:]]
        widths = [len(r) for r in rows]
        common = max(set(widths), key=widths.count)
        if common < 2:
            continue
        regular = widths.count(common) / len(widths)
        cells = [c for r in rows if len(r) == common for c in r if c]
        numeric = sum(map(_is_value, cells)) / max(len(cells), 1)
        score = regular * (0.2 + numeric)
        if delimiter == ",":  # "1,5<tab>2,5" and "1,5;2,5" use the comma as decimal separator
            score *= 0.95
        if score > best_score + 1e-9:
            best, best_score = delimiter, score
    fmt = TextFormat(delimiter=best)
    cells = [c for line in body[-200:] for c in split(line, best)]
    commas = sum(bool(re.match(r"[+-]?(\d*|\d{1,3}(\.\d{3})+),\d+([eE][+-]?\d+)?$", c)) for c in cells)
    points = sum(bool(re.match(r"[+-]?(\d*|\d{1,3}(,\d{3})+)\.\d+([eE][+-]?\d+)?$", c)) for c in cells)
    fmt.decimal = "," if best != "," and commas > points else "."

    rows = [split(line, best) for line in lines]
    lengths = [len(r) for r, line in zip(rows, lines) if line.strip()]
    width = max(set(lengths[-200:]), key=lengths[-200:].count)

    def is_data(row):
        filled = [c for c in row if c.lower() not in MISSING]
        return _mostly_values(filled, _is_number, _is_value) and len(row) >= width / 2

    # A line such as "Run 12" looks like data too: prefer a row that is followed by another row of data.
    filled = [i for i, line in enumerate(lines) if line.strip()]
    data = [i for i in filled if is_data(rows[i])]
    following = dict(zip(filled, filled[1:]))
    first = next((i for i in data if following.get(i) in data), data[0] if data else None)
    if first is None:  # only text: take the first row as names
        first = next(i for i, line in enumerate(lines) if line.strip()) + 1
        fmt.header_row, fmt.first_row = first - 1, first
        return fmt
    fmt.first_row = first
    above = [i for i in range(first) if lines[i].strip()]
    labels = [i for i in above[-2:] if len(_header_cells(lines[i], best)) >= max(2, width - 1) or width == 1]
    if len(labels) == 2 and labels[1] == labels[0] + 1 and _looks_like_units(_header_cells(lines[labels[1]], best)):
        fmt.header_row, fmt.unit_row = labels
    elif labels:
        fmt.header_row = labels[-1]
    return fmt


def _header_cells(line: str, delimiter: str) -> list[str]:
    return split(line.strip().lstrip("#%!").strip(), delimiter)


_UNIT = re.compile(
    r"(m|µ|μ|u|n|k|M|G|p)?(V|A|s|m|g|Hz|K|N|J|W|C|F|T|Pa|rad|mol|eV|Ω|ohm|L|bar|min|h)([/·^²³⁻¹\w-]*)|°C?|%|a\.?u\.?|-")


def _looks_like_units(cells: list[str]) -> bool:
    filled = [c for c in cells if c]
    return bool(filled) and all(re.fullmatch(r"[(\[].*[)\]]", c) or _UNIT.fullmatch(c) for c in filled)


def split_unit(label: str) -> tuple[str, str]:
    label = label.strip().strip('"').strip()
    for pattern in (_NAME_UNIT, _SLASH_UNIT):
        match = pattern.match(label)
        if match and len(match.group(2)) <= 12:
            return match.group(1), match.group(2).strip()
    return label, ""


def parse_text(text: str, fmt: TextFormat, name: str = "Data") -> Loaded:
    lines = text.splitlines()
    body = [line for line in lines[fmt.first_row :] if line.strip()]
    if not body:
        raise FitTheSigmaError("There are no data rows below the header")
    columns = _fast_numeric(body, fmt)
    if columns is None:
        rows = [split(line, fmt.delimiter) for line in body]
        width = max(len(r) for r in rows)
        if width > MAX_TEXT_COLUMNS:
            raise FitTheSigmaError("The file has too many columns. Check the separator.")
        columns = [_convert([r[i] if i < len(r) else "" for r in rows], fmt.decimal) for i in range(width)]
        while len(columns) > 1 and all(line.rstrip().endswith(fmt.delimiter or "\0") for line in body[:50]) and (
                columns[-1].dtype.kind != "O" and np.isnan(columns[-1]).all()):
            columns.pop()  # rows ending with a separator
    names = _header_cells(lines[fmt.header_row], fmt.delimiter) if 0 <= fmt.header_row < len(lines) else []
    units = _header_cells(lines[fmt.unit_row], fmt.delimiter) if 0 <= fmt.unit_row < len(lines) else []
    out, taken = [], set()
    for i, values in enumerate(columns):
        label, unit = split_unit(names[i]) if i < len(names) and names[i] else (default_name(i), "")
        if i < len(units):
            unit = units[i].strip("()[] ") or unit
        out.append((clean_name(label, taken), unit, values))
    return Loaded(name, out)


def _fast_numeric(body: list[str], fmt: TextFormat) -> list[np.ndarray] | None:
    """Let NumPy read clean numeric files: about twenty times faster than cell by cell."""
    source = "\n".join(body)
    if fmt.decimal == ",":
        if fmt.delimiter == ",":
            return None
        source = source.replace(",", ".")
    try:
        array = np.loadtxt(io.StringIO(source), delimiter=fmt.delimiter or None, ndmin=2, comments=None)
    except ValueError:
        return None
    return [array[:, i].copy() for i in range(array.shape[1])]


def _convert(cells: list[str], decimal: str) -> np.ndarray:
    if found := times.read_column(cells, MISSING):
        whole = np.array([np.iinfo(np.int64).min if np.isnan(v) else round(v * 1e6) for v in found[1]], np.int64)
        return whole.view("M8[us]" if found[0] == "date" else "m8[us]")
    values = np.full(len(cells), np.nan)
    bad = filled = 0
    for i, cell in enumerate(cells):
        if cell.lower() in MISSING:
            continue
        filled += 1
        if "," in cell:
            plain = cell.replace(".", "").replace(",", ".") if decimal == "," else cell.replace(",", "")
        else:
            plain = cell
        try:
            number = float(plain) if "_" not in plain else None
        except ValueError:  # other ways of writing numbers
            number = parse_number(plain)
        if number is None:
            bad += 1
        else:
            values[i] = number
    if bad > filled / 2:
        return np.array(cells, dtype=object)
    return values


def default_name(index: int) -> str:
    """A, B ... Z, AA, AB ..."""
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def clean_name(name: str, taken: set[str]) -> str:
    base = re.sub(r"[\[\]\n\r\t]+", " ", name).strip() or "Column"
    unique, n = base, 2
    while unique in taken:
        unique, n = f"{base} {n}", n + 1
    taken.add(unique)
    return unique


def read_text(path: Path) -> list[Loaded]:
    text, _ = decode(path.read_bytes())
    if "\0" in text[:4096]:
        raise FitTheSigmaError(f"{path.name} is not a text file, and its format is not supported")
    return [parse_text(text, detect(text), path.stem)]


# --- other formats --------------------------------------------------------------------


def read_excel(path: Path) -> list[Loaded]:
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    try:
        for sheet in book.worksheets:
            rows = [list(r) for r in sheet.iter_rows(values_only=True)]
            rows = [r for r in rows if any(c is not None and str(c).strip() for c in r)]
            if not rows:
                continue
            width = max(i + 1 for r in rows for i, c in enumerate(r) if c is not None)

            def number(c):
                return isinstance(c, (int, float)) and not isinstance(c, bool)

            def value(c):
                return number(c) or isinstance(c, (datetime.date, datetime.time, datetime.timedelta))

            def text(c):
                if isinstance(c, datetime.timedelta):
                    return times.format_duration(c.total_seconds())
                return "" if c is None else repr(float(c)) if number(c) else str(c)

            first = next((i for i, r in enumerate(rows)
                          if _mostly_values([c for c in r if c is not None], number, value)), 1)
            names = rows[first - 1] if 0 < first <= len(rows) else []
            columns, taken = [], set()
            for i in range(width):
                cells = [r[i] if i < len(r) else None for r in rows[first:]]
                label, unit = split_unit(str(names[i])) if i < len(names) and names[i] is not None else (
                    default_name(i), "")
                if all(c is None for c in cells) and not (i < len(names) and names[i] is not None):
                    continue
                values = _convert([text(c) for c in cells], ".")
                columns.append((clean_name(label, taken), unit, values))
            if columns and len(columns[0][2]):
                out.append(Loaded(sheet.title if len(book.worksheets) > 1 else path.stem, columns))
    finally:
        book.close()
    return out


def from_array(name: str, array: np.ndarray, matrix_from: int = 12) -> Loaded | None:
    """Turn an array into a table or, when it is wide, a matrix."""
    array = np.squeeze(np.asarray(array))
    if array.dtype.kind == "c":
        if array.ndim != 1:
            return None
        return Loaded(name, [("Real", "", array.real.astype(float)), ("Imaginary", "", array.imag.astype(float))])
    if array.dtype.kind in "mM" and array.ndim == 1:
        return Loaded(name, [(name, "", array)])
    if array.dtype.kind in "SUO" and array.ndim == 1:
        text = [v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v) for v in array]
        return Loaded(name, [(name, "", np.array(text, dtype=object))])
    if array.dtype.kind not in "biuf" or array.ndim not in (1, 2) or not array.size:
        return None
    array = array.astype(float)
    if array.ndim == 1:
        return Loaded(name, [(name, "", array)])
    if array.shape[1] < matrix_from:
        return Loaded(name, [(default_name(i), "", array[:, i].copy()) for i in range(array.shape[1])])
    if array.shape[0] < matrix_from:
        return Loaded(name, [(default_name(i), "", array[i].copy()) for i in range(array.shape[0])])
    return Loaded(name, matrix=array)


def _gather(name: str, arrays: dict[str, np.ndarray]) -> list[Loaded]:
    """Vectors of equal length belong together in one table."""
    out: list[Loaded] = []
    groups: dict[int, Loaded] = {}
    for key, array in arrays.items():
        item = from_array(key, array)
        if item is None:
            continue
        if item.matrix is None and len(item.columns) == 1:
            length = len(item.columns[0][2])
            if length in groups:
                taken = {c[0] for c in groups[length].columns}
                label, unit, values = item.columns[0]
                groups[length].columns.append((clean_name(label, taken), unit, values))
                continue
            groups[length] = item
            item.name = name
        out.append(item)
    return out


def read_numpy(path: Path) -> list[Loaded]:
    content = np.load(path, allow_pickle=False)
    if isinstance(content, np.ndarray):
        if content.dtype.names:
            return _gather(path.stem, {n: content[n] for n in content.dtype.names})
        return _gather(path.stem, {path.stem: content})
    with content:
        return _gather(path.stem, {k: content[k] for k in content.files})


def _elsewhere(dataset) -> bool:
    """True if the values are in other files outside the folder of this one.

    HDF5 files can point anywhere, also to a computer on the network: opening a file received from
    someone must not read, or contact, what it chooses.
    """
    names = [f[0] for f in dataset.external or ()]
    if dataset.is_virtual:
        names += [s.file_name for s in dataset.virtual_sources()]
    return any(n != "." and (Path(n).is_absolute() or n[:1] in ("/", "\\") or ":" in n or ".." in Path(n).parts) for n in names)


def read_hdf5(path: Path) -> list[Loaded]:
    import h5py

    arrays: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as file:
        def visit(name, node):
            if isinstance(node, h5py.Dataset) and node.shape and node.size:
                if _elsewhere(node):
                    return
                short = name.replace("/", " ")
                if node.dtype.names:
                    arrays.update({f"{short} {n}": node[n] for n in node.dtype.names})
                else:
                    arrays[short] = node[()]
        file.visititems(visit)
    return _gather(path.stem, arrays)


def read_matlab(path: Path) -> list[Loaded]:
    from scipy.io import loadmat

    try:
        content = loadmat(path, squeeze_me=True)
    except NotImplementedError:  # version 7.3 files are HDF5
        return read_hdf5(path)
    return _gather(path.stem, {k: np.asarray(v) for k, v in content.items() if not k.startswith("__")})


def read_image(path: Path) -> list[Loaded]:
    from PIL import Image

    with Image.open(path) as image:
        if image.mode not in ("L", "F", "I", "I;16", "I;16B", "I;16L", "1"):
            image = image.convert("L")
        values = np.asarray(image, float)
    return [Loaded(path.stem, matrix=values[::-1].copy(), x_scale=(0, 1), y_scale=(0, 1))]


# --- Igor Pro -------------------------------------------------------------------------


def _igor_wave(name: str, array: np.ndarray, starts, steps, units) -> Loaded | None:
    """Waves carry their own x scaling; give it a column of its own."""
    array = np.asarray(array)
    if array.ndim == 2 and min(array.shape) > 1 and array.dtype.kind in "biuf":
        # Igor stores rows along x; here rows run along y.
        return Loaded(name, matrix=array.T.astype(float), x_scale=(starts[0], steps[0]), y_scale=(starts[1], steps[1]))
    item = from_array(name, array)
    if item is None or item.matrix is not None:
        return item
    item.columns = [(name if len(item.columns) == 1 else c[0], units[1], c[2]) for c in item.columns]
    if (starts[0], steps[0]) != (0.0, 1.0):
        taken = {c[0] for c in item.columns}
        x = starts[0] + steps[0] * np.arange(len(item.columns[0][2]))
        item.columns.insert(0, (clean_name("x", taken), units[0], x))
    return item


def _text(value) -> str:
    if isinstance(value, np.ndarray):
        value = b"".join(bytes(v) for v in value.ravel())
    if isinstance(value, bytes):
        return value.split(b"\0")[0].decode("utf-8", "replace")
    return str(value)


def _igor_record(content: dict, fallback: str) -> Loaded | None:
    header = content["wave_header"]
    data = content["wData"]
    name = _text(header.get("bname", b"")) or fallback
    if "sfA" in header:
        steps = [float(v) for v in header["sfA"]]
        starts = [float(v) for v in header["sfB"]]
        x_unit = _text(np.asarray(header.get("dimUnits", b""))[0]) if np.ndim(header.get("dimUnits")) else ""
    else:
        steps, starts = [float(header.get("hsA", 1)), 1.0], [float(header.get("hsB", 0)), 0.0]
        x_unit = _text(header.get("xUnits", b""))
    return _igor_wave(name, data, starts, steps, (x_unit, _text(header.get("dataUnits", b""))))


def read_igor(path: Path) -> list[Loaded]:
    if path.suffix.lower() == ".ibw":
        from igor2 import binarywave

        item = _igor_record(binarywave.load(str(path))["wave"], path.stem)
        return _join_waves(path.stem, [item] if item else [])
    from igor2 import packed

    _, tree = packed.load(str(path))
    items: list[Loaded] = []

    def walk(folder, prefix):
        for key, value in folder.items():
            label = _text(key)
            if isinstance(value, dict):
                walk(value, "" if label == "root" else f"{prefix}{label} ")
            elif hasattr(value, "wave"):
                item = _igor_record(value.wave["wave"], label)
                if item:
                    item.name = prefix + item.name
                    items.append(item)

    walk(tree, "")
    return _join_waves(path.stem, items)


def _join_waves(name: str, items: list[Loaded]) -> list[Loaded]:
    """Unscaled waves of equal length are usually XY pairs: put them side by side."""
    out: list[Loaded] = []
    groups: dict[int, Loaded] = {}
    for item in items:
        if item.matrix is not None or len(item.columns) != 1:
            out.append(item)
            continue
        label, unit, values = item.name, *item.columns[0][1:]
        if len(values) in groups:
            target = groups[len(values)]
            target.columns.append((clean_name(label, {c[0] for c in target.columns}), unit, values))
        else:
            groups[len(values)] = Loaded(name, [(label, unit, values)])
            out.append(groups[len(values)])
    return out


_ITX_SCALE = re.compile(
    r"X\s+SetScale\s*/(P|I)\s*([xy])\s*,?\s*([^,]+),([^,]+)(?:,\s*\"([^\"]*)\")?\s*,\s*(.+)", re.IGNORECASE)
_ITX_UNITS = re.compile(r"X\s+SetScale\s*d\s*,?\s*[^,]+,[^,]+,\s*\"([^\"]*)\"\s*,\s*(.+)", re.IGNORECASE)


def read_itx(path: Path) -> list[Loaded]:
    text, _ = decode(path.read_bytes())
    lines = text.splitlines()
    if not lines or not lines[0].strip().upper().startswith("IGOR"):
        raise FitTheSigmaError(f"{path.name} is not an Igor text file")
    waves: dict[str, np.ndarray] = {}
    scales: dict[str, dict] = {}
    i = 1
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if re.match(r"WAVES\b", line, re.IGNORECASE):
            shape = re.search(r"/N=\(([\d,\s]+)\)", line, re.IGNORECASE)
            is_text = bool(re.match(r"WAVES[^\s]*/T", line, re.IGNORECASE))
            header = re.sub(r"^WAVES((/\w+(=\([^)]*\)|=\w+)?)|\s*,)*", "", line, flags=re.IGNORECASE)
            names = [a or b for a, b in re.findall(r"'([^']+)'|([^\s,']+)", header)]
            while i < len(lines) and lines[i].strip().upper() != "BEGIN":
                i += 1
            i += 1
            rows = []
            while i < len(lines) and lines[i].strip().upper() != "END":
                if lines[i].strip():
                    rows.append(next(csv.reader([lines[i].strip()], delimiter="\t")) if is_text else lines[i].split())
                i += 1
            i += 1
            if is_text:
                for k, name in enumerate(names):
                    waves[name] = np.array([r[k] if k < len(r) else "" for r in rows], dtype=object)
            elif shape and "," in shape.group(1):
                waves[names[0]] = np.array(rows, float).reshape([int(v) for v in shape.group(1).split(",")][:2])
            else:
                table = [[_float(c) for c in r] for r in rows]
                for k, name in enumerate(names):
                    waves[name] = np.array([r[k] if k < len(r) else np.nan for r in table], float)
        elif match := _ITX_SCALE.match(line):
            mode, axis, start, step, unit, targets = match.groups()
            for target in re.split(r"\s*[,;]\s*", targets):
                target = target.strip("' ")
                if target in waves:
                    size = waves[target].shape[0 if axis.lower() == "x" else -1]
                    first, second = _float(start), _float(step)
                    if mode.upper() == "I":
                        second = (second - first) / max(size - 1, 1)
                    scales.setdefault(target, {})[axis.lower()] = (first, second, unit or "")
        elif match := _ITX_UNITS.match(line):
            for target in re.split(r"\s*[,;]\s*", match.group(2)):
                scales.setdefault(target.strip("' "), {})["d"] = match.group(1)
    items = []
    for name, values in waves.items():
        s = scales.get(name, {})
        x, y = s.get("x", (0.0, 1.0, "")), s.get("y", (0.0, 1.0, ""))
        item = _igor_wave(name, values, (x[0], y[0]), (x[1], y[1]), (x[2], s.get("d", "")))
        if item:
            items.append(item)
    return _join_waves(path.stem, items)


def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")
