"""Writing tables and matrices to files other programs can open."""

from __future__ import annotations

import csv
import math
import re
from datetime import timedelta
from pathlib import Path

import numpy as np

from fitthesigma.core import times
from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.core.model import Column, Matrix, Table

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")  # not allowed in Excel files


def _timed(column: Column, dates: bool) -> list:
    """Dates and durations as text or, for a spreadsheet, as Python objects."""
    if not dates:
        return [times.write(v, column.display) for v in column.values]
    low, high = times.CALENDAR
    convert = times.to_datetime if column.display == "date" else lambda v: timedelta(seconds=v)
    return [convert(v) if low <= v <= high else v for v in column.values]  # the rest stays a number, or empty


def _columns(table: Table, dates: bool = False) -> list[tuple[str, np.ndarray | list]]:
    """Columns ready to write; automatic uncertainties get a column of their own."""
    out = []
    for c in table.columns:
        out.append((c.label, c.values if c.display == "number" or c.is_text else _timed(c, dates)))
        if c.uncertainty.kind in ("auto", "constant", "percent"):
            sigma = table.sigma(c)
            if sigma is not None:
                out.append((f"σ {c.label}", sigma))
    return out


def write_table(table: Table, path: str | Path, decimal: str = ".") -> Path:
    path = Path(path)
    columns = _columns(table, path.suffix.lower() == ".xlsx")
    try:
        if path.suffix.lower() == ".xlsx":
            import openpyxl
            from openpyxl.cell import WriteOnlyCell

            book = openpyxl.Workbook(write_only=True)
            sheet = book.create_sheet("".join(ch for ch in table.name if ch not in r"[]:*?/\\")[:31] or "Data")

            def cell(value):
                if not isinstance(value, str):
                    return value
                out = WriteOnlyCell(sheet, _CONTROL.sub("", value)[:32767])
                out.data_type = "s"  # a text that begins with "=" must not become a formula
                return out

            sheet.append([cell(name) for name, _ in columns])
            for row in zip(*(map(cell, _excel(v)) for _, v in columns)):
                sheet.append(row)
            book.save(path)
        else:
            delimiter = "\t" if path.suffix.lower() in (".txt", ".tsv", ".dat") else ";" if decimal == "," else ","
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream, delimiter=delimiter)
                writer.writerow([name for name, _ in columns])
                writer.writerows(zip(*(_cells(v, decimal) for _, v in columns)))
    except PermissionError:
        raise FitTheSigmaError(f"{path.name} cannot be written. Is it open in another program?") from None
    return path


def _excel(values) -> list:
    values = values.tolist() if isinstance(values, np.ndarray) else values
    return [None if isinstance(v, float) and not math.isfinite(v) else v for v in values]


def _cells(values, decimal: str) -> list[str]:
    values = values.tolist() if isinstance(values, np.ndarray) else values
    out = [v if isinstance(v, str) else "" if v != v else repr(v) for v in values]
    return out if decimal == "." else [t if isinstance(v, str) else t.replace(".", decimal) for t, v in zip(out, values)]


def write_matrix(matrix: Matrix, path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        np.save(path, matrix.values, allow_pickle=False)
    else:
        np.savetxt(path, matrix.values, delimiter="\t" if path.suffix.lower() == ".txt" else ",", fmt="%.10g")
    return path
