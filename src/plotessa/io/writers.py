"""Writing tables and matrices to files other programs can open."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from plotessa.core import times
from plotessa.core.errors import PlotessaError
from plotessa.core.model import Column, Matrix, Table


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
    rows = range(table.rows)
    try:
        if path.suffix.lower() == ".xlsx":
            import openpyxl

            book = openpyxl.Workbook(write_only=True)
            sheet = book.create_sheet("".join(ch for ch in table.name if ch not in r"[]:*?/\\")[:31] or "Data")
            sheet.append([name for name, _ in columns])
            for i in rows:
                sheet.append([_excel(v[i]) for _, v in columns])
            book.save(path)
        else:
            delimiter = "\t" if path.suffix.lower() in (".txt", ".tsv", ".dat") else ";" if decimal == "," else ","
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream, delimiter=delimiter)
                writer.writerow([name for name, _ in columns])
                for i in rows:
                    writer.writerow([_cell(v[i], decimal) for _, v in columns])
    except PermissionError:
        raise PlotessaError(f"{path.name} cannot be written. Is it open in another program?") from None
    return path


def _excel(value):
    if value is None or isinstance(value, (str, datetime, timedelta)):
        return value
    return float(value) if np.isfinite(value) else None


def _cell(value, decimal: str) -> str:
    if isinstance(value, str):
        return value
    if np.isnan(value):
        return ""
    return repr(float(value)).replace(".", decimal)


def write_matrix(matrix: Matrix, path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        np.save(path, matrix.values, allow_pickle=False)
    else:
        np.savetxt(path, matrix.values, delimiter="\t" if path.suffix.lower() == ".txt" else ",", fmt="%.10g")
    return path
