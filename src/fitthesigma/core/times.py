"""Dates and durations. Columns store them as seconds; this module reads and writes the text.

A date is the number of seconds since 1970-01-01 00:00, on the clock that wrote it: time zones
are not converted, so a graph shows the hours that are in the file. A duration is h:mm:ss.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta

import numpy as np

KINDS = ("number", "date", "time")
EPOCH = datetime(1970, 1, 1)
CALENDAR = (-62_135_596_800, 253_402_300_799)  # from year 1 to 9999

_CLOCK = r"(\d{1,2}):(\d{2})(?::(\d{2})(?:[.,](\d{1,9}))?)?(?:\s*([AaPp])\.?[Mm]\.?)?"
_ZONE = r"\s*(Z|[+-]\d{2}:?\d{2})?"
_ISO = re.compile(rf"(\d{{4}})[-/.](\d{{1,2}})[-/.](\d{{1,2}})(?:[T\s,]+{_CLOCK}{_ZONE})?$")
_PLAIN = re.compile(r"\d{4}-\d\d-\d\d([T ]\d\d:\d\d(:\d\d(\.\d{1,6})?)?)?")  # what NumPy reads by itself
_LOCAL = re.compile(rf"(\d{{1,2}})([-/.])(\d{{1,2}})\2(\d{{4}}|\d{{2}})(?:[T\s,]+{_CLOCK}{_ZONE})?$")
_DURATION = re.compile(r"([-+−]?)(\d+):(\d{2})(?::(\d{2})(?:[.,](\d{1,9}))?)?(?:\s*([AaPp])\.?[Mm]\.?)?$")


def _seconds(hour, minute, second, fraction, half) -> float | None:
    h, m, s = int(hour or 0), int(minute or 0), int(second or 0)
    if m > 59 or s > 59:
        return None
    if half:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if half in "Pp" else 0)
    return h * 3600 + m * 60 + s + (float(f"0.{fraction}") if fraction else 0.0)


def _date(text: str, month_first: bool) -> tuple[float, int | None] | None:
    """Seconds, and the offset of the time zone if it is written."""
    text = text.strip()
    if match := _ISO.match(text):
        year, month, day, *clock, zone = match.groups()
    elif match := _LOCAL.match(text):
        day, _, month, year, *clock, zone = match.groups()
        if month_first:
            day, month = month, day
        if len(year) == 2:
            year = str((1900 if int(year) >= 70 else 2000) + int(year))
    else:
        return None
    seconds = _seconds(*clock)
    if seconds is None or seconds >= 86400:
        return None
    try:
        days = (datetime(int(year), int(month), int(day)) - EPOCH).days
    except ValueError:
        return None
    offset = None
    if zone:
        digits = zone[1:].replace(":", "")
        offset = 0 if zone == "Z" else (int(digits[:2]) * 3600 + int(digits[2:]) * 60) * (-1 if zone[0] == "-" else 1)
    return days * 86400.0 + seconds, offset


def parse_date(text: str, month_first: bool = False) -> float | None:
    found = _date(text, month_first)
    return found[0] if found else None


def parse_duration(text: str) -> float | None:
    """ "1:30" is an hour and a half; hours can go beyond 24."""
    match = _DURATION.match(text.strip())
    if not match:
        return None
    seconds = _seconds(*match.groups()[1:])
    return None if seconds is None else -seconds if match.group(1) in ("-", "−") else seconds


def looks_like_time(text: str) -> bool:
    return parse_date(text) is not None or parse_date(text, True) is not None or parse_duration(text) is not None


def _iso(cells: list[str], filled: list[int]) -> np.ndarray | None:
    """Seconds of dates such as 2026-01-31 14:05:00, all at once; None if one is written in another way."""
    chosen = [cells[i].strip() for i in filled]
    if not all(map(_PLAIN.fullmatch, chosen)):
        return None
    try:
        return np.array(chosen, "datetime64[us]").astype(np.int64) / 1e6
    except ValueError:
        return None


def read_column(cells: list[str], missing=frozenset({""})) -> tuple[str, np.ndarray] | None:
    """Kind and seconds of a column of texts, if every filled cell is a date or a duration.

    03/04/2026 can be April or March. One value with a day above 12 settles it for the whole
    column; otherwise the order that puts the dates closer together wins, then day first.
    """
    filled = [i for i, c in enumerate(cells) if c.strip().lower() not in missing]
    if not filled or not looks_like_time(cells[filled[0]]):
        return None

    def spread(values) -> np.ndarray:
        out = np.full(len(cells), np.nan)
        out[filled] = values
        return out

    def every(function):
        """The function on all filled cells, or None as soon as one is refused."""
        out = []
        for i in filled:
            if (value := function(cells[i])) is None:
                return None
            out.append(value)
        return out

    if (iso := _iso(cells, filled)) is not None:
        return "date", spread(iso)
    if durations := every(parse_duration):
        return "time", spread(durations)
    best = None
    for month_first in (False, True):
        if (found := every(lambda c, m=month_first: _date(c, m))) is None:
            continue
        values = np.array([v for v, _ in found])
        offsets = [o for _, o in found]
        if None not in offsets:  # the clock may change in the middle, for daylight saving
            values += offsets[0] - np.array(offsets)
        distance = float(np.abs(np.diff(values)).sum())
        if best is None or distance < best[0]:
            best = distance, values
    return ("date", spread(best[1])) if best else None


def from_numpy(array: np.ndarray) -> tuple[str, np.ndarray]:
    """Kind and seconds of a datetime64 or timedelta64 array."""
    kind = "date" if array.dtype.kind == "M" else "time"
    whole = array.astype("datetime64[us]" if kind == "date" else "timedelta64[us]")
    out = whole.astype(np.int64) / 1e6
    out[np.isnat(array)] = np.nan
    return kind, out


def to_datetime(seconds: float) -> datetime:
    return EPOCH + timedelta(microseconds=round(seconds * 1e6))


def _fraction(seconds: float, places: int | None) -> tuple[int, str]:
    """Whole seconds and the decimals to write after them."""
    if places is None:  # as many as needed, up to the microsecond
        text = f"{seconds:.6f}".rstrip("0").rstrip(".")
        places = len(text.partition(".")[2])
    units = round(seconds * 10**places)
    whole, rest = divmod(units, 10**places)
    return whole, f".{rest:0{places}d}" if places else ""


def format_date(seconds: float, places: int | None = None) -> str:
    """2026-01-31 14:05:00; only the day at midnight."""
    if not math.isfinite(seconds):
        return ""
    whole, tail = _fraction(seconds, places)
    try:
        moment = EPOCH + timedelta(seconds=whole)
    except OverflowError:
        return f"{seconds:.6g}"
    if whole % 86400 == 0 and not tail.strip(".0"):
        return moment.date().isoformat()
    return moment.isoformat(sep=" ") + tail


def format_duration(seconds: float, places: int | None = None) -> str:
    if not math.isfinite(seconds):
        return ""
    whole, tail = _fraction(abs(seconds), places)
    sign = "-" if seconds < 0 and (whole or tail.strip(".0")) else ""
    return f"{sign}{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}{tail}"


def parse(text: str, kind: str) -> float | None:
    return parse_date(text) if kind == "date" else parse_duration(text)


def write(seconds: float, kind: str, places: int | None = None) -> str:
    return format_date(seconds, places) if kind == "date" else format_duration(seconds, places)
