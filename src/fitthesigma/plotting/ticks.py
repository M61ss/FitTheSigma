"""Axis transforms, automatic limits and tick marks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from fitthesigma.core.times import CALENDAR, EPOCH, format_duration, to_datetime


@dataclass
class Tick:
    value: float
    label: str  # figure markup


@dataclass
class Scale:
    """Maps data to the 0..1 fraction of an axis and back."""

    low: float
    high: float
    log: bool = False
    reversed: bool = False
    kind: str = "number"  # number | date | time | name
    names: tuple[str, ...] = ()  # for "name": what stands at 0, 1, 2...

    def __post_init__(self):
        if self.log:
            self._a, self._b = math.log10(self.low), math.log10(self.high)
        else:
            self._a, self._b = self.low, self.high

    def fraction(self, value):
        value = np.asarray(value, float)
        if self.log:
            with np.errstate(all="ignore"):
                value = np.where(value > 0, np.log10(np.where(value > 0, value, 1)), np.nan)
        f = (value - self._a) / (self._b - self._a)
        return 1 - f if self.reversed else f

    def value(self, fraction):
        f = 1 - np.asarray(fraction, float) if self.reversed else np.asarray(fraction, float)
        v = self._a + f * (self._b - self._a)
        return 10**v if self.log else v


def automatic_limits(low: float | None, high: float | None, log: bool, pad: bool = True) -> tuple[float, float]:
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return (1.0, 10.0) if log else (0.0, 1.0)
    if log:
        if low <= 0:
            low = high / 1000 if high > 0 else 1.0
        if high <= low:
            return low / 3, low * 3
        margin = 0.05 * math.log10(high / low) if pad else 0
        return low / 10**margin, high * 10**margin
    if high - low <= 1e-13 * max(abs(low), abs(high)):
        half = abs(low) * 0.1 or 1.0
        return low - half, high + half
    margin = 0.05 * (high - low) if pad else 0
    return low - margin, high + margin


def make_scale(axis, low: float | None, high: float | None, pad: bool = True, kind: str = "number",
               names: tuple[str, ...] = ()) -> Scale:
    """Combine the limits set by the user with those of the data."""
    log = axis.scale == "log" and kind != "name"
    auto = automatic_limits(low, high, log, pad)
    a = axis.min if axis.min is not None and math.isfinite(axis.min) and not (log and axis.min <= 0) else auto[0]
    b = axis.max if axis.max is not None and math.isfinite(axis.max) and not (log and axis.max <= 0) else auto[1]
    flipped = axis.reversed
    if a > b:
        a, b, flipped = b, a, not flipped
    if a == b or (not log and b - a <= 1e-14 * max(abs(a), abs(b))):
        a, b = automatic_limits(a, a, log)
    if log and b / a < 1 + 1e-9:
        a, b = a / 3, a * 3
    return Scale(a, b, log, flipped, kind, names)


def nice_step(raw: float) -> tuple[float, int]:
    """A round step at least as large as ``raw``, and how many minor intervals suit it."""
    power = 10.0 ** math.floor(math.log10(raw))
    for multiple, minor in ((1, 5), (2, 4), (2.5, 5), (5, 5), (10, 5)):
        if raw <= multiple * power * (1 + 1e-9):
            return multiple * power, minor
    return 10 * power, 5


def ticks(scale: Scale, target: int) -> tuple[list[Tick], list[float], int]:
    """Major ticks, minor tick positions, and a power of ten shared by all labels (0: none)."""
    if scale.kind == "name":
        return _name_ticks(scale, max(1, target)), [], 0
    target = max(2, target)
    if scale.log:
        return (*_log_ticks(scale, target), 0)
    known = scale.kind == "time" or scale.kind == "date" and CALENDAR[0] <= scale.low and scale.high <= CALENDAR[1]
    if known and scale.high - scale.low > 0.01:
        return (*_time_ticks(scale, target), 0)
    raw = (scale.high - scale.low) / target
    while True:  # an axis with a single label cannot be read
        step, minor = nice_step(raw)
        first = math.ceil(scale.low / step - 1e-9)
        last = math.floor(scale.high / step + 1e-9)
        if last > first:
            break
        raw = step * 0.49
    values = [k * step for k in range(first, last + 1)]
    small = step / minor
    k0, k1 = math.ceil(scale.low / small - 1e-9), math.floor(scale.high / small + 1e-9)
    minors = [k * small for k in range(k0, k1 + 1) if k % minor]
    top = max((abs(v) for v in values), default=0.0)
    power = 0
    if top:
        lead = math.floor(math.log10(top) + 1e-9)
        if lead >= 5 or lead <= -3:
            power = lead
    places = max(0, -math.floor(math.log10(step / 10.0**power) + 1e-9))
    if round(step / 10.0**power * 10**places, 6) % 1:  # steps of 2.5 need one more digit
        places += 1
    out = []
    for v in values:
        text = f"{v / 10.0**power:.{min(places, 12)}f}"
        if float(text) == 0:
            text = text.lstrip("-")
        out.append(Tick(v, text.replace("-", "−")))
    return out, minors, power


def _name_ticks(scale: Scale, target: int) -> list[Tick]:
    first, last = max(math.ceil(scale.low), 0), min(math.floor(scale.high), len(scale.names) - 1)
    step = max(1, math.ceil((last - first + 1) / target))
    def short(name: str) -> str:
        return name if len(name) <= 80 else name[:79].rstrip("\\") + "…"

    return [Tick(float(k), short(scale.names[k])) for k in range(first, last + 1, step)]


# Steps that suit a clock, in seconds, and how many minor intervals each takes.
_CLOCK_STEPS = ((1, 5), (2, 4), (5, 5), (10, 5), (15, 3), (30, 3), (60, 6), (120, 4), (300, 5), (600, 5), (900, 3), (1800, 3),
                (3600, 6), (7200, 4), (10800, 3), (21600, 6), (43200, 4), (86400, 4))
_YEAR = 365.2425 * 86400
_YEAR_STEPS = ((1, 4), (2, 2), (5, 5), (10, 5), (20, 4), (50, 5), (100, 5), (200, 4), (500, 5), (1000, 5), (5000, 5))


def _time_ticks(scale: Scale, target: int) -> tuple[list[Tick], list[float]]:
    """Ticks at whole seconds, minutes, hours, days, months or years."""
    raw = (scale.high - scale.low) / target
    date = scale.kind == "date"
    if date and raw > 20 * 86400:
        return _calendar_ticks(scale, raw)
    if raw < 1:
        step, minor = nice_step(raw)
    elif raw > 86400:  # days, weeks and so on; long durations count in days too
        days, minor = next(((d, m) for d, m in ((2, 2), (7, 7), (14, 2), (28, 4)) if raw <= d * 86400), (0, 5))
        step = days * 86400.0
        if not date or not days:
            days, minor = nice_step(raw / 86400)
            step = math.ceil(days) * 86400.0
    else:
        step, minor = next((s, m) for s, m in _CLOCK_STEPS if raw <= s)
    start = 4 * 86400 if date and step % (7 * 86400) == 0 else 0  # weeks begin on Monday; 1970 began on a Thursday
    places = len(f"{step:.9f}".rstrip("0").partition(".")[2])

    def multiples(size):
        first, last = math.ceil((scale.low - start) / size - 1e-9), math.floor((scale.high - start) / size + 1e-9)
        return range(first, last + 1)

    out, day = [], None
    for k in multiples(step):
        value = start + k * step
        if not date:
            out.append(Tick(value, format_duration(value, places).replace("-", "−")))
            continue
        moment = to_datetime(value)
        if step >= 86400:
            text = moment.date().isoformat()
        else:  # the hour, and below it the day when it changes
            text = moment.strftime("%H:%M" if step >= 60 else "%H:%M:%S")
            if places:
                text += f"{moment.microsecond / 1e6:.{places}f}"[1:]
            if moment.date() != day:
                day = moment.date()
                text += f"\n{day.isoformat()}"
        out.append(Tick(value, text))
    small = step / minor
    return out, [start + k * small for k in multiples(small) if k % minor]


def _calendar_ticks(scale: Scale, raw: float) -> tuple[list[Tick], list[float]]:
    """Ticks on the first of the month, or of the year."""
    month = _YEAR / 12
    if raw > 6 * month:
        years, minor = next(((y, m) for y, m in _YEAR_STEPS if raw <= y * _YEAR * 1.001), _YEAR_STEPS[-1])
        size, small = 12 * years, 12 * years // minor
    else:
        size, small = next(m for m in (1, 2, 3, 6) if raw <= m * month * 1.001), 1

    def firsts(step: int) -> list[float]:
        low, high = to_datetime(scale.low), to_datetime(scale.high)
        k = (low.year * 12 + low.month - 1) // step * step
        out = []
        while k <= high.year * 12 + high.month - 1 and k // 12 <= 9999:
            if k >= 12:
                value = (datetime(k // 12, k % 12 + 1, 1) - EPOCH) / timedelta(seconds=1)
                if scale.low <= value <= scale.high:
                    out.append(value)
            k += step
        return out

    major = firsts(size)
    ticks_ = [Tick(v, to_datetime(v).strftime("%Y" if size % 12 == 0 else "%Y-%m")) for v in major]
    return ticks_, [v for v in firsts(small) if v not in set(major)]


def _power_label(k: int) -> str:
    return {0: "1", 1: "10"}.get(k, f"10^{{{k}}}".replace("-", "−"))


def _log_ticks(scale: Scale, target: int) -> tuple[list[Tick], list[float]]:
    a, b = math.log10(scale.low), math.log10(scale.high)
    first, last = math.ceil(a - 1e-9), math.floor(b + 1e-9)
    decades = last - first + 1
    if b - a < 1.2:  # hardly a decade: also label 2 and 5, or plain round numbers
        values = [m * 10.0**k for k in range(first - 1, last + 1) for m in (1, 2, 5)]
        values = [v for v in values if scale.low * (1 - 1e-9) <= v <= scale.high * (1 + 1e-9)]
        if len(values) < 2:
            linear, minors, _ = ticks(Scale(scale.low, scale.high), min(target, 4))
            return [Tick(t.value, f"{t.value:.6g}") for t in linear], minors
        majors = [Tick(v, f"{v:.6g}" if 1e-3 <= v < 1e5 else _mantissa_label(v)) for v in values]
    else:
        stride = max(1, math.ceil(decades / target))
        majors = [Tick(10.0**k, _power_label(k)) for k in range(first, last + 1) if k % stride == 0]
        if stride > 1:
            return majors, [10.0**k for k in range(first, last + 1) if k % stride]
    taken = {round(math.log10(t.value), 9) for t in majors}
    minors = [m * 10.0**k for k in range(first - 1, last + 1) for m in range(1, 10)]
    return majors, [v for v in minors if scale.low <= v <= scale.high and round(math.log10(v), 9) not in taken]


def _mantissa_label(v: float) -> str:
    k = math.floor(math.log10(v) + 1e-9)
    m = round(v / 10.0**k)
    return _power_label(k) if m == 1 else f"{m}×{_power_label(k)}"
