"""Axis transforms, automatic limits and tick marks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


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


def make_scale(axis, low: float | None, high: float | None, pad: bool = True) -> Scale:
    """Combine the limits set by the user with those of the data."""
    log = axis.scale == "log"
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
    return Scale(a, b, log, flipped)


def nice_step(raw: float) -> tuple[float, int]:
    """A round step at least as large as ``raw``, and how many minor intervals suit it."""
    power = 10.0 ** math.floor(math.log10(raw))
    for multiple, minor in ((1, 5), (2, 4), (2.5, 5), (5, 5), (10, 5)):
        if raw <= multiple * power * (1 + 1e-9):
            return multiple * power, minor
    return 10 * power, 5


def ticks(scale: Scale, target: int) -> tuple[list[Tick], list[float], int]:
    """Major ticks, minor tick positions, and a power of ten shared by all labels (0: none)."""
    target = max(2, target)
    if scale.log:
        return (*_log_ticks(scale, target), 0)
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
