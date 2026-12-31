"""Reading and writing numbers the way people in a lab write them."""

from __future__ import annotations

import math
import re

SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def parse_number(text: str) -> float | None:
    """Read a number written with a decimal point or a decimal comma. None if it is not one."""
    s = text.strip().replace("−", "-").replace("\u00a0", "").replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:  # the last separator is the decimal one
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif s.count(",") == 1:
        s = s.replace(",", ".")
    elif "," in s:
        s = s.replace(",", "")
    s = re.sub(r"[·×x*]10\^?", "e", s) if re.search(r"[·×x*]10", s) else s
    s = re.sub(r"^([+-]?[\d.]+)[dD]([+-]?\d+)$", r"\1e\2", s)
    if "_" in s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def format_number(value: float, digits: int = 6) -> str:
    if value is None or math.isnan(value):
        return "—"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return f"{value:.{digits}g}"


def _exponent(value: float) -> int:
    return math.floor(math.log10(abs(value)))


def rounded_pair(value: float, sigma: float, digits: int = 2) -> tuple[str, str, int]:
    """Value and uncertainty rounded together: (value, uncertainty, power of ten)."""
    exp_sigma = _exponent(float(f"{sigma:.{digits - 1}e}"))
    lead = max(_exponent(value), exp_sigma) if value else exp_sigma
    power = 0 if -4 < lead < 6 and not (exp_sigma - digits + 1 > 0) else lead
    places = max(0, digits - 1 - (exp_sigma - power))
    scale = 10.0**power
    return f"{value / scale:.{places}f}", f"{sigma / scale:.{places}f}", power


def format_measure(value: float, sigma: float | None, unit: str = "", digits: int = 2,
                   markup: bool = False) -> str:
    """'(1.234 ± 0.056) × 10³ V'. With ``markup`` powers use figure markup (10^{3})."""
    tail = f" {unit}" if unit else ""
    if sigma is None or not math.isfinite(sigma) or sigma <= 0 or not math.isfinite(value):
        return format_number(value) + tail
    v, s, power = rounded_pair(value, sigma, digits)
    if power:
        exponent = f"10^{{{power}}}" if markup else "10" + str(power).translate(SUPERSCRIPT)
        return f"({v} ± {s}) × {exponent}{tail}"
    return f"({v} ± {s}){tail}" if unit else f"{v} ± {s}"
