"""Text of figures: x^2, x_{max}, \\alpha, *italic*. Laid out and painted with Qt."""

from __future__ import annotations

import re
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QFont, QFontMetricsF, QPainter

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ",
    "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "pm": "±", "times": "×", "cdot": "·", "deg": "°", "degree": "°", "infty": "∞", "approx": "≈", "le": "≤",
    "ge": "≥", "ne": "≠", "propto": "∝", "sqrt": "√", "partial": "∂", "int": "∫", "sum": "∑", "hbar": "ħ",
    "angstrom": "Å", "rightarrow": "→", "leftarrow": "←", "parallel": "∥", "perp": "⊥",
}
GREEK = {k for k, v in SYMBOLS.items() if "Α" <= v <= "ω"}
_ESCAPABLE = "_^*\\{}"


@dataclass(frozen=True)
class Run:
    text: str
    level: int = 0  # 1 superscript, -1 subscript
    italic: bool = False


def parse(text: str) -> list[Run]:
    runs: list[Run] = []
    buffer = ""
    italic = False
    i = 0

    def flush():
        nonlocal buffer
        if buffer:
            runs.append(Run(buffer, 0, italic))
            buffer = ""

    while i < len(text):
        ch = text[i]
        if ch == "\\":
            match = re.match(r"\\([A-Za-z]+)", text[i:])
            if match and match.group(1) in SYMBOLS:
                buffer += SYMBOLS[match.group(1)]
                i += len(match.group(0))
                continue
            if i + 1 < len(text) and text[i + 1] in _ESCAPABLE:
                buffer += text[i + 1]
                i += 2
                continue
        elif ch in "^_" and i + 1 < len(text):
            body, end = _script(text, i + 1)
            if body:
                flush()
                inner = "".join(r.text for r in parse(body))
                runs.append(Run(inner, 1 if ch == "^" else -1, italic))
                i = end
                continue
        elif ch == "*" and (italic or re.match(r"\*[^*\s][^*]*\*", text[i:])):
            flush()
            italic = not italic
            i += 1
            continue
        buffer += ch
        i += 1
    flush()
    return runs


def _script(text: str, start: int) -> tuple[str, int]:
    if text[start] == "{":
        depth = 0
        for j in range(start, len(text)):
            depth += (text[j] == "{") - (text[j] == "}")
            if depth == 0:
                return text[start + 1 : j], j + 1
        return "", start
    match = re.match(r"\\[A-Za-z]+|[+\-−]?\w+|\*", text[start:])
    return (match.group(0), start + len(match.group(0))) if match else ("", start)


def escape(name: str) -> str:
    """Prepare a column name for a figure: V_in becomes V with a subscript, my_data_file stays."""
    if re.fullmatch(r"\\?[^\W\d_]{1,7}_[A-Za-z0-9]{1,5}", name):
        base, sub = name.split("_")
        return f"\\{base}_{{{sub}}}" if base in GREEK else f"{base}_{{{sub}}}"
    if name in GREEK:
        return "\\" + name
    return literal(name)


def literal(text: str) -> str:
    """Markup that shows ``text`` as it is."""
    return re.sub(r"([_^*{}])", r"\\\1", text.replace("\\", "\\\\"))


_RAISED = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")


def plain(text: str) -> str:
    """The text without formatting; powers stay readable: "T²", "e^(-x/τ)"."""
    out = ""
    for r in parse(text):
        if r.level != 1:
            out += r.text
        elif all(ord(c) in _RAISED for c in r.text):
            out += r.text.translate(_RAISED)
        else:
            out += f"^{r.text}" if len(r.text) == 1 else f"^({r.text})"
    return out


@dataclass
class TextBlock:
    """Laid-out text. Sizes are in device units; y grows downwards."""

    lines: list[list[tuple[Run, float, QFont]]]
    widths: list[float]
    line_height: float
    ascent: float

    @property
    def width(self) -> float:
        return max(self.widths, default=0.0)

    @property
    def height(self) -> float:
        return self.line_height * len(self.lines)

    def draw(self, painter: QPainter, x: float, y: float, align: float = 0.0) -> None:
        """Paint with the top-left corner at (x, y). ``align`` 0.5 centres lines, 1 right-aligns."""
        size = self.ascent
        for i, line in enumerate(self.lines):
            left = x + align * (self.width - self.widths[i])
            base = y + self.ascent + i * self.line_height
            for run, offset, font in line:
                painter.setFont(font)
                shift = -0.42 * size if run.level > 0 else 0.18 * size if run.level < 0 else 0.0
                painter.drawText(QPointF(left + offset, base + shift), run.text)

    def rect(self, x: float, y: float) -> QRectF:
        return QRectF(x, y, self.width, self.height)


def make_font(family: str, pixels: float, italic: bool = False, bold: bool = False) -> QFont:
    # Fonts take whole pixel sizes. Figures are laid out in units of 1/20 point and scaled by
    # the painter, so the rounding never shows.
    font = QFont([family, "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"])
    font.setPixelSize(max(1, round(pixels)))
    font.setItalic(italic)
    font.setBold(bold)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def layout(text: str, family: str, pixels: float, bold: bool = False) -> TextBlock:
    base = QFontMetricsF(make_font(family, pixels, bold=bold))
    lines, widths = [], []
    for raw in text.split("\n"):
        x, line = 0.0, []
        previous: tuple[int, float, float] | None = None  # level, start, end of the last script
        for run in parse(raw):
            font = make_font(family, pixels * (0.7 if run.level else 1.0), run.italic, bold)
            width = QFontMetricsF(font).horizontalAdvance(run.text)
            start = x
            if previous and run.level and run.level == -previous[0]:
                start = previous[1]  # stack a subscript under a superscript
            line.append((run, start, font))
            x = max(x, start + width)
            previous = (run.level, start, x) if run.level else None
        lines.append(line)
        widths.append(x)
    return TextBlock(lines, widths, base.height() * 1.08, base.ascent())
