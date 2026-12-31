"""Colours of figures: the series palette and the colour maps for matrices."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Checked for colour-vision deficiency on neighbouring series, on white and on dark.
PALETTE_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PALETTE_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

INK = {False: "#1a1a1a", True: "#e6e8ea"}
PAPER = {False: "#ffffff", True: "#191c1f"}
GRID = {False: "#e3e5e8", True: "#33383d"}
MUTED = {False: "#b4b8bd", True: "#5a6067"}


def resolve(color: str, dark: bool = False) -> str:
    """'c1'..'c8' or 'ink' to a hex value for the paper in use."""
    if color == "ink":
        return INK[dark]
    if len(color) == 2 and color[0] == "c" and color[1] in "12345678":
        return (PALETTE_DARK if dark else PALETTE_LIGHT)[int(color[1]) - 1]
    return color if color.startswith("#") and len(color) in (7, 9) else INK[dark]


_STOPS = {
    "viridis": "440154 482878 3e4989 31688e 26828e 1f9e89 35b779 6ece58 b5de2b fde725",
    "magma": "000004 180f3d 440f76 721f81 9e2f7f cd4071 f1605d fd9668 feca8d fcfdbf",
    "cividis": "00224e 123570 3b496c 575d6d 707173 8a8678 a59c74 c3b369 e1cc55 fee838",
    "blues": "f4f9ff cce3fd 9dc8f7 6aabf1 338ced 2370cd 1757ac 0e3d7e",
    "gray": "000000 ffffff",
    "blue-red": "0f4a96 2370cd 6aabf1 b6d5f8 efefef f7c1c0 ec8584 dc3c3d 8f1d22",
}
COLORMAPS = list(_STOPS)


@lru_cache(maxsize=16)
def colormap(name: str) -> np.ndarray:
    """256 RGB rows. A leading '-' reverses the map."""
    stops = _STOPS.get(name.lstrip("-"), _STOPS["viridis"]).split()
    rgb = np.array([[int(s[i : i + 2], 16) for i in (0, 2, 4)] for s in stops], float)
    at = np.linspace(0, 1, len(stops))
    grid = np.linspace(0, 1, 256)
    table = np.column_stack([np.interp(grid, at, rgb[:, k]) for k in range(3)]).round().astype(np.uint8)
    return table[::-1] if name.startswith("-") else table
