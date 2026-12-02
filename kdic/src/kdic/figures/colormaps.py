"""Colour tables and their checks, computed from the colours themselves (spec 004 FR-017, FR-018; D-76b).

Provenance: written by the lane FIG builder from spec 004 FR-017/FR-018 and figkit's rubric (no rainbow maps,
`42:INSPECTION_GUIDE.md:69`; perceptual maps from Crameri, `42:figkit/style.py:115-129`; rules re-implemented);
the tables are cmcrameri 1.9's (`colormaps_data.py`, MIT). Lightness (CIELAB L*) comes from `figures.cvd`.
D-76b: the diverging map is vik as published (positive red-brown, negative blue); the sequential map is batlow.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from kdic.figures import colormaps_data as data
from kdic.figures import cvd

RAINBOW_NAMES = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "turbo", "gist_ncar", "spectral",
                           "prism", "flag", "gist_stern", "brg", "cmrmap"})


@dataclass(frozen=True, eq=False)
class ColourTable:
    name: str
    kind: str                    # "diverging" | "sequential"
    rgb: np.ndarray              # (256, 3) floats in [0, 1], read-only
    source_version: str
    source_sha256: str
    licence: str


def _decode(rows: tuple[str, ...]) -> np.ndarray:
    entries = " ".join(rows).split()
    a = np.array([[int(e[i:i + 4], 16) for i in (0, 4, 8)] for e in entries], dtype=float) / 65535.0
    if a.shape != (256, 3):
        raise ValueError(f"a colour table needs 256 entries, got {a.shape[0]}")
    a.setflags(write=False)
    return a


@functools.cache
def diverging() -> ColourTable:
    return ColourTable("vik", "diverging", _decode(data.VIK), data.SOURCE_VERSION, data.VIK_SHA256, data.LICENCE)


@functools.cache
def sequential() -> ColourTable:
    return ColourTable("batlow", "sequential", _decode(data.BATLOW), data.SOURCE_VERSION, data.BATLOW_SHA256,
                       data.LICENCE)


def table_for(kind: str) -> ColourTable:
    return {"diverging": diverging, "sequential": sequential}[kind]()


def check_name(name: str) -> None:
    """Refuse a rainbow map by its name (42:INSPECTION_GUIDE.md:69)."""
    base = str(name).lower().removesuffix("_r")
    if base in RAINBOW_NAMES:
        raise ValueError(f"{name!r} is a rainbow colour map; K-DIC figures use perceptually uniform maps only")


def lightness(rgb) -> np.ndarray:
    return cvd.rgb_to_lab(np.asarray(rgb, float))[:, 0]


def check_table(rgb, kind: str) -> None:
    """Refuse a table by its lightness profile: a sequential table must rise at every step; a diverging one must
    rise to a light middle and fall after it (the rainbow test by profile, FR-018)."""
    lstar = lightness(rgb)
    steps = np.diff(lstar)
    if kind == "sequential":
        if not np.all(steps > 0):
            raise ValueError("a sequential colour table's lightness must rise at every step")
        return
    mid = len(lstar) // 2
    peak = int(np.argmax(lstar))
    if not (abs(peak - mid) <= len(lstar) // 16 and np.all(steps[: peak - 8] > 0) and np.all(steps[peak + 8:] < 0)):
        raise ValueError("a diverging colour table's lightness must rise to a light middle and fall after it")


def mpl_colormap(table: ColourTable):
    from matplotlib.colors import ListedColormap  # noqa: PLC0415  (matplotlib only inside a figure call)
    cmap = ListedColormap(np.asarray(table.rgb), name=f"kdic_{table.name}")
    return cmap


def colour_of(table: ColourTable, value: float, limit_low: float, limit_high: float) -> np.ndarray:
    """The table entry a value maps to (matplotlib's rule for a 256-entry listed map with a linear norm)."""
    t = (np.asarray(value, float) - limit_low) / (limit_high - limit_low)
    idx = np.clip(np.floor(np.nan_to_num(t, nan=0.5) * 256), 0, 255).astype(int)
    return np.asarray(table.rgb)[idx]
