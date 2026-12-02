# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The colour scale of the Results view (LR1.0 P5, D-78; D-76b, D-79b; spec 004 FR-014, FR-015, FR-017).

Signed quantities (u, v, exx, eyy, exy) are drawn with Crameri vik as published (positive red-brown, negative blue);
the others (sigma_u, sigma_v, ZNCC, status) with the one magnitude map `MAGNITUDE_MAP`, batlow (the author's D-79b;
the brief named viridis). The figure generator uses the same two tables (`colormaps_data.py`), so screen and figures
agree. Four limit modes: per-frame (this image's valid points), series-wide (every image's), symmetric about 0 (-L to
+L, L the largest |value| over the series) and manual (typed). Limits come from valid points only, in the engine's
units, and never change a value: a point beyond them takes the end colour and is counted. Colour is display only.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from kdic_gui.screens.analyse.model import colormaps_data as data

DIVERGING_MAP = "vik"         # D-76b: vik as published, positive red-brown, negative blue
MAGNITUDE_MAP = "batlow"      # D-79b (author, 2026-10-26): batlow, as the figures; the brief had named viridis
SIGNED = ("u", "v", "exx", "eyy", "exy")
MODES = ("per-frame", "series-wide", "symmetric about 0", "manual")
TINY = 1e-12                  # the width given to a constant field, so that it can be drawn ...
RELATIVE_TINY = 1e-15         # ... or this part of its value when wider: hi + TINY == hi from |hi| = 16384 on
TABLES_SHA256 = "b25020dc5248a8e4115ccf31221571c8065be953ac508e5552b70d07f7c07bb1"   # VIK, then BATLOW, lines
MAPS_TEXT = (f"vik and batlow: Crameri, {data.SOURCE_VERSION} ({data.LICENCE}); vik as published, positive red-brown, "
             "negative blue; points beyond the limits take the end colours (colour mapping only, no value changed)")
_TABLES = {"vik": data.VIK, "batlow": data.BATLOW}


class LimitsRefused(ValueError):
    """Manual limits that cannot be drawn."""


def map_for(key: str) -> str:
    return DIVERGING_MAP if key in SIGNED else MAGNITUDE_MAP


def default_mode(key: str) -> str:
    """Symmetric about 0 for a signed quantity (one scale for the run, D-76e), series-wide for the others."""
    return "symmetric about 0" if key in SIGNED else "series-wide"


@functools.cache
def table(name: str) -> np.ndarray:
    """The 256 RGB entries (floats in [0, 1], read-only) of a map of this build."""
    if name not in _TABLES:
        raise ValueError(f"no colour map {name!r} in this build; the maps are {tuple(_TABLES)}")
    entries = " ".join(_TABLES[name]).split()
    rgb = np.array([[int(e[i:i + 4], 16) for i in (0, 4, 8)] for e in entries], dtype=float) / 65535.0
    rgb.setflags(write=False)
    return rgb


def span(values, mode: str) -> tuple[float, float]:
    """The drawable range of these values (NaN ignored) in an automatic mode."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    if mode == "symmetric about 0":
        big = float(np.max(np.abs(v))) or TINY
        return -big, big
    lo, hi = float(v.min()), float(v.max())
    return (lo, hi + max(TINY, abs(hi) * RELATIVE_TINY)) if hi == lo else (lo, hi)


def limits(fields, key: str, k: int, mode: str, manual: tuple[float, float] | None = None) -> tuple[float, float]:
    """The colour limits of quantity `key` on image k, in the engine's units (failed points are NaN, so never count)."""
    if mode not in MODES:
        raise ValueError(f"colour mode {mode!r} is not one of {MODES}")
    if mode == "manual":
        if manual is None:
            raise LimitsRefused("manual limits: type the low limit and the high limit first")
        return manual
    if mode == "per-frame":
        return span(fields.values(key, k), mode)
    return span(np.concatenate([fields.values(key, j) for j in range(fields.n_frames)]), mode)


def check_manual(low, high) -> tuple[float, float]:
    """Typed limits as numbers: both finite and low below high, or refused in words."""
    try:
        lo, hi = float(low), float(high)
    except (TypeError, ValueError):
        lo = hi = math.nan
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise LimitsRefused(f"the low limit must be a number below the high limit (got {low!r} and {high!r})")
    return lo, hi


def saturated(values, failed, levels: tuple[float, float]) -> int:
    """How many valid points lie beyond the limits (drawn in the end colours)."""
    v = np.asarray(values, dtype=float)[~np.asarray(failed, dtype=bool)]
    v = v[np.isfinite(v)]
    return int(((v < levels[0]) | (v > levels[1])).sum())


def shown_limits(fields, key: str, k: int, mode: str, units, manual: tuple[float, float] | None = None):
    """The limits in the shown units; manual limits are given in the shown units already (as typed)."""
    if mode == "manual":
        return limits(fields, key, k, mode, manual)
    f = fields.factor(key, units)
    lo, hi = limits(fields, key, k, mode)
    return lo * f, hi * f


def colour_metadata(fields, units, modes: dict, manual: dict, k: int) -> dict[str, str]:
    """The export's colour lines: per quantity (not status), the map, the mode and the limits in the shown units
    (`manual`: key -> limits in the shown units)."""
    out = {"colour_maps": MAPS_TEXT}
    for q in fields.quantities():
        if q.kind == "code":
            continue
        mode = modes.get(q.key, default_mode(q.key))
        lo, hi = shown_limits(fields, q.key, k, mode, units, manual.get(q.key))
        where = f" (image {k + 1})" if mode == "per-frame" else ""
        out[f"colour {fields.title(q.key, units)}"] = (f"{map_for(q.key)}; {mode}; limits {lo!r}, {hi!r} "
                                                       f"{units.unit(q.kind, q.unit)}{where}")
    return out
