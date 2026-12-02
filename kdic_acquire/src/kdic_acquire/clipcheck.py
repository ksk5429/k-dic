"""Clipping per colour channel of a colour-filter mosaic (X2-GLARE, D-167f): which photosites sit at or near the
camera's white level, counted channel by channel (R, G1, G2, B) and cell by cell.

Why per channel: a colour clips alone. On the 11 Nov 2026 records (blue TPU, glare) the green photosites clipped on
6.8 to 8.5 % of the specimen, blue on 0.8 to 2.1 %, red on none, and no 2 x 2 cell had all four photosites clipped.
A test that counts a cell only when all four clip ("no clipping at full scale") therefore passed images whose green
channel was clipped, and the analysis then flagged those cells.

The rule is the analysis reader's: a photosite is flagged at or above white - NEAR_FRACTION x (white - black) of its
own channel (kdic.io.raw_arw, SATURATION_NEAR_FRACTION; a test keeps the two numbers equal). numpy only, no K-DIC
engine import: a kit script may import this module on its own.

Coordinates: one cell per 2 x 2 photosites, cell (row i, column j) = photosites (2i..2i+1, 2j..2j+1), which is the
analysis image's pixel grid for an a7 II RAW. A region is (x, y, width, height) in cells.
"""
from __future__ import annotations

import numpy as np

NEAR_FRACTION = 0.02  # [prop] the analysis reader's S7r.saturation_near_fraction
CHANNELS = ("R", "G1", "G2", "B")  # the cell's photosites in reading order: (0, 0), (0, 1), (1, 0), (1, 1)
COLOURS = {"red": (0,), "green": (1, 2), "blue": (3,)}
CLIP_LIMIT = 0.01  # [prop] the clipping test is met below this share of cells with a flagged photosite


def thresholds(black, white, near: float = NEAR_FRACTION) -> tuple[float, ...]:
    """Per channel, in raw DN: white - near x (white - black)."""
    return tuple(float(w) - near * (float(w) - float(b)) for b, w in zip(black, white, strict=True))


def planes(mosaic) -> np.ndarray:
    """The mosaic's four channel planes, shape (4, rows / 2, columns / 2), in CHANNELS order (views, no copy)."""
    m = np.asarray(mosaic)
    if m.ndim != 2 or m.shape[0] % 2 or m.shape[1] % 2 or not m.size:
        raise ValueError(f"the mosaic {m.shape} is not made of whole 2 x 2 cells")
    return np.stack([m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2]])


def window(region, shape) -> tuple[slice, slice]:
    """The (rows, columns) slices of a region (x, y, width, height) inside an image of ``shape``; the whole image for
    None. A region that is empty or leaves the image is a ValueError that says so."""
    rows, cols = int(shape[-2]), int(shape[-1])
    if region is None:
        return slice(0, rows), slice(0, cols)
    try:
        x, y, w, h = (int(v) for v in region)
    except (TypeError, ValueError):
        raise ValueError(f"a region is x, y, width, height (four whole numbers), got {region!r}") from None
    if w < 1 or h < 1 or x < 0 or y < 0 or x + w > cols or y + h > rows:
        raise ValueError(f"the region x {x}, y {y}, {w} x {h} does not lie inside the {cols} x {rows} image")
    return slice(y, y + h), slice(x, x + w)


def flagged(channel_planes, black, white, near: float = NEAR_FRACTION) -> np.ndarray:
    """Photosites at or above their channel's threshold: bool, the shape of ``channel_planes`` (channels first)."""
    p = np.asarray(channel_planes)
    thr = thresholds(black, white, near)
    if len(thr) != p.shape[0]:
        raise ValueError(f"{p.shape[0]} channel planes need {p.shape[0]} black and white levels, got {len(thr)}")
    return np.stack([p[c] >= thr[c] for c in range(p.shape[0])])


def shares(flags, region=None) -> dict:
    """Shares of the cells of ``region`` (all cells for None) from a (4, rows, columns) flag array: per channel, per
    colour (green: either green photosite), ``any`` (one photosite or more) and ``all4`` (the whole cell)."""
    f = np.asarray(flags, dtype=bool)
    if f.ndim != 3 or f.shape[0] != 4:
        raise ValueError(f"the flags of a mosaic are (4, rows, columns), got {f.shape}")
    rs, cs = window(region, f.shape)
    f = f[:, rs, cs]
    n = int(f[0].size)
    per_colour = {name: float(np.mean(f[list(idx)].any(axis=0))) for name, idx in COLOURS.items()}
    return {"cells": n, "channels": {c: float(np.mean(f[i])) for i, c in enumerate(CHANNELS)},
            "colours": per_colour, "any": float(np.mean(f.any(axis=0))), "all4": float(np.mean(f.all(axis=0))),
            "worst_colour": max(per_colour, key=per_colour.get)}


def clipping_test(mosaic, black, white, region=None, limit: float = CLIP_LIMIT) -> dict:
    """The per-channel clipping test of a mosaic: ``met`` is True when fewer than ``limit`` of the region's cells
    hold a flagged photosite of any colour. ``black`` and ``white`` are per cell position (R, G1, G2, B), as the
    analysis reader's ``black_level`` and ``camera_white_level``. The result also carries ``all4``, the share the
    old whole-cell test saw, and one line of text."""
    s = shares(flagged(planes(mosaic), black, white), region)
    met = s["any"] < limit
    worst = s["worst_colour"]
    pc = {name: f"{100 * share:.1f} %" for name, share in s["colours"].items()}
    text = (f"clipping per colour channel: {'met' if met else 'NOT met'}: {worst} is at or near the white level on "
            f"{pc[worst]} of the checked area (red {pc['red']}, green {pc['green']}, blue {pc['blue']}; cells with "
            f"all four photosites clipped: {100 * s['all4']:.1f} %; limit: under {100 * limit:g} % of cells with any "
            "clipped photosite)")
    return dict(s, met=met, limit=limit, near_fraction=NEAR_FRACTION, text=text)
