"""The one line-cut rule of K-DIC (spec 004 FR-024, FR-025): the points within half the run's step (for a band, the step
the segment crosses: `half_step`) of a segment, in order along it, with their own values; a failed point is a gap,
never an interpolated value.

Provenance: written by the lane FIG builder from spec 004 FR-024 and FR-025; the selection is the Analyse screen's
rule (`kdic_gui/.../model/fields.py:141-156`, K-DIC's own BSD-3 code, re-implemented here) with the half-width set to
half the run's step, where the screen derives it from the smallest gap between distinct x values (`:151-153`). The
screen calls this module later (plan C5), which closes FR-025's two known differences. Pure numpy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS_PX = 1e-9                   # the screen's rounding allowance (model/fields.py:154); SFIG.cut_half_width_eps_px


@dataclass(frozen=True)
class LineCut:
    index: np.ndarray        # the points the line takes, in order along it
    distance: np.ndarray     # px from the line's start, along it
    values: np.ndarray       # the run's own values there; NaN (a gap) at a failed point
    p0: tuple[float, float]
    p1: tuple[float, float]
    half_width: float


def line_cut(x, y, values, p0, p1, half_width: float) -> LineCut:
    """The points within `half_width` (+ EPS_PX) of the segment p0-p1, ordered by their distance along it."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0, y0 = map(float, p0)
    dx, dy = float(p1[0]) - x0, float(p1[1]) - y0
    length = float(np.hypot(dx, dy))
    if length == 0:
        raise ValueError("a line cut needs two distinct points")
    ux, uy = dx / length, dy / length
    rx, ry = x - x0, y - y0
    along, across = rx * ux + ry * uy, np.abs(-rx * uy + ry * ux)
    pick = np.flatnonzero((across <= half_width + EPS_PX) & (along >= 0) & (along <= length))
    order = pick[np.argsort(along[pick], kind="stable")]
    vals = np.asarray(values, float)[order]
    return LineCut(order, along[order], vals, (x0, y0), (float(p1[0]), float(p1[1])), float(half_width))


def with_missing_nodes(cut: LineCut, node_x, node_y) -> tuple[np.ndarray, np.ndarray]:
    """The cut as drawn (FR-024; a missing point is never interpolated over): the cut's points in order along the
    line, and a gap at every lattice node without a point (`node_x`, `node_y`) that the same rule takes, so no curve
    or band joins two points across such a node. Returns (distance, position): position indexes the cut's points,
    -1 at a node without one. The plotted data keep the cut's points only."""
    miss = line_cut(node_x, node_y, np.zeros(np.size(node_x)), cut.p0, cut.p1, cut.half_width)
    dist = np.concatenate([cut.distance, miss.distance])
    pos = np.concatenate([np.arange(cut.distance.size), np.full(miss.distance.size, -1)])
    order = np.argsort(dist, kind="stable")              # at equal distance the point comes first, then the gap
    return dist[order], pos[order]


def drawn_values(values, pos: np.ndarray) -> np.ndarray:
    """The values at the drawn positions of `with_missing_nodes`: NaN (a gap) where no point is."""
    out = np.full(pos.size, np.nan)
    out[pos >= 0] = np.asarray(values, float)[pos[pos >= 0]]
    return out


def half_step(points, line) -> tuple[float, str]:
    """The cut's half-width (row A7) and its source in words: half the step between the lattice lines the cut
    crosses. A lattice's rows and columns are both the run's step apart. A band's columns are its step apart and its
    rows 1 px apart (core/grid.py), so a steep cut (|dy| > |dx|: it crosses the columns) takes half the column step
    and any other cut half the row step: a line between two columns takes the points beside it, and a line along a
    band takes one row (FIG-A3, lead ruling 84 (b))."""
    if points.kind != "band" or points.spacing == 1:
        return points.spacing / 2, "half the run's step (row A7)"
    (x0, y0), (x1, y1) = line
    if abs(y1 - y0) > abs(x1 - x0):
        return points.spacing / 2, "half the band's column step (row A7; the line crosses its columns)"
    return 0.5, "half the band's row step (row A7; the line crosses its rows)"


def _nearest_node(nodes: np.ndarray, target: float) -> float:
    """The node nearest `target`; a tie goes to the smaller coordinate."""
    d = np.abs(nodes - target)
    return float(nodes[np.flatnonzero(d == d.min())[0]])


def default_lines(x, y, valid) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
    """(horizontal, vertical) lines through the lattice node nearest the median position of the valid points
    (all points when none is valid); each runs from the smallest to the largest coordinate of the run's points on
    that row or column (FR-024)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.asarray(valid, bool)
    if not ok.any():
        ok = np.ones_like(ok)
    xs, ys = np.unique(x), np.unique(y)
    cx, cy = _nearest_node(xs, float(np.median(x[ok]))), _nearest_node(ys, float(np.median(y[ok])))
    row, col = x[y == cy], y[x == cx]
    horizontal = ((float(row.min()), cy), (float(row.max()), cy))
    vertical = ((cx, float(col.min())), (cx, float(col.max())))
    return horizontal, vertical


def degenerate(line) -> bool:
    (x0, y0), (x1, y1) = line
    return (x0, y0) == (x1, y1)
