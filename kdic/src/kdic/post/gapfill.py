"""Optional gap filling for display: a filled value is INTERPOLATED and is never a measurement (RQ6 (c); D-166).

Provenance: written by the TRAIN8 RQ6 builder from D-166 ("nothing doubtful is presented as good") and KR-024 ("no
field value is written for a failed point"); the fit is `metrology.local_plane`; no oracle or third-party code.

A map with holes is hard to read, so a display may ask for the holes to be filled. The rule that keeps this honest:
- the fill is a separate pair of arrays (`u_fill`, `v_fill`), NaN everywhere except at the filled nodes; the
  measured arrays are never touched, so KR-024 holds for them and no export can mistake a filled value for a
  measured one;
- every filled node carries `PostFlag.INTERPOLATED`;
- a node is filled only where it has no usable measured value (weight 0: a failed point, or an OUTLIER, which keeps
  its own measured value beside the filled one) and is not a barrier (no material there);
- the filled value is the value at the node of the weighted least-squares plane through the usable MEASURED points
  of its (2m + 1)^2 window (default m = 2), at least `MIN_POINTS` of them, not on one line, reached without
  crossing a barrier. One pass only: a filled value never serves as a neighbour, so a hole wider than the window
  stays empty in its middle rather than being covered by values extrapolated from values;
- `factor`: the standard deviation of the filled value per unit standard deviation of a weight-1 point (the fit's
  own random part; an interpolation error of a field that is not a plane over the window is not in it).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kdic.metrology.local_plane import plane_fits
from kdic.post.quality import PostFlag

MIN_POINTS = 5                   # [prop] as the robust strain's minimum (metrology/strain_robust.py)
HALF_WIDTH = 2
STATEMENT = ("display only: a filled value is the plane of the measured neighbours at that node, flagged "
             "INTERPOLATED, kept in arrays of its own and never written as a measurement")


@dataclass(frozen=True, eq=False)
class GridFill:
    """`u_fill`, `v_fill` (NaN except at filled nodes), `interpolated`, `factor` and `post_flags` (INTERPOLATED)."""

    u_fill: np.ndarray
    v_fill: np.ndarray
    interpolated: np.ndarray
    factor: np.ndarray
    post_flags: np.ndarray
    half_width: int
    min_points: int


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def fill_gaps(u, v, weight, *, half_width: int = HALF_WIDTH, min_points: int = MIN_POINTS, barrier=None) -> GridFill:
    """Fill the nodes of weight 0 of u, v ((ny, nx) or (F, ny, nx)) from the measured points around them. `weight`
    >= 0 marks the usable measured points (and weighs them); `barrier`: nodes no fill may cross or fill."""
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if u.shape != v.shape or u.ndim not in (2, 3):
        raise ValueError(f"u and v must share one shape (ny, nx) or (F, ny, nx), got {u.shape} and {v.shape}")
    shape = u.shape
    w = np.where(np.isfinite(u) & np.isfinite(v), np.broadcast_to(np.asarray(weight, dtype=float), shape), 0.0)
    bar = None if barrier is None else np.broadcast_to(np.asarray(barrier, dtype=bool), shape)
    fr = lambda a: a.reshape((-1,) + shape[-2:])  # noqa: E731
    u_fill, v_fill, factor = (np.full(fr(u).shape, np.nan) for _ in range(3))
    done = np.zeros(fr(u).shape, bool)
    for k in range(fr(u).shape[0]):
        fb = None if bar is None else fr(bar)[k]
        fit = plane_fits({"u": fr(u)[k], "v": fr(v)[k]}, fr(w)[k], half_width=half_width, min_points=min_points,
                         barrier=fb)
        take = fit.ok & (fr(w)[k] == 0)        # a barrier node reaches no point (local_plane), so it has no fit
        u_fill[k][take], v_fill[k][take] = fit.value["u"][take], fit.value["v"][take]
        with np.errstate(invalid="ignore"):
            factor[k][take] = np.sqrt(fit.var_0[take])
        done[k] = take
    flags = np.where(done, int(PostFlag.INTERPOLATED), 0).astype(np.uint16)
    return GridFill(_ro(u_fill.reshape(shape)), _ro(v_fill.reshape(shape)), _ro(done.reshape(shape)),
                    _ro(factor.reshape(shape)), _ro(flags.reshape(shape)), int(half_width), int(min_points))
