"""The B-spline of an image on a regular pixel grid, on the thread budget (TRAIN8 unit X6-PERF; KR-030, KR-044).

Provenance: written by the X6-PERF builder (11 Nov 2026) from `kdic.image.bspline._evaluate` (S5), whose arithmetic it
repeats point by point; no third-party code.

`BSplineImage.values_and_gradients` on a whole frame (the reference tables of `core.subset.ReferenceTables`, the
half-pixel table of `core.accept.half_pixel_error`) built two coordinate images, their flattened copies and three
outputs, and ran one serial loop that computed the 2 (n + 1) tap weights again at every pixel. On a grid the weights
of a column depend on the column alone and those of a row on the row alone, so `spline_on_grid` computes them once
per column and per row with the same `_weights` call on the same coordinate, and then forms each pixel's sums in
`_evaluate`'s order (rows of taps outside, columns inside, value and x derivative per tap row, then the three outer
sums). Every pixel therefore gets the same floating-point operations in the same order: the result equals
`values_and_gradients` on the same grid bit for bit (test_x6_grid_eval), whatever the thread count, because each
pixel is computed by one thread from read-only inputs (KR-044). Only the "correct" tap rule is served; the compat
rule keeps its own evaluator (`kdic.image.compat_taps`).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from kdic.image import frame_cache
from kdic.image.bspline import DEGREES, _mirror, _weights


@njit(nogil=True, parallel=True, cache=True)
def _grid(coeffs, degree, ox, oy, grad, out_v, out_gx, out_gy):
    """out_v[r, c] (and with grad out_gx, out_gy) = the spline at x = c + ox, y = r + oy; `_evaluate`'s sums."""
    h, w = coeffs.shape
    rows, cols = out_v.shape
    m = degree + 1
    half = degree // 2
    wxs = np.empty((cols, m))
    dxs = np.empty((cols, m))
    ixs = np.empty((cols, m), np.int64)
    for c in range(cols):
        x = c + ox
        sx = int(math.floor(x)) - half
        _weights(x, sx, degree, wxs[c], dxs[c])
        for j in range(m):
            ixs[c, j] = _mirror(sx + j, w)
    wys = np.empty((rows, m))
    dys = np.empty((rows, m))
    iys = np.empty((rows, m), np.int64)
    for r in range(rows):
        y = r + oy
        sy = int(math.floor(y)) - half
        _weights(y, sy, degree, wys[r], dys[r])
        for i in range(m):
            iys[r, i] = _mirror(sy + i, h)
    for r in prange(rows):
        for c in range(cols):
            v = 0.0
            gx = 0.0
            gy = 0.0
            for i in range(m):
                row = iys[r, i]
                rv = 0.0
                rd = 0.0
                for j in range(m):
                    k = coeffs[row, ixs[c, j]]
                    rv += wxs[c, j] * k
                    if grad:
                        rd += dxs[c, j] * k
                v += wys[r, i] * rv
                if grad:
                    gx += wys[r, i] * rd
                    gy += dys[r, i] * rv
            out_v[r, c] = v
            if grad:
                out_gx[r, c] = gx
                out_gy[r, c] = gy


def spline_on_grid(coeffs, degree: int, *, offset: tuple[float, float] = (0.0, 0.0), shape=None,
                   gradients: bool = True):
    """(f, df/dx, df/dy) of the degree-`degree` spline with coefficients `coeffs` ("correct" tap rule, whole-sample
    mirror) at x = c + offset[0], y = r + offset[1] for r, c over `shape` (rows, columns; None: the coefficients'
    shape): float64 arrays equal, bit for bit, to `BSplineImage(coeffs, degree).values_and_gradients` on that grid.
    gradients=False computes the values only and returns (f, None, None). The threads are the run's
    (`frame_cache.threads()`: the active scope's, else numba's), and the kernel is launched under the one-launch
    lock of `core.drivers.launch`."""
    if isinstance(degree, bool) or degree not in DEGREES:
        raise ValueError(f"B-spline degree must be one of {DEGREES}, got {degree!r}")
    c = np.ascontiguousarray(coeffs, dtype=np.float64)
    if c.ndim != 2 or c.size == 0:
        raise ValueError(f"coefficients must be a non-empty 2-D array, got shape {c.shape}")
    rows, cols = c.shape if shape is None else (int(shape[0]), int(shape[1]))
    ox, oy = float(offset[0]), float(offset[1])
    if rows < 0 or cols < 0 or not (math.isfinite(ox) and math.isfinite(oy)):
        raise ValueError(f"the grid must have a shape >= 0 and a finite offset, got {shape!r}, {offset!r}")
    v = np.empty((rows, cols))
    gx, gy = (np.empty((rows, cols)), np.empty((rows, cols))) if gradients else (np.empty((0, 0)), np.empty((0, 0)))
    if rows and cols:
        from kdic.core.drivers import launch  # noqa: PLC0415  (core imports this package; the one-launch lock)
        launch(_grid, (c, int(degree), ox, oy, bool(gradients), v, gx, gy), frame_cache.threads())
    return (v, gx, gy) if gradients else (v, None, None)
