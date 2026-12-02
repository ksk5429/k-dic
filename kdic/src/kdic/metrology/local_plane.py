"""Weighted least-squares planes over lattice windows that may lack points (RQ6; the engine of the robust strain,
`metrology.strain_robust`, and of the display fill, `post.gapfill`).

Provenance: written by the TRAIN8 RQ6 builder from D-166 (strain and display on imperfect fields) and KR-075 (a
window never takes a failed or masked point and never crosses a mask); plain weighted least squares in closed form,
no oracle or third-party code.

For every node of a (ny, nx) lattice the plane f = a + bx dx + by dy (dx, dy in nodes from the node, x right, y
down) is fitted to the points of its (2m + 1)^2 window that have a weight above 0. A window reaches a point only
through nodes that are not a `barrier` (4-connected inside the window, the rule of `metrology.strain._fit_system`),
so it never bridges a crack line or a hole of the specimen, while it does bridge points that merely failed. A fit
is accepted (`ok`) when at least `min_points` points remain and they are not all on one line (the smaller
eigenvalue of their weighted scatter matrix above `RANK_RTOL` times the larger).

With weights w_i and S0 = sum w, the centroid (xbar, ybar) and the centred sums cxx, cxy, cyy (det = cxx cyy -
cxy^2), the slopes are bx = (cyy cxf - cxy cyf) / det and by = (cxx cyf - cxy cxf) / det, and the plane's value at
the node is fbar - bx xbar - by ybar. If a weight-w point has variance s^2 / w, the slopes have variance
s^2 cyy / det and s^2 cxx / det (`var_x`, `var_y`, per node^2, for s = 1) and the value at the node
s^2 (1 / S0 + (cyy xbar^2 - 2 cxy xbar ybar + cxx ybar^2) / det) (`var_0`). With a per-point sigma the variances of
the slopes follow from the fit's own coefficients, whatever the weights were (`slope_var`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

RANK_RTOL = 1e-10                # the value of theory.kernels.RANK_RTOL (a fit below it is rank-deficient)


@dataclass(frozen=True, eq=False)
class PlaneFits:
    """Per node: `ok`, `n` (points used), `slope_x`, `slope_y` and `value` per field (NaN where not ok; slopes per
    node), the model variances `var_x`, `var_y`, `var_0`, `slope_var` per field with a sigma ((var_x, var_y) in
    1 / node^2 times the sigma's unit squared), the used points' extent `span_x`, `span_y` (nodes) and the marks
    `centre_used`, `one_sided`, `complete`, `doubtful_used`."""

    ok: np.ndarray
    n: np.ndarray
    slope_x: dict
    slope_y: dict
    value: dict
    var_x: np.ndarray
    var_y: np.ndarray
    var_0: np.ndarray
    span_x: np.ndarray
    span_y: np.ndarray
    centre_used: np.ndarray
    one_sided: np.ndarray
    complete: np.ndarray
    doubtful_used: np.ndarray
    slope_var: dict = field(default_factory=dict)


def _windows(a: np.ndarray, m: int, fill) -> np.ndarray:
    return sliding_window_view(np.pad(a, m, constant_values=fill), (2 * m + 1, 2 * m + 1))


def _reach(win_w: np.ndarray, barrier: np.ndarray, m: int) -> None:
    """Zero, in place, the window weights a node cannot reach through non-barrier nodes (4-connected)."""
    from scipy import ndimage  # noqa: PLC0415  (only a lattice with barriers needs it)
    free = _windows(~barrier, m, False)
    blocked = ~free.all(axis=(-2, -1))
    for i, j in np.argwhere(blocked):
        lab, _ = ndimage.label(free[i, j])
        centre = lab[m, m]
        win_w[i, j] *= (lab == centre) if centre else 0.0


def plane_fits(fields: dict, weight, *, half_width: int, min_points: int, barrier=None, sigma: dict | None = None,
               doubtful=None) -> PlaneFits:
    """The fits of one frame. `fields`: name -> (ny, nx) values (read only where `weight` > 0); `weight` (ny, nx)
    >= 0; `barrier` (ny, nx) bool; `sigma`: name -> (ny, nx) per-point sigma of that field (NaN where unknown: the
    slope variance is then NaN); `doubtful` (ny, nx) bool marks points whose use is reported."""
    m = int(half_width)
    w = np.asarray(weight, dtype=float)
    if w.ndim != 2 or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weight must be a finite (ny, nx) array of values >= 0")
    if m < 1 or min_points < 4:
        raise ValueError(f"half_width must be >= 1 and min_points >= 4, got {half_width!r} and {min_points!r}")
    side = np.arange(-m, m + 1, dtype=float)
    dx, dy = np.meshgrid(side, side)                                   # (n, n): columns are x, rows are y
    win = np.array(_windows(w, m, 0.0))                                # (ny, nx, n, n), a private copy
    if barrier is not None and np.any(barrier):
        _reach(win, np.asarray(barrier, dtype=bool), m)
    used = win > 0
    sums = lambda *ops: np.einsum("ijab," + ",".join(["ab"] * len(ops)) + "->ij", win, *ops)  # noqa: E731
    s0, sx, sy = win.sum(axis=(-2, -1)), sums(dx), sums(dy)
    n = used.sum(axis=(-2, -1))
    with np.errstate(all="ignore"):
        xbar, ybar = sx / s0, sy / s0
        cxx, cxy, cyy = sums(dx, dx) - sx * xbar, sums(dx, dy) - sx * ybar, sums(dy, dy) - sy * ybar
        det = cxx * cyy - cxy * cxy
        half, disc = (cxx + cyy) / 2, np.sqrt(np.maximum(((cxx - cyy) / 2) ** 2 + cxy * cxy, 0.0))
        ok = (n >= min_points) & (det > 0) & (half - disc > RANK_RTOL * (half + disc))
        nan = lambda a: np.where(ok, a, np.nan)  # noqa: E731
        var_x, var_y = nan(cyy / det), nan(cxx / det)
        var_0 = nan(1.0 / s0 + (cyy * xbar * xbar - 2 * cxy * xbar * ybar + cxx * ybar * ybar) / det)
        slope_x, slope_y, value, slope_var = {}, {}, {}, {}
        for name, f in fields.items():
            fw = _windows(np.where(w > 0, np.asarray(f, dtype=float), 0.0), m, 0.0)
            sf = np.einsum("ijab,ijab->ij", win, fw)
            cxf = np.einsum("ijab,ijab,ab->ij", win, fw, dx) - xbar * sf
            cyf = np.einsum("ijab,ijab,ab->ij", win, fw, dy) - ybar * sf
            bx, by = (cyy * cxf - cxy * cyf) / det, (cxx * cyf - cxy * cxf) / det
            slope_x[name], slope_y[name] = nan(bx), nan(by)
            value[name] = nan(sf / s0 - bx * xbar - by * ybar)
        for name, s in (sigma or {}).items():
            p = win * win * _windows(np.where(w > 0, np.asarray(s, dtype=float) ** 2, 0.0), m, 0.0)
            psum = lambda *ops: np.einsum("ijab," + ",".join(["ab"] * len(ops)) + "->ij", p, *ops) if ops \
                else p.sum(axis=(-2, -1))  # noqa: E731
            p0, px, py = psum(), psum(dx), psum(dy)
            qxx = psum(dx, dx) - 2 * xbar * px + xbar * xbar * p0
            qxy = psum(dx, dy) - xbar * py - ybar * px + xbar * ybar * p0
            qyy = psum(dy, dy) - 2 * ybar * py + ybar * ybar * p0
            slope_var[name] = (nan((cyy * cyy * qxx - 2 * cyy * cxy * qxy + cxy * cxy * qyy) / (det * det)),
                               nan((cxy * cxy * qxx - 2 * cxx * cxy * qxy + cxx * cxx * qyy) / (det * det)))
    far = lambda d, sign: np.where(used, sign * d, -np.inf).max(axis=(-2, -1))  # noqa: E731
    right, left, down, up = far(dx, 1.0), far(dx, -1.0), far(dy, 1.0), far(dy, -1.0)
    with np.errstate(invalid="ignore"):
        span_x, span_y = np.where(ok, right + left + 1, 0), np.where(ok, down + up + 1, 0)
    one_sided = ok & ((right <= 0) | (left <= 0) | (down <= 0) | (up <= 0))
    doubt = np.zeros(w.shape, bool) if doubtful is None else \
        (used & _windows(np.asarray(doubtful, dtype=bool), m, False)).any(axis=(-2, -1))
    return PlaneFits(ok, n.astype(np.int16), slope_x, slope_y, value, var_x, var_y, var_0, span_x.astype(np.int64),
                     span_y.astype(np.int64), used[..., m, m], one_sided, n == (2 * m + 1) ** 2, ok & doubt, slope_var)
