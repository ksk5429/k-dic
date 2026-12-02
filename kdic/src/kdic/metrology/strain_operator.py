"""The linear strain operator of a strain field: per gradient, the weights on the displacement points (plan S8 track
B, B3; the input of track A's sigma propagation).

Provenance: written by the S8 track B builder from plans/S8_S9_TRACKS.md section 2 (the stub), KR-070, KR-071 and
KR-075 and `metrology.strain` (one owner of the windows: the operator takes the field's own status, stencils and
REDUCED_WINDOW flags, S5's full-window kernels and the shared `_fit_system` of a reduced PLS window); no oracle or
third-party code.

Layout. One row per point with a strain value (status OK; a NO_POINT or NO_WINDOW point has no row):
- `points` (R, 2) int64: the row's (frame, point) indices into the result's (F, P) arrays;
- `offsets` (R, K, 3) int64: per entry, the point index it reads (-1 for padding) and its lattice offset (dix, diy)
  from the row's point, in nodes (x right, y down);
- `weights` (R, K, 2) float64: per entry, the weight on u (or v) of d/dX and of d/dY, in 1/px, so that
  dudx = sum(w[..., 0] u), dudy = sum(w[..., 1] u), dvdx = sum(w[..., 0] v), dvdy = sum(w[..., 1] v); 0 on padding;
- `status` (F, P) int8: the field's STRAIN_STATUS.
CD has K = 5 (the point and its four neighbours), PLS K = (2m + 1)^2. WG has K = 1 and is the identity on the
point's own gradient parameters (sf_dudx .. sf_dvdy), weight 1: `apply_operator` reads those for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular

from kdic.metrology import strain as st
from kdic.status import Flag
from kdic.theory.kernels import kernel

_CD = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))          # (dix, diy) of the five CD entries
_GRAD = ("dudx", "dudy", "dvdx", "dvdy")


@dataclass(frozen=True)
class StrainOperator:
    """Per gradient dudx..dvdy: sum(w * u) over a point's offsets equals grid_strain's value; a NO_WINDOW point has
    no row."""

    points: Any
    offsets: Any
    weights: Any
    status: Any


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _cd_weights(stencil, h):
    """(R, 5) weights of one axis from its stencil codes (central, forward, backward): entries 0, -1, +1."""
    w = np.zeros((stencil.size, 3))
    c, f, b = (stencil == st.STENCILS.index(n) for n in ("central", "forward", "backward"))
    w[c, 1], w[c, 2] = -1 / (2 * h), 1 / (2 * h)
    w[f, 0], w[f, 2] = -1 / h, 1 / h
    w[b, 1], w[b, 0] = -1 / h, 1 / h
    return w


def _cd(field, rows, h):
    wx = _cd_weights(field.stencil_x[rows[:, 0], rows[:, 1]], h)
    wy = _cd_weights(field.stencil_y[rows[:, 0], rows[:, 1]], h)
    weights = np.zeros((rows.shape[0], 5, 2))
    weights[:, :3, 0] = wx                                # entries 0, 1, 2 lie on the x axis
    weights[:, 0, 1], weights[:, 3, 1], weights[:, 4, 1] = wy[:, 0], wy[:, 1], wy[:, 2]
    return np.array(_CD), weights


def _pls_full(order, m, h):
    n = 2 * m + 1
    d = np.array([(dx, dy) for dy in range(-m, m + 1) for dx in range(-m, m + 1)])
    w = np.stack([kernel(n, order, "square", q).ravel() / h for q in ("dx", "dy")], axis=-1)
    return d, w


def _pls_reduced(ok, i, j, m, order, h):
    rows, cols, q, r, exps, scale = st._fit_system(ok, i, j, m, order)
    coef = solve_triangular(r, q.T)                      # (monomials, nodes): the fit's coefficient map
    n = 2 * m + 1
    k = (rows - i + m) * n + (cols - j + m)
    w = np.zeros((n * n, 2))
    w[k, 0] = coef[exps.index((1, 0))] / scale / h
    w[k, 1] = coef[exps.index((0, 1))] / scale / h
    return w


def strain_operator(result, settings) -> StrainOperator:
    """The operator of `strain_for_result(result, settings)`: the same points, windows and status. FE_triangle's is
    track F's `strain_fe.fe_operator` (same layout, K = 7; lead ruling 58 1.29 (f))."""
    method, m = st._method(settings)
    if method == "FE_triangle":
        from kdic.metrology.strain_fe import fe_operator  # noqa: PLC0415 (strain_fe imports this module)
        return fe_operator(result, settings)
    field = st.strain_for_result(result, settings)
    rows = np.argwhere(field.status == st.STRAIN_OK).astype(np.int64)
    if method == "WG":
        offsets = np.zeros((rows.shape[0], 1, 3), np.int64)
        offsets[:, 0, 0] = rows[:, 1]
        return StrainOperator(_ro(rows), _ro(offsets), _ro(np.ones((rows.shape[0], 1, 2))), _ro(field.status))
    h = settings.points.spacing
    ix, iy, shape = st.lattice_indices(result.x, result.y, h)
    index = np.full(shape, -1, np.int64)
    index[iy, ix] = np.arange(ix.size)
    if method == "CD":
        d, weights = _cd(field, rows, h)
    else:
        order = 1 if method == "PLS1" else 3
        d, w_full = _pls_full(order, m, h)
        weights = np.broadcast_to(w_full, (rows.shape[0],) + w_full.shape).copy()
        valid = st.strain_points(result) & np.isfinite(result.u) & np.isfinite(result.v)
        reduced = (field.flags[rows[:, 0], rows[:, 1]] & int(Flag.REDUCED_WINDOW)) != 0
        for r in np.flatnonzero(reduced):
            f, p = rows[r]
            ok = st.to_grid(valid[f].astype(float), ix, iy, shape) > 0.5
            weights[r] = _pls_reduced(ok, int(iy[p]), int(ix[p]), m, order, h)
    cx, cy = ix[rows[:, 1]][:, None] + d[:, 0], iy[rows[:, 1]][:, None] + d[:, 1]
    inside = (cx >= 0) & (cx < shape[1]) & (cy >= 0) & (cy < shape[0])
    nbr = np.where(inside, index[np.clip(cy, 0, shape[0] - 1), np.clip(cx, 0, shape[1] - 1)], -1)
    used = (weights != 0).any(axis=-1)
    if np.any(used & (nbr < 0)):
        raise RuntimeError("a strain weight falls on a lattice node without a point")
    offsets = np.stack([np.where(used, nbr, -1), np.where(used, d[:, 0], 0), np.where(used, d[:, 1], 0)], axis=-1)
    return StrainOperator(_ro(rows), _ro(offsets), _ro(weights), _ro(field.status))


def apply_operator(op: StrainOperator, result) -> tuple[np.ndarray, ...]:
    """(dudx, dudy, dvdx, dvdy), each (F, P), NaN where the operator has no row."""
    out = [np.full(op.status.shape, np.nan) for _ in _GRAD]
    f, p = op.points[:, 0], op.points[:, 1]
    if op.offsets.shape[1] == 1:                          # WG: the identity on the point's own parameters
        for k, g in enumerate(_GRAD):
            out[k][f, p] = np.asarray(getattr(result, f"sf_{g}"))[f, p] * op.weights[:, 0, 0]
        return tuple(out)
    nbr = op.offsets[..., 0]
    used = nbr >= 0
    for k, arr in enumerate((result.u, result.v)):
        vals = np.where(used, np.asarray(arr)[f[:, None], np.where(used, nbr, 0)], 0.0)
        out[2 * k][f, p] = (op.weights[..., 0] * vals).sum(axis=1)
        out[2 * k + 1][f, p] = (op.weights[..., 1] * vals).sum(axis=1)
    return tuple(out)
