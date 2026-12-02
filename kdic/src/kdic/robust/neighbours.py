"""The neighbours' prediction of a point in a frame of a robust run (TRAIN8 unit RQ8; moved unchanged from
`robust.ladder` by the FIX-SEED2 builder on 13 Nov 2026, KR-155: ladder.py stays at or under 400 lines; `ladder`
imports it back, so `ladder.predictions` names the same function).

Provenance: written by the RQ8 builder (ladder rung 5's agreement test and `ladder.recheck`); used by `robust.marks`'
neighbour rule (FIX-SEED, ruling 240 D3); `doubtful` and `trusted_first` by the SIGMA builder (review MERGE3R W1:
the robust modules called a point doubtful only when it carried KEPT_LOW_QUALITY); no third-party code.
Vectorised by the T8-RESP builder (14 Nov 2026, lead ruling 252 (b)1), every number bit for bit: the per-point loop
held the window's screen thread off the interpreter lock for up to 0.29 s a pause (`balls`, `row_median`).
`value_plane`, `curvature_terms` and `_fits` by the T9-SIGMA builder (16 Nov 2026, TRAIN9 gaps G22b and G16: rule
1c's fourth predictor and rule 1t's terms, placed here so robust/marks.py stays under KR-155's 400 lines).
`_gate` (rule 1t's noise gate) by the T9-SIGMA-F3 builder (17 Nov 2026, lead ruling 284 (b)).
"""
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
from numpy.linalg import _umath_linalg
from scipy.spatial import cKDTree

from kdic.status import WARNING_FLAGS, Flag

if TYPE_CHECKING:
    from kdic.robust.ladder import Frame

WARNING = np.uint16(WARNING_FLAGS)
TRUSTED_MIN = 3        # = `robust.marks.NEIGHBOURS_MIN` (marks imports this module): fewer trusted ones say nothing
PLANE_MIN = 6          # [prop] T9-SIGMA (G22b): trusted neighbours of rule 1c's value plane, twice its terms
QUAD_MIN = 9           # [prop] T9-SIGMA (G16): points (the value and its trusted neighbours) of rule 1t's quadratic
#                        fit through the gradients, 1.5 times its six terms
REACH = 0.5            # [prop] T9-SIGMA (G16): rule 1t reads its quadratic fit at most half the fitted points' span
#                        beyond them, per axis and side (chosen after REACH = 0 left 2 of 244 Kirsch points short and
#                        unbounded reach gave 0.17 px on a uniform band's edge: design.md section 5; lead to rule)
GATE_Z = 3.0           # [prop] T9-SIGMA-F3 (ruling 284 (b)): rule 1t's quadratic derivative counts only beyond 3 of
#                        its standard errors predicted from the value's own noise sigma (`_gate`)


def doubtful(fr: Frame) -> np.ndarray:
    """bool per point: not to be trusted as a neighbour or a start (unit SIGMA, review MERGE3R W1): it carries a
    warning mark of the register (`status.WARNING_FLAGS`, SEED_DOUBTFUL and SATURATED among them, never a hand list)
    or a sigma floor carried from an ambiguous photo (`ladder.Frame.floor`, `robust.ambiguity`)."""
    out = (fr.flags & WARNING) != 0
    floor = getattr(fr, "floor", None)
    return out | (np.nan_to_num(floor) > 0) if floor is not None else out


def trusted_first(fr: Frame, src: np.ndarray, dist: np.ndarray, near: np.ndarray):
    """(dist, near) of a k-nearest query over the points `src` (cKDTree: a missing neighbour has distance inf and
    index src.size), each row reordered so that the ladder tries the trusted starts first, then the doubtful ones
    (`doubtful`), nearest first within each kind, and a missing neighbour last (unit SIGMA)."""
    bad = doubtful(fr)[src[np.minimum(near, src.size - 1)]]
    rank = np.where(np.isfinite(dist), bad.astype(np.int64), 2)
    order = np.lexsort((dist, rank), axis=1)
    return np.take_along_axis(dist, order, axis=1), np.take_along_axis(near, order, axis=1)


KINDS = ("trusted", "accepted", "all")


def balls(xs, ys, src: np.ndarray, at: np.ndarray, radius: float):
    """(row, col): the pairs (point at[row], neighbour src[col]) within `radius` px, the point itself left out, in
    `cKDTree.query_ball_point`'s order (sorted within a row) and row by row (T8-RESP: one query, flattened)."""
    near = cKDTree(np.c_[xs[src], ys[src]]).query_ball_point(np.c_[xs[at], ys[at]], radius)
    lengths = np.fromiter(map(len, near), dtype=np.intp, count=len(near))
    col = np.fromiter(itertools.chain.from_iterable(near), dtype=np.intp, count=int(lengths.sum()))
    row = np.repeat(np.arange(at.size), lengths)
    keep = src[col] != at[row]
    return row[keep], col[keep]


def padded(row: np.ndarray, values: np.ndarray, rows: int, fill):
    """(rows, K, ...) with each row's values left-aligned in their order and `fill` after them, and the counts; `row`
    ascending, as `balls` gives it."""
    n = np.bincount(row, minlength=rows)
    out = np.full((rows, max(int(n.max(initial=0)), 1)) + values.shape[1:], fill, dtype=values.dtype)
    out[row, np.arange(row.size) - (np.cumsum(n) - n)[row]] = values
    return out, n


def row_median(row: np.ndarray, values: np.ndarray, rows: int) -> np.ndarray:
    """np.median over each row's values (axis 0 of a row's block), NaN for a row with none: `np.median` itself on
    the rows of each count, so every tie and the sign of a zero come out as the point-by-point call's (T8-RESP)."""
    mat, n = padded(row, values, rows, np.nan)
    out = np.full((rows,) + values.shape[1:], np.nan)
    for m in np.unique(n[n > 0]):
        at = np.flatnonzero(n == m)
        out[at] = np.median(mat[at, :m], axis=1)
    return out


def predictions(fr: Frame, xs, ys, at: np.ndarray, radius: float, kind: str = "trusted", near=None):
    """(pu, pv, n, su, sv): at the points `at`, the median prediction of the other kept points within `radius` px,
    each carried to the point by the median of their measured gradients (u_n + (G - I)(X - X_n): one noisy gradient
    never decides); kind "trusted": the trusted points (no warning mark, no carried floor: `doubtful`) predict alone
    where there are at least TRUSTED_MIN of them, else every kept neighbour predicts (one trusted point never outvotes
    the rest); n: how many predicted (NaN where none); su, sv: the spread of the predictions (1.4826 x their median
    absolute deviation), the prediction's own uncertainty. The other kinds only RAISE doubt (`widest`): "accepted",
    the points that passed the run's own rule (no KEPT_LOW_QUALITY) alone where there is one (the predictor before unit
    SIGMA); "all", every kept neighbour. near: `balls` over the kept points (`widest` asks once for three kinds).
    All points at once (T8-RESP), the same numbers as one point at a time."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    src = _sources(fr)
    pu, pv, n = np.full(at.size, np.nan), np.full(at.size, np.nan), np.zeros(at.size, dtype=np.int64)
    su, sv = np.zeros(at.size), np.zeros(at.size)
    if src.size == 0 or at.size == 0:
        return pu, pv, n, su, sv
    sure = ~doubtful(fr) if kind == "trusted" else (fr.flags & np.uint16(Flag.KEPT_LOW_QUALITY)) == 0
    least = TRUSTED_MIN if kind == "trusted" else (1 if kind == "accepted" else fr.status.size + 1)
    row, col = balls(xs, ys, src, at, radius) if near is None else near
    j = src[col]
    use = sure[j] | (np.bincount(row[sure[j]], minlength=at.size) < least)[row]   # the sure ones where enough
    row, j = row[use], j[use]
    p = at[row]
    dx, dy = xs[p] - xs[j], ys[p] - ys[j]
    g = row_median(row, fr.F[j], at.size)[row]
    cu = fr.u[j] + (g[:, 0, 0] - 1.0) * dx + g[:, 0, 1] * dy
    cv = fr.v[j] + g[:, 1, 0] * dx + (g[:, 1, 1] - 1.0) * dy
    count = np.bincount(row, minlength=at.size)
    has = count > 0
    mu, mv = row_median(row, cu, at.size), row_median(row, cv, at.size)
    pu[has], pv[has], n[has] = mu[has], mv[has], count[has]
    su[has] = 1.4826 * row_median(row, np.abs(cu - mu[row]), at.size)[has]
    sv[has] = 1.4826 * row_median(row, np.abs(cv - mv[row]), at.size)[has]
    return pu, pv, n, su, sv


def _sources(fr: Frame) -> np.ndarray:
    """The kept points that may predict: a finite value and a finite measured gradient."""
    return np.flatnonzero(fr.alive & np.isfinite(fr.u) & np.isfinite(fr.F).all(axis=(1, 2)))


def widest(fr: Frame, xs, ys, at: np.ndarray, radius: float, u: np.ndarray, v: np.ndarray):
    """(du, dv, n, su, sv): the values (u, v) at the points `at` against the three predictions of `KINDS`: the largest
    disagreement (its components and count; NaN where none predicts) and the largest spread. A doubtful neighbour never
    vouches for a value (the agreement tests use the "trusted" prediction), but it may raise doubt, so the stated sigma
    built from this is never smaller than with any one predictor, the one before unit SIGMA among them."""
    best, src = None, _sources(fr)
    near = balls(xs, ys, src, at, radius) if src.size and at.size else None
    for kind in KINDS:
        pu, pv, n, su, sv = predictions(fr, xs, ys, at, radius, kind, near)
        du, dv = u - pu, v - pv
        if best is None:
            best = [du, dv, n, su, sv]
            continue
        far, old = np.hypot(du, dv), np.hypot(best[0], best[1])
        take = (far > old) | (np.isfinite(far) & ~np.isfinite(old))
        best = [np.where(take, du, best[0]), np.where(take, dv, best[1]), np.where(take, n, best[2]),
                np.maximum(best[3], su), np.maximum(best[4], sv)]
    return tuple(best)


def value_plane(fr, xs, ys, at: np.ndarray, radius: float):
    """(pu, pv, n): at the points `at`, the prediction of an unweighted least-squares plane u = a + b dX + c dY (v
    alike) through the VALUES of the trusted kept neighbours within `radius` (no warning mark, no carried floor:
    `neighbours.doubtful`; the point itself left out), where at least PLANE_MIN of them give it full rank; the
    prediction is a; NaN and n = 0 elsewhere (rule 1c's fourth predictor, unit T9-SIGMA, gap G22b: it uses no
    gradient, so a biased median gradient cannot vouch for a value)."""
    pu, pv, count = np.full(at.size, np.nan), np.full(at.size, np.nan), np.zeros(at.size, dtype=np.int64)
    src = np.flatnonzero(fr.alive & np.isfinite(fr.u) & np.isfinite(fr.v) & ~doubtful(fr))
    if src.size < PLANE_MIN or at.size == 0:
        return pu, pv, count
    row, col = balls(xs, ys, src, at, radius)
    them, n = padded(row, src[col], at.size, -1)
    for m in np.unique(n[n >= PLANE_MIN]):
        rows = np.flatnonzero(n == m)
        j, p = them[rows, :m], at[rows]
        a = np.stack([np.ones(j.shape), (xs[j] - xs[p][:, None]).astype(np.float64),
                      (ys[j] - ys[p][:, None]).astype(np.float64)], axis=-1)
        coef, rank = _fits(a, np.stack([fr.u[j], fr.v[j]], axis=-1))
        full = rows[rank == 3]
        pu[full], pv[full], count[full] = coef[rank == 3, 0, 0], coef[rank == 3, 0, 1], m
    return pu, pv, count


def curvature_terms(fr, xs, ys, radius: float, noise_u=None, noise_v=None):
    """(idx, cu, cv): rule 1t's uniform model-error terms (`robust.marks.bend`; unit T9-SIGMA, gap G16) at the kept
    values idx that rule S judges (finite value and gradient, at least TRUSTED_MIN trusted neighbours within
    `radius`): c_u = M (M + 1) / 6 (|u_xx| + |u_yy|) (c_v alike, M the value's half-width), as rule S's, but each
    curvature's size the larger of the plane's (rule S's plane through the gradients of the value and its trusted
    neighbours) and the largest, over the subset's own extent (offsets -M, 0, M in x and y, each clipped near the
    span of the points fitted: `_reach`), of the same derivative of a quadratic fit through the same gradients, where
    at least QUAD_MIN points give it full rank (6). noise_u, noise_v (per point, px; T9-SIGMA-F3, ruling 284 (b)):
    the sigma each value stated before rule S; a quadratic's derivative then counts only where it exceeds GATE_Z
    standard errors of itself (`_gate`), else the plane's size stands. None: no gate (the rule of before)."""
    alive = fr.alive & np.isfinite(fr.u) & np.isfinite(fr.v) & np.isfinite(fr.F).all(axis=(1, 2))
    src = np.flatnonzero(alive)
    out = [np.zeros(0, dtype=np.intp), np.zeros(0), np.zeros(0)]
    if src.size == 0:
        return tuple(out)
    row, col = balls(xs, ys, src, src, radius)
    sure = ~doubtful(fr)[src[col]]
    them, count = padded(row[sure], src[col][sure], src.size, -1)
    for m in np.unique(count[count >= TRUSTED_MIN]):
        p = src[count == m]
        at = np.concatenate([p[:, None], them[count == m, :m]], axis=1)    # the value first, then its neighbours
        dx, dy = (xs[at] - xs[p][:, None]).astype(np.float64), (ys[at] - ys[p][:, None]).astype(np.float64)
        grads, one = fr.F[at].reshape(at.shape[0], at.shape[1], 4), np.ones(at.shape)
        size = np.abs(_fits(np.stack([one, dx, dy], axis=-1), grads)[0][:, 1:3])   # (n, 2, 4): d/dx, d/dy of F
        half = (fr.subset[p].astype(np.float64) - 1.0) / 2.0
        if m + 1 >= QUAD_MIN:
            a6 = np.stack([one, dx, dy, dx * dx, dx * dy, dy * dy], axis=-1)
            q, rank = _fits(a6, grads)
            full = rank == 6
            h = half[full][:, None]
            gate = None if noise_u is None else _gate(a6[full], half[full], noise_u[p][full], noise_v[p][full])
            size[full] = np.fmax(size[full], _over_extent(q[full], *_reach(dx[full], h), *_reach(dy[full], h), gate))
        k = half * (half + 1.0) / 6.0
        out = [np.r_[out[0], p], np.r_[out[1], k * (size[:, 0, 0] + size[:, 1, 1])],     # u_xx = d F00/dx, u_yy
               np.r_[out[2], k * (size[:, 0, 2] + size[:, 1, 3])]]                       # v_xx = d F10/dx, v_yy
    return tuple(out)


def _reach(d: np.ndarray, h: np.ndarray):
    """(lo, hi), each (n, 1): the offsets -h .. h along one axis clipped to the span of the fitted points' offsets d
    (n, k), widened on each side by REACH times its width: the fit is read at most that far beyond its data."""
    lo, hi = d.min(axis=1, keepdims=True), d.max(axis=1, keepdims=True)
    return np.maximum(lo - REACH * (hi - lo), -h), np.minimum(hi + REACH * (hi - lo), h)


def _gate(a: np.ndarray, half: np.ndarray, noise_u: np.ndarray, noise_v: np.ndarray):
    """(C, s) of rule 1t's noise gate (T9-SIGMA-F3, ruling 284 (b)): C (n, 6, 6) = (A^T A)^-1 of the quadratic fits'
    design a (n, k, 6), and s (n, 4) the noise of each fitted gradient component predicted from the value's own sigma:
    the slope of a least-squares affine fit over a square subset of half-width M with even information has the
    standard error sigma sqrt(3 / (M (M + 1))) (sum of x^2 over -M .. M is M (M + 1) (2 M + 1) / 3), the u row
    (F00, F01) from noise_u, the v row from noise_v. With independent gradients of that noise the fitted derivative
    w . q has the exact standard error s sqrt(w^T C w) (`_over_extent`)."""
    c = np.linalg.pinv(np.einsum("nkt,nku->ntu", a, a))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.sqrt(3.0 / (half * (half + 1.0)))
    su, sv = noise_u * f, noise_v * f
    return c, np.stack([su, su, sv, sv], axis=1)


def _over_extent(q: np.ndarray, x0, x1, y0, y1, gate=None) -> np.ndarray:
    """(n, 2, 4): the largest size over offsets x0, 0, x1 in x and y0, 0, y1 in y (each (n, 1): the subset's extent
    clipped by `_reach`, so the fit is read at most REACH times its span beyond its data; the first build read it at
    -M and M and turned the gradients' noise at a region's edge into >= 0.17 px on a uniform band) of d/dx and d/dy of
    the quadratic fits q (n, 6, 4) of the four gradient components (terms 1, dX, dY, dX^2, dX dY, dY^2). The
    derivatives are linear in the offset, so the corners and the centre lines hold their largest size. gate: `_gate`'s
    (C, s); a derivative within GATE_Z standard errors of zero then counts 0 (a NaN error counts it)."""
    n = q.shape[0]
    big = np.zeros((n, 2, 4))
    for ox, oy in itertools.product((x0, 0.0, x1), (y0, 0.0, y1)):
        gx = q[:, 1] + 2.0 * q[:, 3] * ox + q[:, 4] * oy
        gy = q[:, 2] + q[:, 4] * ox + 2.0 * q[:, 5] * oy
        g = np.stack([gx, gy], axis=1)
        if gate is not None:
            bx, by = np.broadcast_to(ox, (n, 1))[:, 0], np.broadcast_to(oy, (n, 1))[:, 0]
            z, o = np.zeros(n), np.ones(n)
            w = np.stack([np.stack([z, o, z, 2.0 * bx, by, z], axis=1),
                          np.stack([z, z, o, z, bx, 2.0 * by], axis=1)], axis=1)       # (n, 2, 6): d/dx, d/dy
            var = np.maximum(np.einsum("ndt,ntu,ndu->nd", w, gate[0], w), 0.0)      # C is PSD: rounding only
            se = np.sqrt(var)[:, :, None] * gate[1][:, None, :]
            g = np.where(np.abs(g) <= GATE_Z * se, 0.0, g)
        big = np.fmax(big, np.abs(g))
    return big


def _fits(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(x, rank): `robust.marks._planes`'s least-squares solve of every matrix of the stack, with each matrix's rank."""
    m, n = a.shape[-2:]
    with np.errstate(call=np.linalg._linalg._raise_linalgerror_lstsq, invalid="call", over="ignore",
                     divide="ignore", under="ignore"):
        x, _, rank, _ = _umath_linalg.lstsq(a, b.astype(np.float64), np.finfo(np.float64).eps * max(n, m),
                                            signature="ddd->ddid")
    return x, rank
