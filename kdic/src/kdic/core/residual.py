"""The normalised residual of a subset solution and the residual field (plan S7b track D; KR-217; rule 3).

Provenance: written by the S7b track D builder from plans/S7B_TRACKS.md section 2 (stubs, rule 3) and track D's
D1 and D11 (specification level), on S6's own sampler (`metrology.uncertainty._warped_values`, the kernel of
`residual_noise`) and S5's noise model; no third-party code. A signature change is the lead's (section 2 stubs).

Rule 3 (KR-217 (a)): the subset residual e = (f - mean f) - lambda (g - mean g) in grey levels, lambda =
||f - mean f|| / ||g - mean g|| (the norm-ratio gain; then sum e^2 = N var_f ZNSSD); its sum of squares divided by
N - p (`freedom`) and by var_ref + var_cur from the run's noise model averaged over the subset (var_ref at the
reference grey levels, var_cur at the warped current samples, as `metrology.uncertainty.residual_noise`), then the
square root; never divided by S6's interpolation-corrected ZNSSD0. N is the subset's used pixels and p the quantities
the fit took out of them (the warp terms of the shape function, the mean and the gain: 8 affine, 14 quadratic), so
the value reads about 1 when only image noise is left (D-190a, unit T9-RESID; before it the plain mean over N, low by
sqrt((N - p) / N): 0.949 at 9 px). A point has a value when its solver exit reason is CONVERGED (accepted or
rejected by k_acc: the level-1 tests judge both); every other point, and every point of a run without a noise model,
is NaN. Caller: `core.frame_hooks.after_dense`, once per frame. Every computation is per point, so a batch split
never changes a value (KR-044, KR-060).

Only this stored diagnostic carries N - p. `parts` and what reads it to decide (the level-1 tests, the jump budget,
the first pair's noise check, the acceptance's ZNSSD ratio) keep their own normalisation over N (D-190a: named limits
for the first update). Limits, stated: under the robust profile the sum runs over every pixel of the subset, also
those the fit left out (clipped, foreign, or beyond a truncated subset's edge band), so such a point reads higher
than 1 on noise alone (1.09 against 1.00 for 13 px subsets on a ROI's edge, unit T9-RESID's probe), and an adapted
point is read on the run's own footprint (`core.adaptive_subset`); N - p is then the nominal count, not the fit's.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy import ndimage

from kdic.core import pixel_mask
from kdic.core.icgn import launch
from kdic.metrology import uncertainty as uq
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import SolvedBatch
    from kdic.core.pairsolve import PairSolver

STATE = "built"
STUBS = ()
BLOCK = 4096                         # points per block of the subset gather (memory bound, as core/accept.py)


def _basis(solver: PairSolver, batch: SolvedBatch):
    """The basis of the batch: the run's (dense points) or the guide family's (guide nodes), by its width."""
    n_p = batch.q.shape[1]
    return solver.basis if solver.basis.n_params == n_p else solver.guide_basis


def has_value(solver: PairSolver, batch: SolvedBatch) -> np.ndarray:
    """bool (n,): the points with a converged solution (exit reason CONVERGED, finite warp) in a run with a noise
    model."""
    if getattr(solver, "_model", None) is None:
        return np.zeros(batch.n, dtype=bool)
    return (batch.exit_reason == Status.CONVERGED) & np.all(np.isfinite(batch.q), axis=1)


class Parts(NamedTuple):
    """The subset quantities of the points with a value: idx (indices into the batch); e (len(idx), N) the subset
    residuals in grey levels in the geometry's raster order; var_ref, var_cur the mean reference and current noise
    variances over each subset (GL^2, S6's s1 and s2 without the interpolation term); var_f, var_g the grey-level
    variances of the reference subset and of the warped current subset (S6's var_f, var_g)."""

    idx: np.ndarray
    e: np.ndarray
    var_ref: np.ndarray
    var_cur: np.ndarray
    var_f: np.ndarray
    var_g: np.ndarray


def parts(solver: PairSolver, batch: SolvedBatch) -> Parts:
    """The `Parts` of `batch` (one gather of the reference subset and one sampling of the warped current subset)."""
    idx = np.flatnonzero(has_value(solver, batch))
    geometry = solver.geometry
    n_pix = geometry.n_pix
    e = np.empty((idx.size, n_pix))
    var_ref, var_cur, var_f, var_g = (np.empty(idx.size) for _ in range(4))
    if idx.size == 0:                                 # also S7's fake solvers, which hold no images or noise model
        return Parts(idx, e, var_ref, var_cur, var_f, var_g)
    pair, model = solver.pair, solver._model
    phi = np.ascontiguousarray(geometry.shape_table(_basis(solver, batch)))
    f_table = pair.tables.f
    threads = solver.execution.threads
    for start in range(0, idx.size, BLOCK):
        sel = idx[start:start + BLOCK]
        xs, ys = np.ascontiguousarray(batch.xs[sel]), np.ascontiguousarray(batch.ys[sel])
        g = np.empty((sel.size, n_pix))
        launch(uq._warped_values, (pair.coeffs, pair.pad, pair.degree, pair.compat, xs, ys, geometry.dx, geometry.dy,
                                   phi, np.ascontiguousarray(batch.q[sel]), g, uq.CHUNK), threads)
        rows = ys.astype(np.int64)[:, None] + geometry.dy[None, :]
        cols = xs.astype(np.int64)[:, None] + geometry.dx[None, :]
        f = f_table[rows, cols]
        ft = f - f.mean(axis=1, keepdims=True)
        gt = g - g.mean(axis=1, keepdims=True)
        block = slice(start, start + sel.size)
        var_f[block], var_g[block] = np.mean(ft * ft, axis=1), np.mean(gt * gt, axis=1)
        gain = np.sqrt(var_f[block] / var_g[block])
        e[block] = ft - gain[:, None] * gt
        var_ref[block] = model.reference.variance_at(pair.reference[rows, cols]).mean(axis=1)
        var_cur[block] = model.current.variance_at(g).mean(axis=1)
    return Parts(idx, e, var_ref, var_cur, var_f, var_g)


SMOOTH_BLOCK = 512                   # points per block of `beyond_smooth` (its 2 + 2 m directions per subset)


def roi_keep(solver: PairSolver, batch: SolvedBatch, idx: np.ndarray) -> np.ndarray | None:
    """(len(idx), N) bool: the subset pixels (the geometry's raster order) of the points `idx` of `batch` at
    Chebyshev distance > track M's exclusion margin (`pixel_mask.exclusion_margin` at the run's interpolant degree,
    rule 7) from every pixel outside the run's ROI; None when the run has no ROI or keeps every pixel. Lead ruling 105
    (e), STEPI-DISC3: beyond a ROI that ends at a specimen's edge the current image holds content that does not follow
    the motion (VD-SY-4PB's background), and the interpolant's samples of the current image within the margin carry
    it (on VD-SY-4PB the subset row on the material's edge row held 59.6 to 78.8 times the noise, the others about 1);
    the reference is read at whole pixels. Tests (a) and (b) read their null only where it holds
    (`core.discontinuity.point_tests`). The gathers run BLOCK points at a time (lead ruling 112 (c)(3)), so beyond
    the bool result a frame holds one block's int64 rows and columns, not (len(idx), N) of each."""
    idx = np.asarray(idx, dtype=np.int64)
    dist = _roi_distance(solver) if idx.size else None
    if dist is None:
        return None
    keep = np.empty((idx.size, solver.geometry.dx.size), dtype=bool)
    for start, block in _kept_blocks(solver, batch, idx, dist):
        keep[start:start + block.shape[0]] = block
    return None if keep.all() else keep


def _roi_distance(solver: PairSolver):
    """(the Chebyshev distance map to the nearest pixel outside the ROI, the margin), or None without a ROI or with
    one that holds every pixel."""
    roi = getattr(solver, "roi_mask", None)
    if roi is None or bool(np.all(roi)):
        return None
    margin = pixel_mask.exclusion_margin(solver.pair.degree, pixel_mask.load_w_max().w_max)
    return ndimage.distance_transform_cdt(np.asarray(roi, dtype=bool), metric="chessboard"), margin


def _kept_blocks(solver: PairSolver, batch: SolvedBatch, idx: np.ndarray, dist):
    """(start, (len(sel), N) bool) per BLOCK of `idx`: the subset pixels beyond the margin (`roi_keep`)."""
    image, margin = dist
    g = solver.geometry
    h, w = image.shape
    for start in range(0, idx.size, BLOCK):
        sel = idx[start:start + BLOCK]
        rows = np.clip(batch.ys[sel].astype(np.int64)[:, None] + g.dy[None, :], 0, h - 1)
        cols = np.clip(batch.xs[sel].astype(np.int64)[:, None] + g.dx[None, :], 0, w - 1)
        yield start, image[rows, cols] > margin


def roi_edge(solver: PairSolver | None, batch: SolvedBatch) -> np.ndarray:
    """bool (n,): the points of `batch` whose subsets keep fewer than all their pixels (`roi_keep`), block by block."""
    out = np.zeros(batch.n, bool)
    dist = None if solver is None or batch.n == 0 else _roi_distance(solver)
    if dist is not None:
        for start, block in _kept_blocks(solver, batch, np.arange(batch.n), dist):
            out[start:start + block.shape[0]] = ~block.all(axis=1)
    return out


def kept_mean(x: np.ndarray, keep: np.ndarray | None) -> np.ndarray:
    """Row means of x over the kept pixels: np.mean where a row keeps every pixel (a point away from the ROI's edge
    takes the same arithmetic as before), NaN where it keeps none."""
    if keep is None:
        return np.mean(x, axis=1)
    n = keep.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        part = np.sum(np.where(keep, x, 0.0), axis=1) / n
    return np.where(n == keep.shape[1], np.mean(x, axis=1), np.where(n > 0, part, np.nan))


def beyond_smooth(solver: PairSolver, batch: SolvedBatch, part: Parts, hessian: np.ndarray | None = None,
                  keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(kept, share, misfit), each (len(part.idx),): kept = mean of e'^2 over the subset, e' each residual of `part`
    less its least-squares fit on the directions of a smooth warp one order above the batch's basis; share = kept /
    mean(e^2); misfit = mean(w^2) / (var_ref + var_cur), w the grey-level misfit that `hessian` ((len(idx), 2, 3): per
    component u, v the true-unit h_xx, h_xy, h_yy) predicts for the subset, less its fit on the basis's own directions
    (NaN without a hessian or where it is NaN). Lead ruling 78 (a), class 6: test (a) read an intact field's curvature
    misfit as a discontinuity.

    The directions: the reference gradients f_x, f_y times every monomial of the scaled subset coordinates up to the
    basis degree + 1, with the constant and the reference subset (grey-level offset and gain). An intact smooth field
    that the shape function under-fits leaves its misfit there. Each step removes a unit vector's component, so kept
    <= mean(e^2) for any data: a test on kept keeps its null bound. Per point (modified Gram-Schmidt in elementwise
    numpy, no BLAS), so a batch split or a thread count never changes a value (KR-044, KR-060). keep ((len(idx), N)
    bool, `roi_keep`): the fit, kept, share and misfit over the kept pixels only (the other pixels zeroed)."""
    idx = part.idx
    kept, share, misfit = np.empty(idx.size), np.empty(idx.size), np.full(idx.size, np.nan)
    if idx.size == 0:
        return kept, share, misfit
    geometry, tables = solver.geometry, solver.pair.tables
    degree = _basis(solver, batch).degree
    xi, eta = np.asarray(geometry.xi, dtype=np.float64), np.asarray(geometry.eta, dtype=np.float64)
    mono = [xi ** a * eta ** (d - a) for d in range(degree + 2) for a in range(d + 1)]
    n_own = 2 + 2 * (degree + 1) * (degree + 2) // 2                 # 1, f and f_x, f_y times the basis's monomials
    dx, dy = np.asarray(geometry.dx, dtype=np.float64), np.asarray(geometry.dy, dtype=np.float64)
    second = np.stack([0.5 * dx * dx, dx * dy, 0.5 * dy * dy])       # (3, N): the true-unit second-order terms
    for start in range(0, idx.size, SMOOTH_BLOCK):
        sel = idx[start:start + SMOOTH_BLOCK]
        rows = batch.ys[sel].astype(np.int64)[:, None] + geometry.dy[None, :]
        cols = batch.xs[sel].astype(np.int64)[:, None] + geometry.dx[None, :]
        f, fx, fy = tables.f[rows, cols], tables.fx[rows, cols], tables.fy[rows, cols]
        block = slice(start, start + sel.size)
        mk = None if keep is None else keep[block]
        r = np.array(part.e[block], dtype=np.float64)
        w = None
        if hessian is not None:
            h = np.nan_to_num(np.asarray(hessian[block], dtype=np.float64))
            w = fx * (h[:, 0] @ second) + fy * (h[:, 1] @ second)
        if mk is not None:
            r, w = r * mk, None if w is None else w * mk
        units: list[np.ndarray] = []
        for a in [np.ones_like(f), f, *(g * m for m in mono for g in (fx, fy))]:
            v = a.copy() if mk is None else a * mk
            for q in units:
                v -= np.einsum("ij,ij->i", q, v)[:, None] * q
            norm, size = np.sqrt(np.einsum("ij,ij->i", v, v)), np.sqrt(np.einsum("ij,ij->i", a, a))
            ok = norm > 1e-9 * size
            v = np.where(ok[:, None], v / np.where(ok, norm, 1.0)[:, None], 0.0)
            units.append(v)
            r -= np.einsum("ij,ij->i", v, r)[:, None] * v
            if w is not None and len(units) <= n_own:
                w -= np.einsum("ij,ij->i", v, w)[:, None] * v
        kept[block] = kept_mean(r * r, mk)
        total = kept_mean(part.e[block] ** 2, mk)
        share[block] = np.divide(kept[block], total, out=np.ones(sel.size), where=total > 0.0)
        if w is not None:
            known = np.all(np.isfinite(np.asarray(hessian[block]).reshape(sel.size, -1)), axis=1)
            misfit[block] = np.where(known, kept_mean(w * w, mk) / (part.var_ref[block] + part.var_cur[block]),
                                     np.nan)
    return kept, share, misfit


MEAN_AND_GAIN = 2                    # what `parts` fits to every subset besides the warp: the mean and the gain


def fitted_quantities(solver: PairSolver, batch: SolvedBatch) -> int:
    """p of rule 3: the quantities the fit took out of each subset of `batch` before its residual is read: the warp
    terms of the batch's basis (6 affine, 12 quadratic) and the mean and the gain that `parts` removes."""
    return int(_basis(solver, batch).n_params) + MEAN_AND_GAIN


def freedom(solver: PairSolver, batch: SolvedBatch) -> int:
    """N - p of rule 3: the subset's used pixels (the geometry's: S x S for a square, the disc's for a circle) less
    `fitted_quantities`. A least-squares fit of p quantities to N noisy pixels leaves a sum of squared residuals with
    the mean (N - p) sigma^2, not N sigma^2 (D-190a). Not positive only where the fit has more quantities than
    pixels (a 3 px subset with the quadratic shape function); such a batch holds no value."""
    return int(solver.geometry.n_pix) - fitted_quantities(solver, batch)


def residual_norm(solver: PairSolver, batch: SolvedBatch) -> np.ndarray:
    """(n,) the normalised residual of each point of `batch` (rule 3: sqrt(sum e^2 / (N - p) / (var_ref + var_cur)),
    about 1 when only image noise is left), NaN unless the point has a value and N - p is positive."""
    out = np.full(batch.n, np.nan)
    idx, e, var_ref, var_cur, _, _ = parts(solver, batch)
    nu = freedom(solver, batch) if idx.size else 0       # S7's fake solvers hold no basis: no point, nothing read
    if nu > 0:
        out[idx] = np.sqrt(np.sum(e * e, axis=1) / nu / (var_ref + var_cur))
    return out


def subset_residuals(solver: PairSolver, batch: SolvedBatch) -> np.ndarray:
    """(n, N): each point's normalised residual at its subset's N pixels (the geometry's raster order): e over
    sqrt((var_ref + var_cur) (N - p) / N), the standard deviation the fit leaves a pixel's residual on average. NaN
    rows unless the point has a value and N - p is positive; the RMS of a row is `residual_norm` (D11)."""
    n_pix = solver.geometry.n_pix
    out = np.full((batch.n, n_pix), np.nan)
    idx, e, var_ref, var_cur, _, _ = parts(solver, batch)
    nu = freedom(solver, batch) if idx.size else 0
    if nu > 0:
        out[idx] = e / np.sqrt((var_ref + var_cur) * (nu / n_pix))[:, None]
    return out


def residual_field(solver: PairSolver, batch: SolvedBatch, shape: tuple[int, int]) -> np.ndarray:
    """(H, W): at each pixel the normalised residual of its owner, the point with a value whose subset covers the
    pixel and whose centre is nearest in Chebyshev distance (a tie to the lower point index); NaN elsewhere (D11)."""
    h, w = (int(s) for s in shape)
    out = np.full((h, w), np.nan)
    best = np.full((h, w), np.inf)
    sub = subset_residuals(solver, batch)
    geometry = solver.geometry
    dist = np.maximum(np.abs(geometry.dx), np.abs(geometry.dy)).astype(np.float64)
    for i in np.flatnonzero(np.isfinite(sub[:, 0]) if sub.shape[1] else np.zeros(batch.n, bool)):
        r = int(batch.ys[i]) + geometry.dy
        c = int(batch.xs[i]) + geometry.dx
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r, c, d, v = r[inside], c[inside], dist[inside], sub[i, inside]
        better = d < best[r, c]                       # in index order, so an equal distance keeps the lower index
        best[r[better], c[better]] = d[better]
        out[r[better], c[better]] = v[better]
    return out
