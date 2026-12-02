"""FE triangle strain, GPG2 App. C.2 (KR-070 (d) after KR merge 1; D-81j, D-99a-c; plan S8 track F).

Provenance: the I0 stub's signatures (S8 I0 agent, plans/S8_S9_TRACKS.md section 2); the bodies written by the plan S8
track F builder from main's KDIC_REQUIREMENTS.md KR-070 (d) and KR-071's C.2 line (KR merge 1, ce2ef734) at
specification level, and D-99a-c. No oracle or third-party code.

The method (KR-070 (d)). The data points, on their lattice at the run's step, are the nodes of a triangular mesh.
Each lattice cell of nodes (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1) (i along x, j along y) is split along the
fixed diagonal (i, j)-(i + 1, j + 1) (D-99c) into T1 = (i, j)(i + 1, j)(i + 1, j + 1) and T2 = (i, j)(i + 1, j + 1)
(i, j + 1). A triangle is used only when its three vertices are strain points (track B's `strain_points`, rule 3's
one predicate; KR-075, D-81a) present on the lattice and not masked (KR-091: a node outside the ROI or masked is no
vertex). Its linear shape functions give one constant gradient: T1 d/dx = (f(i+1, j) - f(i, j)) / L_step, d/dy =
(f(i+1, j+1) - f(i+1, j)) / L_step; T2 d/dx = (f(i+1, j+1) - f(i, j+1)) / L_step, d/dy = (f(i, j+1) - f(i, j)) /
L_step. A point's gradient is the mean over the used triangles that have it as a vertex (six at an interior point,
all of one area, so the area-weighted mean); fewer than six: REDUCED_WINDOW; none: NO_WINDOW and no value. The
measures of KR-072 come from those gradients through `strain_measures`. VSG (KR-071 C.2): 2 L_step + L_subset, and at
a REDUCED_WINDOW point (n - 1) L_step + L_subset, n the larger of the x and y extents of its used triangles in data
points, stored on both axes. (d) has no strain window, no post-filter and no CD stencil: a point with a value has
the stencil "triangle" (track B's STENCILS entry, lead ruling 51 1.10 (c)), any other point "none".
"""
from __future__ import annotations

import numpy as np

from kdic.metrology.strain import (
    NO_POINT, NO_WINDOW, STENCILS, STRAIN_OK, StrainField, lattice_indices, strain_measures, strain_points, to_grid,
)
from kdic.metrology.strain_operator import StrainOperator
from kdic.metrology.vsg import check_equal_scales, vsg
from kdic.result import StrainResult
from kdic.status import Flag

METHOD = "FE_triangle"
DIAGONAL = "(i, j)-(i + 1, j + 1)"
FULL_TRIANGLES = 6
_GRAD = ("dudx", "dudy", "dvdx", "dvdy")
# lattice offsets (dx, dy) in nodes of the operator's columns: the point and the six nodes its triangles reach
OFFSETS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
# per triangle: its three vertices as (dx, dy) from the cell's node (i, j), and the d/dx and d/dy weights x L_step
_TRIANGLES = (
    (((0, 0), (1, 0), (1, 1)), (-1.0, 1.0, 0.0), (0.0, -1.0, 1.0)),      # T1 = (i, j)(i+1, j)(i+1, j+1)
    (((0, 0), (1, 1), (0, 1)), (0.0, 1.0, -1.0), (-1.0, 0.0, 1.0)),      # T2 = (i, j)(i+1, j+1)(i, j+1)
)


def _ro(a) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# ---------------------------------------------------------------- settings and lattice
def _list_step(x, y) -> int:
    """The step of an explicit point list that is a 2D lattice at one step: the smallest spacing of the distinct x
    and of the distinct y values, equal on both axes and a whole number of px."""
    ux, uy = np.unique(np.asarray(x, float)), np.unique(np.asarray(y, float))
    if ux.size < 2 or uy.size < 2:
        raise ValueError(f"{METHOD} (KR-070 (d)) needs a 2D lattice of points; this point list spans one row or column")
    sx, sy = float(np.diff(ux).min()), float(np.diff(uy).min())
    if sx != sy or sx != round(sx):
        raise ValueError(f"{METHOD} (KR-070 (d)): the point list is not a 2D lattice at one step (smallest spacing "
                         f"{sx:g} px along x, {sy:g} px along y)")
    return int(sx)


def _setup(result, settings):
    """(step, ix, iy, shape) of the run's lattice, refused with its cause when the points are not one."""
    q = settings.qoi
    if not q.has_strain:
        raise ValueError("the settings ask for displacement only (GPG row A9): there is no strain to compute")
    if q.strain_method.kind != METHOD:
        raise ValueError(f"{METHOD} strain was asked with strain method {q.strain_method.kind}; use "
                         "metrology.strain.strain_for_result")
    pts = settings.points
    if pts.kind == "line":
        raise ValueError(f"{METHOD} (KR-070 (d)) needs a 2D lattice at one step; row A7 is a line cut, which has no "
                         "neighbours across the line to form triangles")
    check_equal_scales(settings.scale)                    # lead ruling 25 (l), as strain_for_result
    step =_list_step(result.x, result.y) if pts.kind == "points" else pts.spacing
    try:
        ix, iy, shape = lattice_indices(result.x, result.y, step)
    except ValueError as err:
        raise ValueError(f"{METHOD} (KR-070 (d)): the points are not a 2D lattice at one step ({err})") from err
    if min(shape) < 2:
        raise ValueError(f"{METHOD} (KR-070 (d)) needs a 2D lattice: the points span {shape[1]} x {shape[0]} nodes, "
                         "so no lattice cell exists")
    return step, ix, iy, shape


def _used(ok: np.ndarray) -> list[np.ndarray]:
    """Per triangle kind, (ny - 1, nx - 1) bool: all three vertices of the triangle of cell (i, j) are usable."""
    ny, nx = ok.shape
    node = lambda dx, dy: ok[dy:ny - 1 + dy, dx:nx - 1 + dx]  # noqa: E731
    return [node(*a) & node(*b) & node(*c) for (a, b, c), _, _ in _TRIANGLES]


def _scatter(cell_values: np.ndarray, vertex, shape) -> np.ndarray:
    """A (ny - 1, nx - 1) per-cell array added onto the node at `vertex` (dx, dy) of each cell: (ny, nx)."""
    out = np.zeros(shape)
    dx, dy = vertex
    out[dy:shape[0] - 1 + dy, dx:shape[1] - 1 + dx] += cell_values
    return out


# ---------------------------------------------------------------- one frame
def _frame(fu: np.ndarray, fv: np.ndarray, ok: np.ndarray, step: int) -> dict:
    """Mean of the used incident triangles' gradients at every node, the count and the extents."""
    shape = ok.shape
    ny, nx = shape
    node = lambda f, dx, dy: f[dy:ny - 1 + dy, dx:nx - 1 + dx]  # noqa: E731
    sums = {g: np.zeros(shape) for g in _GRAD}
    count = np.zeros(shape, np.int64)
    for used, ((a, b, c), wx, wy) in zip(_used(ok), _TRIANGLES):
        for f, tag in ((fu, "u"), (fv, "v")):
            vals = [node(f, *vert) for vert in (a, b, c)]
            for name, w in ((f"d{tag}dx", wx), (f"d{tag}dy", wy)):
                g = (w[0] * vals[0] + w[1] * vals[1] + w[2] * vals[2]) / step
                g = np.where(used, g, 0.0)
                for vert in (a, b, c):
                    sums[name] += _scatter(g, vert, shape)
        for vert in (a, b, c):
            count += _scatter(used.astype(float), vert, shape).astype(np.int64)
    done = count > 0
    out = {name: np.where(done, sums[name] / np.where(done, count, 1), np.nan) for name in _GRAD}
    # extents in nodes: each used incident triangle spans its whole cell. Padded, t[j + 1, i + 1] is cell (i, j);
    # node (i, j) is a vertex of both triangles of cells (i, j) and (i - 1, j - 1), of T1 of cell (i - 1, j) and of
    # T2 of cell (i, j - 1) (a used T2 of (i - 1, j) or T1 of (i, j - 1) does not touch it and must not count)
    t1, t2 = (np.pad(u, ((1, 1), (1, 1))) for u in _used(ok))
    here, back = t1[1:, 1:] | t2[1:, 1:], t1[:-1, :-1] | t2[:-1, :-1]    # cells (i, j) and (i - 1, j - 1)
    west, north = t1[1:, :-1], t2[:-1, 1:]                               # T1 of (i - 1, j), T2 of (i, j - 1)
    out["extent_x"] = 1 + (back | west).astype(np.int64) + (here | north)
    out["extent_y"] = 1 + (back | north).astype(np.int64) + (here | west)
    out["count"] = count
    return out


# ---------------------------------------------------------------- the strain field
def _label(measure, est, step, vsg_mm) -> str:
    mm = "" if vsg_mm is None else (f" ({vsg_mm[0]:g} mm)" if vsg_mm[0] == vsg_mm[1]
                                    else f" ({vsg_mm[0]:g} x {vsg_mm[1]:g} mm)")
    return (f"{measure} strain, {METHOD} (GPG App. C.2), linear triangles on the lattice at step {step} px, diagonal "
            f"{DIAGONAL}, the mean over each point's used triangles, VSG {est.px} px{mm} ({est.label})")


def masked_strain(result, settings, mask=None) -> StrainField:
    """`fe_triangle_strain` with `mask` (P,) excluding points too (the `mask` of `strain.strain_for_result`)."""
    step, ix, iy, shape = _setup(result, settings)
    subset = settings.subset.size
    scale = None if settings.scale is None else (settings.scale.px_per_mm_x, settings.scale.px_per_mm_y)
    est = vsg(METHOD, subset, step)
    vsg_mm = None if scale is None else (est.px / float(scale[0]), est.px / float(scale[1]))
    ok = np.asarray(strain_points(result), dtype=bool)
    if mask is not None:
        ok = ok & np.asarray(mask, dtype=bool)[None, :]
    put = lambda a: to_grid(a, ix, iy, shape)  # noqa: E731
    ok_grid = (put(ok.astype(float)) > 0.5) & np.isfinite(put(result.u)) & np.isfinite(put(result.v))
    frames = [_frame(fu, fv, fok, step) for fu, fv, fok in zip(put(result.u), put(result.v), ok_grid)]
    take = lambda key: np.stack([f[key] for f in frames])[..., iy, ix]  # noqa: E731
    grads = {g: take(g) for g in _GRAD}
    count, n = take("count"), np.maximum(take("extent_x"), take("extent_y"))
    done = count > 0
    status = np.where(done, STRAIN_OK, np.where(ok, NO_WINDOW, NO_POINT)).astype(np.int8)
    flags = np.where(done & (count < FULL_TRIANGLES), int(Flag.REDUCED_WINDOW), 0).astype(np.uint16)
    vsg_pt = np.where(done, (n - 1) * step + subset, np.nan)
    stencil = np.where(done, STENCILS.index("triangle"), STENCILS.index("none")).astype(np.int8)   # R51 1.10 (c)
    exx, eyy, exy = strain_measures(*(grads[g] for g in _GRAD), settings.qoi.measure)
    sr = StrainResult(measure=settings.qoi.measure, gpg_method=settings.qoi.strain_method.gpg_method,
                      window_points=settings.qoi.effective_window, vsg_px=(est.px, est.px), exx=exx, eyy=eyy,
                      exy=exy, **grads)
    return StrainField(sr, _ro(status), _ro(flags), _ro(vsg_pt), _ro(vsg_pt), _ro(stencil), _ro(stencil), METHOD,
                       step, subset, None, est, vsg_mm, _label(settings.qoi.measure, est, step, vsg_mm))


def fe_triangle_strain(result, settings):
    """A StrainField from the triangulation of the valid data points (track B's strain_points)."""
    return masked_strain(result, settings)


def _frame_weights(ok: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """(2, K, ny, nx) d/dx and d/dy weights of each node on its OFFSETS neighbours (the mean over its used incident
    triangles) and the (ny, nx) triangle count."""
    shape = ok.shape
    w = np.zeros((2, len(OFFSETS)) + shape)
    count = np.zeros(shape)
    for used, (verts, wx, wy) in zip(_used(ok), _TRIANGLES):
        on = used.astype(float)
        for owner in verts:
            count += _scatter(on, owner, shape)
            for term, cx, cy in zip(verts, wx, wy):
                k = OFFSETS.index((term[0] - owner[0], term[1] - owner[1]))
                w[0, k] += _scatter(on * (cx / step), owner, shape)
                w[1, k] += _scatter(on * (cy / step), owner, shape)
    return w / np.where(count > 0, count, 1.0), count


def fe_operator(result, settings):
    """The same gradients in track B's StrainOperator layout (B3, lead ruling 51 1.10 (a)), so track A's sigma applies
    unchanged: one row per STRAIN_OK (frame, point), so a NO_WINDOW point has no row. `points` (R, 2) int64: the row's
    (frame, point index); `offsets` (R, K, 3) int64, K = 7 (`OFFSETS`): per entry the point index read and its lattice
    offset (dix, diy) in nodes, (-1, 0, 0) where the row reads none (no used triangle, or the interior centre);
    `weights` (R, K, 2) float64: per entry the weight of d/dX and of d/dY in 1/px, the same on u and on v (the FE
    gradient rows are one linear stencil), 0 on padding; `status` (F, P) int8: the field's STRAIN_STATUS."""
    step, ix, iy, shape = _setup(result, settings)
    ok = np.asarray(strain_points(result), dtype=bool)
    put = lambda a: to_grid(a, ix, iy, shape)  # noqa: E731
    ok_grid = (put(ok.astype(float)) > 0.5) & np.isfinite(put(result.u)) & np.isfinite(put(result.v))
    index = np.full(shape, -1, np.int64)
    index[iy, ix] = np.arange(ix.size)
    padded = np.pad(index, 1, constant_values=-1)
    cols = np.stack([padded[1 + iy + dy, 1 + ix + dx] for dx, dy in OFFSETS], axis=1)       # (P, K)
    lattice_offset = np.array(OFFSETS, np.int64)                                            # (K, 2): (dix, diy)
    points, offsets, weights = [], [], []
    status = np.full(ok.shape, NO_POINT, np.int8)
    for f, fok in enumerate(ok_grid):
        w, count = _frame_weights(fok, step)
        done = count[iy, ix] > 0
        status[f] = np.where(done, STRAIN_OK, np.where(ok[f], NO_WINDOW, NO_POINT))
        rows = np.flatnonzero(done)
        wx, wy = w[0][:, iy[rows], ix[rows]].T, w[1][:, iy[rows], ix[rows]].T              # (R_f, K)
        used = (wx != 0) | (wy != 0)
        points.append(np.stack([np.full(rows.size, f), rows], axis=1))
        offsets.append(np.concatenate([np.where(used, cols[rows], -1)[..., None],
                                       np.where(used[..., None], lattice_offset, 0)], axis=-1))
        weights.append(np.stack([wx, wy], axis=-1))
    return StrainOperator(_ro(np.concatenate(points).astype(np.int64)), _ro(np.concatenate(offsets).astype(np.int64)),
                          _ro(np.concatenate(weights).astype(np.float64)), _ro(status))
