"""Strain on a displacement grid: WG, CD, PLS1 and PLS3 with valid-point windows (KR-070-072, KR-075; ARCH 6.5).

Provenance: written by the Lab Release 1.0 ENG-3 builder from KR-070, KR-071, KR-072, KR-075, ARCH 6.5 and GPG2
App. C (C.1, C.3, C.6) as KR and validation/GPG_NOTES.md quote them. The step and half-width conventions and the
full-window weights are S5's (`kdic.theory.kernels`), the VSG is S5's calculator (`kdic.metrology.vsg`). No oracle
or third-party code.

Grid convention (METRIC_DEFINITIONS F7): arrays (ny, nx) or (F, ny, nx), row = y (down), column = x, node spacing
`step_px` on both axes; u, v in px, Lagrangian, on the reference grid, so a grid slope divided by the step is d/dX.
- WG (C.1): the subset's own gradients (given); VSG about the subset size.
- CD (C.6): central differences over +-1 node; forward or backward where one neighbour is missing (GPG2:6287-6291),
  flagged REDUCED_WINDOW.
- PLS1, PLS3 (C.3): the centre slope of a least-squares polynomial of total degree 1 or 3 over (2m + 1)^2 nodes. A
  full window uses S5's node kernel; elsewhere the fit uses the valid nodes of the window that are 4-connected to the
  centre (a window never crosses a mask), flagged REDUCED_WINDOW, refused (NO_WINDOW) when rank-deficient. A PLS1
  value whose used nodes' column or row offsets do not sum to zero also carries the warning OFF_CENTRE_WINDOW (D-199c).
A node takes part only when its u and v are finite, it lies in the mask and (WG) its gradients are finite. Every
point stores its actual VSG per axis, (span - 1) step + S with span the window's extent in nodes (Eqn 7.3), and,
for CD, its stencil per axis (KR-075). A point that is not OK (NO_POINT, NO_WINDOW) has NaN gradients, strain and VSG
and the stencil "none" on both axes, whatever the measure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from scipy.linalg import solve_triangular

from kdic.metrology.vsg import VSGEstimate, check_equal_scales, one_pitch, strain_vsg_mm, vsg
from kdic.result import MEASURES, StrainResult
import kdic.status as status_mod  # by full name, not through kdic.__getattr__ (lead rulings 60 (e), 91 (f))
from kdic.status import Flag, Status
from kdic.theory.kernels import RANK_RTOL, STRAIN_METHODS, kernel, monomial_exponents

STENCILS = ("none", "central", "forward", "backward", "fit", "subset", "triangle")   # triangle: FE (R51 1.10 (c))
STRAIN_STATUS = ("OK", "NO_POINT", "NO_WINDOW")   # NO_POINT: displacement failed or masked; NO_WINDOW: too few nodes
STRAIN_OK, NO_POINT, NO_WINDOW = range(3)
_GPG = {"WG": "C.1", "CD": "C.6", "PLS1": "C.3", "PLS3": "C.3"}
_ORDER = {"PLS1": 1, "PLS3": 3}
_GRAD = ("dudx", "dudy", "dvdx", "dvdy")
POINT_ARRAYS = _GRAD + ("exx", "eyy", "exy", "status", "flags", "vsg_x_px", "vsg_y_px", "stencil_x", "stencil_y")


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class GridStrain:
    """Strain of every node: gradients, measure, status (STRAIN_STATUS), flags, actual VSG and stencils."""

    method: str
    measure: str
    step_px: int | None
    subset_px: int
    half_width: int | None
    vsg: VSGEstimate
    vsg_mm: tuple[float, float] | None
    label: str
    dudx: np.ndarray
    dudy: np.ndarray
    dvdx: np.ndarray
    dvdy: np.ndarray
    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray
    status: np.ndarray
    flags: np.ndarray
    vsg_x_px: np.ndarray
    vsg_y_px: np.ndarray
    stencil_x: np.ndarray
    stencil_y: np.ndarray


@dataclass(frozen=True, eq=False)
class StrainField:
    """Strain on the displacement points (F, P): the S1 `StrainResult` plus the per-point arrays of GridStrain."""

    strain: StrainResult
    status: np.ndarray
    flags: np.ndarray
    vsg_x_px: np.ndarray
    vsg_y_px: np.ndarray
    stencil_x: np.ndarray
    stencil_y: np.ndarray
    method: str
    step_px: int | None
    subset_px: int
    half_width: int | None
    vsg: VSGEstimate
    vsg_mm: tuple[float, float] | None
    label: str


# ---------------------------------------------------------------- measures (KR-072)
def strain_measures(dudx, dudy, dvdx, dvdy, measure: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(exx, eyy, exy), tensor shear, of the in-plane measure from H = F - I in the reference configuration:
    "small" and "gradient", the symmetric part of H (the gradients themselves are stored beside); "green_lagrange",
    (F^T F - I) / 2; "almansi", (I - (F F^T)^-1) / 2; "hencky", ln U = ln(F^T F) / 2 (KR-072)."""
    if measure not in MEASURES:
        raise ValueError(f"unknown strain measure {measure!r}; choose one of {MEASURES}")
    ux, uy, vx, vy = (np.asarray(a, dtype=float) for a in (dudx, dudy, dvdx, dvdy))
    if measure in ("small", "gradient"):
        return ux.copy(), vy.copy(), (uy + vx) / 2
    if measure == "green_lagrange":
        return ux + (ux * ux + vx * vx) / 2, vy + (uy * uy + vy * vy) / 2, (uy + vx + ux * uy + vx * vy) / 2
    f11, f12, f21, f22 = 1 + ux, uy, vx, 1 + vy
    if measure == "almansi":
        b11, b12, b22 = f11 * f11 + f12 * f12, f11 * f21 + f12 * f22, f21 * f21 + f22 * f22
        det = b11 * b22 - b12 * b12
        return (1 - b22 / det) / 2, (1 - b11 / det) / 2, b12 / det / 2
    c12 = f11 * f12 + f21 * f22
    c = np.stack([np.stack([f11 * f11 + f21 * f21, c12], -1), np.stack([c12, f12 * f12 + f22 * f22], -1)], -2)
    out = np.full(c.shape, np.nan)
    ok = np.isfinite(c).all(axis=(-2, -1))
    w, vec = np.linalg.eigh(c[ok])
    with np.errstate(divide="ignore", invalid="ignore"):
        out[ok] = np.einsum("nik,nk,njk->nij", vec, np.log(w) / 2, vec)
    return out[..., 0, 0], out[..., 1, 1], out[..., 0, 1]


# ---------------------------------------------------------------- one frame, one method
def _empty(shape) -> dict:
    nan = np.full(shape, np.nan)
    return {"dudx": nan.copy(), "dudy": nan.copy(), "dvdx": nan.copy(), "dvdy": nan.copy(),
            "done": np.zeros(shape, bool), "reduced": np.zeros(shape, bool), "span_x": np.zeros(shape, np.int64),
            "span_y": np.zeros(shape, np.int64), "stencil_x": np.zeros(shape, np.int8),
            "stencil_y": np.zeros(shape, np.int8), "off_centre": np.zeros(shape, bool)}


def _cd_axis(f: np.ndarray, ok: np.ndarray, axis: int, step: int):
    n = f.shape[axis]
    pad = [(0, 0), (0, 0)]
    pad[axis] = (1, 1)
    fp, okp = np.pad(f, pad, constant_values=np.nan), np.pad(ok, pad, constant_values=False)
    take = lambda a, k: np.take(a, np.arange(k, k + n), axis=axis)  # noqa: E731
    fwd, bwd = take(okp, 2), take(okp, 0)
    central, forward, backward = ok & fwd & bwd, ok & fwd & ~bwd, ok & bwd & ~fwd
    d = np.full(f.shape, np.nan)
    d[central] = ((take(fp, 2) - take(fp, 0)) / (2 * step))[central]
    d[forward] = ((take(fp, 2) - f) / step)[forward]
    d[backward] = ((f - take(fp, 0)) / step)[backward]
    stencil = np.select([central, forward, backward], [1, 2, 3], 0).astype(np.int8)
    return d, stencil


def _cd(fu, fv, ok, step) -> dict:
    out = _empty(fu.shape)
    for axis, tag in ((1, "x"), (0, "y")):
        du, st = _cd_axis(fu, ok, axis, step)
        dv, _ = _cd_axis(fv, ok, axis, step)
        out["dud" + tag], out["dvd" + tag], out["stencil_" + tag] = du, dv, st
        out["span_" + tag] = np.where(st == 1, 3, np.where(st > 1, 2, 0))
    out["done"] = (out["stencil_x"] > 0) & (out["stencil_y"] > 0)
    out["reduced"] = out["done"] & ((out["stencil_x"] != 1) | (out["stencil_y"] != 1))
    return out


def _fit_system(ok, i, j, m, order):
    """The window's valid nodes 4-connected to (i, j) (absolute rows, cols), the QR of the scaled design matrix,
    the monomials and the scale, or None when too few nodes or rank-deficient (shared with the strain operator)."""
    ny, nx = ok.shape
    i0, j0 = max(i - m, 0), max(j - m, 0)
    sub = ok[i0:min(i + m + 1, ny), j0:min(j + m + 1, nx)]
    lab, _ = ndimage.label(sub)
    rows, cols = np.nonzero(lab == lab[i - i0, j - j0])
    exps = monomial_exponents(order)
    if rows.size < len(exps):
        return None
    scale = m + 0.5                                       # S5's scaled coordinates (NSF section 6 item 1)
    xi, eta = (cols + j0 - j) / scale, (rows + i0 - i) / scale
    q, r = np.linalg.qr(np.stack([xi ** a * eta ** b for a, b in exps], axis=1))
    diag = np.abs(np.diag(r))
    if diag.min() <= RANK_RTOL * diag.max():
        return None
    return rows + i0, cols + j0, q, r, exps, scale


def _fit(fu, fv, ok, i, j, m, order):
    """Centre slopes, spans and off-centre or not of the fit over the window's valid nodes 4-connected to (i, j)."""
    got = _fit_system(ok, i, j, m, order)
    if got is None:
        return None
    rows, cols, q, r, exps, scale = got
    rhs = np.stack([fu[rows, cols], fv[rows, cols]], axis=1)
    coef = solve_triangular(r, q.T @ rhs)
    sx, sy = coef[exps.index((1, 0))] / scale, coef[exps.index((0, 1))] / scale
    return sx, sy, int(np.ptp(cols)) + 1, int(np.ptp(rows)) + 1, bool(np.sum(cols - j) or np.sum(rows - i))


def _pls(fu, fv, ok, step, m, order) -> dict:
    out = _empty(fu.shape)
    n = 2 * m + 1
    full = sliding_window_view(np.pad(ok, m, constant_values=False), (n, n)).all(axis=(-2, -1)) & ok
    for f, tag in ((fu, "u"), (fv, "v")):
        win = sliding_window_view(np.pad(np.where(ok, f, 0.0), m), (n, n))
        for q, axis in (("dx", "x"), ("dy", "y")):
            d = np.einsum("ijab,ab->ij", win, kernel(n, order, "square", q)) / step
            out[f"d{tag}d{axis}"][full] = d[full]
    out["done"] |= full
    out["span_x"][full] = out["span_y"][full] = n
    for i, j in np.argwhere(ok & ~full):
        got = _fit(fu, fv, ok, int(i), int(j), m, order)
        if got is None:
            continue
        sx, sy, out["span_x"][i, j], out["span_y"][i, j], off = got
        (out["dudx"][i, j], out["dvdx"][i, j]), (out["dudy"][i, j], out["dvdy"][i, j]) = sx / step, sy / step
        out["done"][i, j], out["reduced"][i, j], out["off_centre"][i, j] = True, True, off and order == 1   # D-199c
    out["stencil_x"][out["done"]] = out["stencil_y"][out["done"]] = STENCILS.index("fit")
    return out


def _wg(ok, grads) -> dict:
    out = _empty(ok.shape)
    for name, g in zip(_GRAD, grads):
        out[name][ok] = g[ok]
    out["done"] = ok.copy()
    out["span_x"][ok] = out["span_y"][ok] = 1
    out["stencil_x"][ok] = out["stencil_y"][ok] = STENCILS.index("subset")
    return out


# ---------------------------------------------------------------- the grid entry point
def _check(method, step_px, subset_px, half_width):
    if method not in STRAIN_METHODS:
        raise ValueError(f"unknown strain method {method!r}; choose one of {STRAIN_METHODS}")
    if method == "WG":
        if half_width is not None:
            raise ValueError("WG uses the subset's own gradient: it takes no half-width")
        return vsg("WG", subset_px, step_px)
    if isinstance(step_px, bool) or not isinstance(step_px, (int, np.integer)) or step_px < 1:
        raise ValueError(f"{method} needs the grid step in px (an integer >= 1), got {step_px!r}")
    if method == "CD":
        if half_width is not None:
            raise ValueError("CD takes no half-width (its window is 3 nodes, GPG2:6276)")
        return vsg("CD", subset_px, step_px)
    if half_width is None:
        raise ValueError(f"{method} needs its half-width m (a window of 2m + 1 nodes)")
    est = vsg("PLS", subset_px, step_px, half_width=half_width)
    unknowns, n = len(monomial_exponents(_ORDER[method])), 2 * half_width + 1
    if n * n < unknowns:                                  # review G5: refuse before any fit (KR-075 minimum)
        least = next(k for k in range(n, 2 * n + 3, 2) if k * k >= unknowns)
        raise ValueError(f"{method} needs a window of at least {least} x {least} nodes: its fit has {unknowns} "
                         f"unknowns and a {n} x {n} window ({n} points, row A9c) has {n * n} nodes")
    return est


def _label(method, measure, est, step, m, vsg_mm) -> str:
    window = {"WG": "the subset's own gradient", "CD": f"central differences over 3 nodes at step {step} px"}.get(
        method, f"a {2 * (m or 0) + 1} x {2 * (m or 0) + 1} node window at step {step} px")
    mm = "" if vsg_mm is None else f" ({vsg_mm[0]:g} mm)"           # one scale on both axes (lead ruling 25 (l))
    return f"{measure} strain, {method} (GPG App. {_GPG[method]}), {window}, VSG {est.px} px{mm} ({est.label})"


def grid_strain(u, v, *, method: str, step_px: int | None, subset_px: int, half_width: int | None = None,
                measure: str = "green_lagrange", valid=None, mask=None, gradients=None,
                px_per_mm: tuple[float, float] | None = None) -> GridStrain:
    """Strain of u, v on a lattice of step `step_px` (arrays (ny, nx) or (F, ny, nx); NaN = failed point).
    `valid` (same shape) and `mask` ((ny, nx)) exclude nodes; WG needs `gradients` = (dudx, dudy, dvdx, dvdy).
    `px_per_mm` = (x, y) adds the VSG in mm; unequal x and y are refused (lead ruling 25 (l)). Frames independent."""
    est = _check(method, step_px, subset_px, half_width)
    vsg_mm = strain_vsg_mm(est.px, px_per_mm)                # before any frame: refused under unequal scales
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if u.shape != v.shape or u.ndim not in (2, 3):
        raise ValueError(f"u and v must share one shape (ny, nx) or (F, ny, nx), got {u.shape} and {v.shape}")
    ok = np.isfinite(u) & np.isfinite(v)
    if valid is not None:
        ok &= np.broadcast_to(np.asarray(valid, dtype=bool), u.shape)
    if mask is not None:
        ok &= np.broadcast_to(np.asarray(mask, dtype=bool), u.shape)
    grads = None
    if method == "WG":
        if gradients is None or len(gradients) != 4:
            raise ValueError("WG needs the subset gradients (dudx, dudy, dvdx, dvdy) of every point")
        grads = [np.broadcast_to(np.asarray(g, dtype=float), u.shape).reshape((-1,) + u.shape[-2:])
                 for g in gradients]
        for g in grads:
            ok &= np.isfinite(g.reshape(u.shape))
    frames = []
    for k, (fu, fv, fok) in enumerate(zip(u.reshape((-1,) + u.shape[-2:]), v.reshape((-1,) + u.shape[-2:]),
                                          ok.reshape((-1,) + u.shape[-2:]))):
        if method == "WG":
            frames.append(_wg(fok, [g[k] for g in grads]))
        elif method == "CD":
            frames.append(_cd(fu, fv, fok, step_px))
        else:
            frames.append(_pls(fu, fv, fok, step_px, half_width, _ORDER[method]))
    stack = {key: np.stack([f[key] for f in frames]).reshape(u.shape) for key in frames[0]}
    done = stack["done"]
    for g in _GRAD:                       # review round 2 W2: CD fills each axis on its own; no window, no strain
        stack[g][~done] = np.nan
    stack["stencil_x"][~done] = stack["stencil_y"][~done] = STENCILS.index("none")
    status = np.where(done, STRAIN_OK, np.where(ok, NO_WINDOW, NO_POINT)).astype(np.int8)
    flags = (stack["reduced"] * Flag.REDUCED_WINDOW | stack["off_centre"] * Flag.OFF_CENTRE_WINDOW).astype(np.uint16)
    span = 0 if method == "WG" else step_px
    vx = np.where(done, (stack["span_x"] - 1) * span + subset_px, np.nan)
    vy = np.where(done, (stack["span_y"] - 1) * span + subset_px, np.nan)
    exx, eyy, exy = strain_measures(*(stack[g] for g in _GRAD), measure)
    arrays = dict(zip(_GRAD, (stack[g] for g in _GRAD)))
    arrays.update(exx=exx, eyy=eyy, exy=exy, status=status, flags=flags, vsg_x_px=vx, vsg_y_px=vy,
                  stencil_x=stack["stencil_x"], stencil_y=stack["stencil_y"])
    return GridStrain(method, measure, step_px, subset_px, half_width, est, vsg_mm,
                      _label(method, measure, est, step_px, half_width, vsg_mm),
                      **{k: _ro(a) for k, a in arrays.items()})


# ---------------------------------------------------------------- points <-> grid (S7 DisplacementResult)
def lattice_indices(x, y, step: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Lattice indices (ix, iy) of points on a lattice of `step` px, from their own minimum, and the grid shape."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    fx, fy = (x - x.min()) / step, (y - y.min()) / step
    ix, iy = np.rint(fx).astype(np.int64), np.rint(fy).astype(np.int64)
    if not (np.array_equal(ix, fx) and np.array_equal(iy, fy)):
        raise ValueError(f"the points are not on a lattice of step {step} px; CD and PLS need one")
    shape = (int(iy.max()) + 1, int(ix.max()) + 1)
    if np.unique(iy * shape[1] + ix).size != ix.size:
        raise ValueError("a lattice node is listed twice")
    return ix, iy, shape


def to_grid(values, ix, iy, shape) -> np.ndarray:
    """(..., P) values onto the (..., ny, nx) grid, NaN where no point."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape[:-1] + tuple(shape), np.nan)
    out[..., iy, ix] = values
    return out


def _method(settings) -> tuple[str, int | None]:
    """(method, half-width) of row A9, refused in the strain API's words when the run's points cannot carry it."""
    q, pts = settings.qoi, (one_pitch(settings.points) if settings.qoi.has_strain else settings.points)   # E9
    if not q.has_strain:
        raise ValueError("the settings ask for displacement only (GPG row A9): there is no strain to compute")
    kind = q.strain_method.kind                           # FE_triangle: KR-070 (d), track F's strain_fe (D-81j)
    if kind == "FE_triangle" and pts.kind == "line":      # strain_fe._setup's words (tested equal)
        raise ValueError(f"{kind} (KR-070 (d)) needs a 2D lattice at one step; row A7 is a line cut, which has no "
                         "neighbours across the line to form triangles")
    method, m = (f"PLS{q.strain_method.order}", (q.window_points - 1) // 2) if kind == "PLS" else (kind, None)
    if method not in ("WG", "FE_triangle"):
        if pts.kind not in ("lattice", "band"):
            raise ValueError(f"{method} needs a lattice of points; row A7 is a {pts.kind}, which has no 2D neighbours")
        _check(method, pts.spacing, settings.subset.size, m)
    check_equal_scales(settings.scale)                    # lead ruling 25 (l): never a mixed frame
    return method, m


def check_strain_settings(settings) -> None:
    """The strain API's public settings check (lead ruling 58 1.23 (b)): strain_for_result's refusals, data-free."""
    _method(settings)


def strain_for_result(result, settings, *, mask=None) -> StrainField:
    """Strain of a `DisplacementResult` with the strain settings of row A9 (method, measure, window), the step of
    row A7 and the subset of row A6. `mask` (P,) excludes points. Only `strain_points` enter (status CONVERGED, no
    bit of `status.STRAIN_EXCLUDED_FLAGS`)."""
    method, m = _method(settings)
    if method == "FE_triangle":
        from kdic.metrology.strain_fe import masked_strain  # noqa: PLC0415 (strain_fe imports this module)
        return masked_strain(result, settings, mask)
    pts, subset = one_pitch(settings.points), settings.subset.size
    scale = None if settings.scale is None else (settings.scale.px_per_mm_x, settings.scale.px_per_mm_y)
    valid = strain_points(result)                         # contract rule 3: one predicate (KR-090, KR-075)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)[None, :]
    grads = None
    if method == "WG":
        grads = [getattr(result, "sf_" + g) for g in _GRAD]
        if any(g is None for g in grads):
            raise ValueError("WG needs the subset gradients sf_dudx, sf_dudy, sf_dvdx, sf_dvdy in the result")
    step = None if pts.kind == "points" else pts.spacing
    if method == "WG" and step is None:
        put, take, ix = (lambda a: np.asarray(a, dtype=float)[:, None, :]), (lambda a: a[:, 0, :]), None
    else:
        ix, iy, shape = lattice_indices(result.x, result.y, step)
        put, take = (lambda a: to_grid(a, ix, iy, shape)), (lambda a: a[..., iy, ix])
    gs = grid_strain(put(result.u), put(result.v), method=method, step_px=step, subset_px=subset, half_width=m,
                     measure=settings.qoi.measure, valid=put(valid) > 0.5,
                     gradients=None if grads is None else [put(g) for g in grads], px_per_mm=scale)
    per = {k: _ro(take(getattr(gs, k))) for k in POINT_ARRAYS}
    sr = StrainResult(measure=gs.measure, gpg_method=settings.qoi.strain_method.gpg_method,
                      window_points=settings.qoi.effective_window, vsg_px=(gs.vsg.px, gs.vsg.px),
                      **{k: per[k] for k in _GRAD + ("exx", "eyy", "exy")})
    return StrainField(sr, per["status"], per["flags"], per["vsg_x_px"], per["vsg_y_px"], per["stencil_x"],
                       per["stencil_y"], method, step, subset, m, gs.vsg, gs.vsg_mm, gs.label)


def strain_points(result, *, exclude_flags=None) -> np.ndarray:
    """(F, P) bool: status CONVERGED and no bit of `exclude_flags` (default `status.STRAIN_EXCLUDED_FLAGS`), the one
    predicate of the points that enter a strain window (plan S8/S9 contract rule 3). The constant is read at call
    time, so S7b's value (D-81a: Flag(0)) needs no line here."""
    bits = int(status_mod.STRAIN_EXCLUDED_FLAGS if exclude_flags is None else exclude_flags)
    ok = np.asarray(result.status) == Status.CONVERGED
    if bits and result.flags is not None:
        ok &= (np.asarray(result.flags).astype(np.int64) & bits) == 0
    ok.setflags(write=False)
    return ok
