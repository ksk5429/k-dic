"""Strain that survives an imperfect displacement field: a weighted least-squares plane over the usable points of
each node's window, flagged, with a stated enlargement of its uncertainty (RQ6 (a); D-166, D-166e).

Provenance: written by the TRAIN8 RQ6 builder from D-166 to D-166e (53 DECISIONS.md: "we can carry out analysis and
give results (displacement fields or strain fields) even if raw data are bad or imperfect"; "robust and reliable
results generation instead of accuracy with poor result"), KR-070 (PLS order 1), KR-071 (Eqn 7.3), KR-075 and
KR-080; the fit is `metrology.local_plane`, the measures are `metrology.strain.strain_measures`; no oracle or
third-party code.

How it differs from `metrology.strain` (which stays the method of record, unchanged): there a node whose own point
failed has no strain (NO_POINT), every point counts the same, and nothing states how much an incomplete window
costs. Here, per node of the lattice:
- the fit takes the usable points of the (2m + 1)^2 window (default m = 2, KR-070's PLS window) that the node can
  reach without crossing a barrier (a lattice node without a point, i.e. outside the ROI or inside a mask, and a
  DISCONTINUITY point), each with its quality weight (`post.quality`: 1, less for a doubtful point, 0 for a failed
  point or an OUTLIER);
- it needs `MIN_POINTS` = 5 [prop] points that are not on one line (a plane has 3 unknowns; 5 leave two residual
  degrees of freedom), otherwise the node is NO_WINDOW with NaN, as in `metrology.strain`;
- a node whose own point is missing still gets the strain of its window, flagged STRAIN_NO_CENTRE;
- flags (`post.quality.PostFlag`): STRAIN_INCOMPLETE (the window lacked a node), STRAIN_NO_CENTRE,
  STRAIN_ONE_SIDED (no point on one side along x or y), STRAIN_DOUBTFUL_INPUT (a doubtful point was used),
  STRAIN_HIGH_UNCERTAINTY (enlargement above `HIGH_FACTOR` = 3 [prop]);
- uncertainty. `gain_x`, `gain_y` (1/px): the standard deviation of d/dx and d/dy per px of standard deviation of a
  weight-1 point, a weight-w point taken as having 1/w times its variance. `factor_x`, `factor_y`: that gain over
  the gain of a complete window of weight-1 points, 1 / (h (2m + 1) sqrt(m (m + 1) / 3)); always >= 1, and 1 only
  for a complete, healthy window. With the result's per-point sigma_u, sigma_v (KR-080) the gradients also carry
  `sigma_dudx` ... `sigma_dvdy`, propagated through the fit's own coefficients. All of it is the predicted random
  part for independent points; neighbouring subsets overlap, and bias is not included.
The actual VSG per axis is stored as in KR-075: (span - 1) step + S, span the used points' extent in nodes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kdic.metrology.local_plane import plane_fits
from kdic.metrology.strain import NO_POINT, NO_WINDOW, STRAIN_OK, strain_measures
from kdic.post.quality import PostFlag
from kdic.result import MEASURES

MIN_POINTS = 5                   # [prop] the stated minimum of points in a window
HALF_WIDTH = 2                   # KR-070: PLS order 1, m = 2 (a 5 x 5 node window)
HIGH_FACTOR = 3.0                # [prop] above it the strain is flagged STRAIN_HIGH_UNCERTAINTY
METHOD = "RLS1"
_GRAD = ("dudx", "dudy", "dvdx", "dvdy")
ARRAYS = _GRAD + ("exx", "eyy", "exy", "status", "post_flags", "n_used", "gain_x", "gain_y", "factor_x", "factor_y",
                  "vsg_x_px", "vsg_y_px")
SIGMAS = tuple("sigma_" + g for g in _GRAD)
SIGMA_LABEL = ("predicted; random part only; independent points assumed (overlapping subsets are correlated); bias "
               "not included")


@dataclass(frozen=True, eq=False)
class RobustGridStrain:
    """Per node (and frame): gradients and strain (NaN unless status OK), `status` (`metrology.strain`'s codes),
    `post_flags`, `n_used`, the noise gains (1/px), the enlargement factors, the sigma of each gradient (None
    without per-point sigma) and the actual VSG per axis (px)."""

    measure: str
    step_px: int
    subset_px: int
    half_width: int
    min_points: int
    label: str
    dudx: np.ndarray
    dudy: np.ndarray
    dvdx: np.ndarray
    dvdy: np.ndarray
    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray
    status: np.ndarray
    post_flags: np.ndarray
    n_used: np.ndarray
    gain_x: np.ndarray
    gain_y: np.ndarray
    factor_x: np.ndarray
    factor_y: np.ndarray
    vsg_x_px: np.ndarray
    vsg_y_px: np.ndarray
    sigma_dudx: np.ndarray | None = None
    sigma_dudy: np.ndarray | None = None
    sigma_dvdx: np.ndarray | None = None
    sigma_dvdy: np.ndarray | None = None


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def full_window_gain(step_px: float, half_width: int) -> float:
    """The noise gain (1/px) of a complete window of weight-1 points: 1 / (h (2m + 1) sqrt(m (m + 1) / 3))."""
    m = int(half_width)
    return 1.0 / (float(step_px) * (2 * m + 1) * math.sqrt(m * (m + 1) / 3.0))


def label(measure: str, step_px: int, half_width: int, min_points: int) -> str:
    n = 2 * half_width + 1
    return (f"{measure} strain, {METHOD}: weighted least-squares plane over the usable points of a {n} x {n} node "
            f"window at step {step_px} px (at least {min_points} points, not on one line; never across a barrier)")


def _frame(u, v, w, barrier, no_strain, su, sv, doubtful, step, subset, m, min_points) -> dict:
    sigma = {} if su is None else {"u": su, "v": sv}
    fit = plane_fits({"u": u, "v": v}, w, half_width=m, min_points=min_points, barrier=barrier, sigma=sigma,
                     doubtful=doubtful)
    ok = fit.ok if no_strain is None else fit.ok & ~no_strain
    nan = lambda a: np.where(ok, a, np.nan)  # noqa: E731
    out = {"dudx": nan(fit.slope_x["u"] / step), "dudy": nan(fit.slope_y["u"] / step),
           "dvdx": nan(fit.slope_x["v"] / step), "dvdy": nan(fit.slope_y["v"] / step)}
    with np.errstate(invalid="ignore"):
        out["gain_x"], out["gain_y"] = nan(np.sqrt(fit.var_x) / step), nan(np.sqrt(fit.var_y) / step)
        full = full_window_gain(step, m)
        out["factor_x"], out["factor_y"] = out["gain_x"] / full, out["gain_y"] / full
        for key, (name, axis) in zip(SIGMAS, (("u", 0), ("u", 1), ("v", 0), ("v", 1))):
            out[key] = nan(np.sqrt(fit.slope_var[name][axis]) / step) if sigma else None
        high = ok & (np.fmax(out["factor_x"], out["factor_y"]) > HIGH_FACTOR)
    flags = np.zeros(ok.shape, np.uint16)
    for bit, where in ((PostFlag.STRAIN_INCOMPLETE, ~fit.complete), (PostFlag.STRAIN_NO_CENTRE, ~fit.centre_used),
                       (PostFlag.STRAIN_ONE_SIDED, fit.one_sided), (PostFlag.STRAIN_DOUBTFUL_INPUT, fit.doubtful_used),
                       (PostFlag.STRAIN_HIGH_UNCERTAINTY, high)):
        flags |= np.where(ok & where, int(bit), 0).astype(np.uint16)
    lost = np.zeros(ok.shape, bool) if no_strain is None else no_strain
    out["status"] = np.where(ok, STRAIN_OK, np.where(lost, NO_POINT, NO_WINDOW)).astype(np.int8)
    out["post_flags"], out["n_used"] = flags, fit.n
    out["vsg_x_px"] = nan((fit.span_x - 1) * step + subset)
    out["vsg_y_px"] = nan((fit.span_y - 1) * step + subset)
    return out


def _stack(value, shape, dtype, name):
    if value is None:
        return None
    a = np.asarray(value, dtype=dtype)
    try:
        return np.broadcast_to(a, shape).reshape((-1,) + shape[-2:])
    except ValueError as exc:
        raise ValueError(f"{name} must have the shape of u, {shape}, or broadcast to it; got {a.shape}") from exc


def robust_grid_strain(u, v, *, step_px: int, subset_px: int, half_width: int = HALF_WIDTH, weight=None,
                       barrier=None, no_strain=None, min_points: int = MIN_POINTS, measure: str = "green_lagrange",
                       sigma_u=None, sigma_v=None, doubtful=None) -> RobustGridStrain:
    """Strain of u, v on a lattice of step `step_px` (arrays (ny, nx) or (F, ny, nx); NaN = no value).

    weight: per-node fit weight >= 0 (default 1; 0 or a non-finite u or v: not in any fit). barrier: nodes no window
    may cross. no_strain: nodes that get no strain themselves (default: the barrier nodes). sigma_u, sigma_v: the
    per-point sigma (both or neither). doubtful: nodes whose use is flagged. Frames are independent."""
    if measure not in MEASURES:
        raise ValueError(f"unknown strain measure {measure!r}; choose one of {MEASURES}")
    for name, value, least in (("step_px", step_px, 1), ("half_width", half_width, 1), ("min_points", min_points, 4)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < least:
            raise ValueError(f"{name} must be an integer >= {least}, got {value!r}")
    if (sigma_u is None) != (sigma_v is None):
        raise ValueError("give both sigma_u and sigma_v, or neither")
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if u.shape != v.shape or u.ndim not in (2, 3):
        raise ValueError(f"u and v must share one shape (ny, nx) or (F, ny, nx), got {u.shape} and {v.shape}")
    shape = u.shape
    have = np.isfinite(u) & np.isfinite(v)
    w = np.where(have, 1.0 if weight is None else np.broadcast_to(np.asarray(weight, dtype=float), shape), 0.0)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weight must be finite and >= 0")
    fr = lambda a: a.reshape((-1,) + shape[-2:])  # noqa: E731
    bar, lost = _stack(barrier, shape, bool, "barrier"), _stack(no_strain, shape, bool, "no_strain")
    lost = bar if lost is None else lost
    su, sv = _stack(sigma_u, shape, float, "sigma_u"), _stack(sigma_v, shape, float, "sigma_v")
    dbt = _stack(doubtful, shape, bool, "doubtful")
    pick = lambda a, k: None if a is None else a[k]  # noqa: E731
    frames = [_frame(fr(u)[k], fr(v)[k], fr(w)[k], pick(bar, k), pick(lost, k), pick(su, k), pick(sv, k),
                     pick(dbt, k), int(step_px), int(subset_px), int(half_width), int(min_points))
              for k in range(fr(u).shape[0])]
    stack = {key: (None if frames[0][key] is None else np.stack([f[key] for f in frames]).reshape(shape))
             for key in frames[0]}
    exx, eyy, exy = strain_measures(*(stack[g] for g in _GRAD), measure)
    stack.update(exx=exx, eyy=eyy, exy=exy)
    return RobustGridStrain(measure, int(step_px), int(subset_px), int(half_width), int(min_points),
                            label(measure, int(step_px), int(half_width), int(min_points)),
                            **{k: (None if a is None else _ro(a)) for k, a in stack.items()})
