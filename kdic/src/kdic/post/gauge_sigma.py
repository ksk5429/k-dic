"""The gauge sigma of `post.gauges` (KR-223 (c); plan S8 track G, G2; lead ruling 51 1.10 (a), 1.11 (d), (e)).

Provenance: written by the S8 track G builder from KR-112, KR-223, the plan's G2 and rule 3 and lead ruling 51
(specification level), split out of `post/gauges.py` to keep each module within 400 lines (KR-155); no third-party
code.

A gauge of the small-strain or gradient measure is a linear form in u and v, the mean of B3's strain operator rows of
its points (`gauge_forms`); a gauge of the Green-Lagrange, Almansi or Hencky measure is its first-order form, the
mean of J_i . (row i) with J_i the measure's Jacobian in the gradient at point i's measured gradient (A4's
`propagate._jacobians`, the form A uses for WG), labelled "first order". The extensometer's first-order form is the
deformed unit vector on its two points (`extensometer_form`). Each form's sigma comes from A's
`metrology.propagate.linear_operator_sigma` with A's label (`propagate_form`). A WG gauge's sigma is the upper bound
sum_i |w_i| sigma_i, the mean of its points' WG sigmas (A's `wg_strain_sigma`; perfect positive correlation,
Cauchy-Schwarz), labelled UPPER_BOUND, because the WG block keeps no cross-point covariance (lead ruling 51 1.11 (e)).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

import kdic._testing as _testing   # by full name, not through kdic.__getattr__ (lead ruling 60 (e))

COMPONENTS = ("exx", "eyy", "exy")
GRADIENTS = ("dudx", "dudy", "dvdx", "dvdy")
LINEAR_MEASURES = ("small", "gradient")
UPPER_BOUND = "upper bound: the WG block keeps no cross-point covariance"
NO_GRADIENT = ("not computed: the first-order gauge sigma of the {measure} measure needs the displacement gradients "
               "of the strain field, which this input does not carry; fix: give the strain field (or a strain folder "
               "with its gradient columns)")
_LINEAR_JAC = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0.5, 0.5, 0]], dtype=float)   # exx, eyy, exy of the gradient


@dataclass(frozen=True, eq=False)
class LinearForm:
    """A linear QOI q_f = sum(w_u[f] * u[f]) + sum(w_v[f] * v[f]) over the result's points, per frame (F, P)."""

    w_u: np.ndarray
    w_v: np.ndarray


# ------------------------------------------------------------------ linear forms (G2)
def gauge_forms(op, take, n_points: int, jac=None) -> dict[str, LinearForm]:
    """The gauge means as linear forms: per frame f, the mean over the points take[f] of J . (their rows of B3's
    operator) (lead ruling 51 1.10 (a)): op.points (R, 2) (frame, point), op.offsets (R, K, 3) (the point read,
    -1 for padding, and the lattice offset), op.weights (R, K, 2) (the weight on u, or v, of d/dX and of d/dY), so
    dudx = sum(w[..., 0] u), dudy = sum(w[..., 1] u), dvdx = sum(w[..., 0] v), dvdy = sum(w[..., 1] v). jac: None
    (small strain: exx = dudx, eyy = dvdy, exy = (dudy + dvdx) / 2) or (F, P, 3, 4), d(exx, eyy, exy) / d(dudx,
    dudy, dvdx, dvdy) per point (the first-order form). A taken point without a row (no strain window) is refused."""
    take = np.asarray(take, dtype=bool)
    pts, idx = np.asarray(op.points, dtype=np.int64), np.asarray(op.offsets, dtype=np.int64)[..., 0]
    w = np.asarray(op.weights, dtype=float)
    n_f = take.shape[0]
    sel = np.flatnonzero(take[pts[:, 0], pts[:, 1]])
    counts = np.bincount(pts[sel, 0], minlength=n_f)
    if not np.array_equal(counts, take.sum(axis=1)):
        raise ValueError("a gauge point has no row in the strain operator (a point without a strain window)")
    f, p = pts[sel, 0], pts[sel, 1]
    j = np.broadcast_to(_LINEAR_JAC, (sel.size, 3, 4)) if jac is None else np.asarray(jac, dtype=float)[f, p]
    scale = 1.0 / counts[f]
    wx, wy = w[sel, :, 0] * scale[:, None], w[sel, :, 1] * scale[:, None]
    used = idx[sel] >= 0
    at = (np.broadcast_to(f[:, None], used.shape)[used], idx[sel][used])
    out = {}
    for k, c in enumerate(COMPONENTS):
        w_u, w_v = np.zeros((n_f, n_points)), np.zeros((n_f, n_points))
        np.add.at(w_u, at, (j[:, k, 0, None] * wx + j[:, k, 1, None] * wy)[used])
        np.add.at(w_v, at, (j[:, k, 2, None] * wx + j[:, k, 3, None] * wy)[used])
        out[c] = LinearForm(w_u, w_v)
    return out


def extensometer_form(result, i0: int, i1: int) -> LinearForm:
    """First-order form of the elongation: e_f . (d1 - d0), e_f the unit vector of the deformed line at frame f."""
    dx = (result.x[i1] - result.x[i0]) + (result.u[:, i1] - result.u[:, i0])
    dy = (result.y[i1] - result.y[i0]) + (result.v[:, i1] - result.v[:, i0])
    norm = np.hypot(dx, dy)
    w_u, w_v = np.zeros(result.u.shape), np.zeros(result.u.shape)
    w_u[:, i1], w_u[:, i0], w_v[:, i1], w_v[:, i0] = dx / norm, -dx / norm, dy / norm, -dy / norm
    return LinearForm(w_u, w_v)


def propagate_form(result, form, report):
    """(sigma (F,), label, reason) of a dense form through A's `linear_operator_sigma`: one row of A's LinearForm per
    frame with report[f] >= 0, stored at that point, reading the gauge's support (the points where the frame's weights
    are not zero); A's stationary form takes each support point's own predicted (u, v) covariance (lead ruling 58
    1.28 (a), 1.31 (b)), so the report point only names the cell the row's sigma is stored in. A refusal of A's is
    "not computed"."""
    from kdic.metrology import propagate  # noqa: PLC0415
    report = np.asarray(report, dtype=np.int64)
    frames = np.flatnonzero(report >= 0)
    sigma = np.full(result.n_frames, np.nan)
    cols = [np.flatnonzero((form.w_u[f] != 0) | (form.w_v[f] != 0)) for f in frames]
    if not cols:
        return sigma, None, None
    index = np.full((frames.size, max(c.size for c in cols)), -1, np.int64)
    weights = np.zeros(index.shape + (2,))
    for r, (f, c) in enumerate(zip(frames, cols)):
        index[r, :c.size], weights[r, :c.size, 0], weights[r, :c.size, 1] = c, form.w_u[f, c], form.w_v[f, c]
    rows = np.stack([frames, report[frames]], axis=1)
    if _testing.mutant_is("T15"):        # teeth T15: independent-noise sigma, the points' correlation ignored
        return _independent(result, form, frames, cols), "independent-noise sigma (teeth T15 mutant)", None
    try:
        q = propagate.linear_operator_sigma(result, propagate.LinearForm(points=rows, index=index, weights=weights))
    except ValueError as exc:            # A's refusals (no predicted sigma, a shape it does not take)
        return None, None, f"not computed: {exc}"
    if q.sigma is None:
        return None, None, q.reason
    sigma[frames] = np.asarray(q.sigma)[frames, report[frames]]
    return sigma, q.label, None


def _independent(result, form, frames, cols) -> np.ndarray:
    """Teeth T15's mutant (KR-223 (e)): a gauge's sigma as if its points' errors were independent,
    sqrt(sum_k w_u^2 sigma_u^2 + 2 w_u w_v cov_uv + w_v^2 sigma_v^2), the subset overlap ignored."""
    sigma = np.full(result.n_frames, np.nan)
    su, sv = np.asarray(result.sigma_u, float), np.asarray(result.sigma_v, float)
    cuv = np.zeros(su.shape) if result.cov_uv is None else np.asarray(result.cov_uv, float)
    for f, c in zip(frames, cols):
        wu, wv = form.w_u[f, c], form.w_v[f, c]
        sigma[f] = np.sqrt(np.sum(wu * wu * su[f, c] ** 2 + 2 * wu * wv * cuv[f, c] + wv * wv * sv[f, c] ** 2))
    return sigma


# ------------------------------------------------------------------ the route per strain field, the area gauges
@dataclass(frozen=True, eq=False)
class SigmaContext:
    """How the area gauges of one strain field get their sigma: kind "wg" (the points' WG sigmas, for the bound),
    "form" (B3's operator and, for a nonlinear measure, the Jacobian per point), or None with the reason."""

    kind: str | None
    reason: str | None = None
    op: Any = None
    jac: Any = None
    per_point: Mapping | None = None
    label: str | None = None


def _wg_view(strain):
    """The WG field as A's `wg_strain_sigma` reads it, from a StrainInput without its field object."""
    grads = (None,) * 4 if strain.grad is None else strain.grad
    return SimpleNamespace(method="WG", strain=SimpleNamespace(measure=strain.measure, **dict(zip(GRADIENTS, grads))),
                           status=np.where(np.asarray(strain.ok, dtype=bool), 0, 1))


def sigma_context(result, settings, strain) -> SigmaContext:
    """The sigma route of the area gauges on `strain` (a post.gauges.StrainInput)."""
    from kdic.metrology import propagate  # noqa: PLC0415
    linear = strain.measure in LINEAR_MEASURES
    if not linear and strain.grad is None and strain.field is None:
        return SigmaContext(None, NO_GRADIENT.format(measure=strain.measure))
    if strain.method == "WG":
        per = propagate.wg_strain_sigma(result, strain.field if strain.field is not None else _wg_view(strain))
        if per["exx"].sigma is None:
            return SigmaContext(None, per["exx"].reason)
        return SigmaContext("wg", per_point={c: per[c].sigma for c in COMPONENTS},
                            label=f"{per['exx'].label}; {UPPER_BOUND}")
    jac = label = None
    if not linear:
        jac = propagate._jacobians(*strain.grad, strain.measure)
        label = propagate.FIRST_ORDER.format(measure=strain.measure)
    from kdic.metrology import strain_operator as so  # noqa: PLC0415
    return SigmaContext("form", op=so.strain_operator(result, settings), jac=jac, label=label)


def area_sigma(result, ctx: SigmaContext, take, counts):
    """(sigma per component, each (F,), label, reason) of one rectangle or polygon gauge with points take (F, P)."""
    if ctx.kind is None:
        return None, None, ctx.reason
    if ctx.kind == "wg":
        if _testing.mutant_is("T15"):    # teeth T15: the points' sigmas as independent (their mean / sqrt(n))
            return ({c: np.array([np.sqrt(np.mean(ctx.per_point[c][f][take[f]] ** 2) / counts[f]) if counts[f]
                                  else np.nan for f in range(take.shape[0])]) for c in COMPONENTS},
                    "independent-noise sigma (teeth T15 mutant)", None)
        return ({c: np.array([np.mean(ctx.per_point[c][f][take[f]]) if counts[f] else np.nan
                              for f in range(take.shape[0])]) for c in COMPONENTS}, ctx.label, None)
    try:
        forms = gauge_forms(ctx.op, take, result.n_points, ctx.jac)
    except ValueError as exc:
        return None, None, f"not computed: {exc}"
    report = np.where(counts > 0, np.asarray(take).argmax(axis=1), -1)       # each frame's first valid point
    sigma, label = {}, None
    for c, form in forms.items():
        sigma[c], label, why = propagate_form(result, form, report)
        if sigma[c] is None:
            return None, None, why
    return sigma, label if ctx.label is None else f"{label}; {ctx.label}", None
