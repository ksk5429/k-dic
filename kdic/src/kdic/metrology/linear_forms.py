"""Covariance of linear forms of a displacement field: the stationary approximation and the exact influence form
(KR-223 statement items 2 and 3, acceptance (d); ARCH 6.4 item 4; plan S8 section 2 rule 3, track A, A4).

Provenance: written by the S8 track A builder from KR-223 (specification level), the plan's rule 3 and theory: the
variance of a linear form of correlated errors, S5's kernel autocorrelation K*K (`theory.kernels`, NSF section 6 item
4) and S6's influence functions (`metrology.uncertainty`); no oracle or third-party code.

A row r reads one frame f_r and M linear forms of it at once:
    q_rm = sum_k W[r, k, m, 0] u[f_r, i_rk] + W[r, k, m, 1] v[f_r, i_rk]     (i_rk = -1: padding, weight 0),
so the four gradients of a strain operator come out with their 4 x 4 covariance (R, M, M), and a gauge is M = 1.

Stationary (KR-223: "local sigma times the kernel autocorrelation K*K"): the errors of two points d px apart are
correlated as rho(d) = (K*K)(d) / (K*K)(0), K the subset's value kernel of the run's shape-function degree and window
(S5), with the pixel autocorrelation convolved in under the correlated model (`theory.kernels.noise_covariance`).
Each entry carries its own local sigma (lead ruling 58 1.28 (a): KR-223's C_e(x, x') = sigma(x) sigma(x') rho(x - x')
for heteroscedastic correlated noise; the stationary part is rho alone): with S_a the symmetric square root of entry
a's own predicted (u, v) covariance (2 x 2),
    Cov(e_a, e_b) = rho(x_b - x_a) S_a S_b,    Cov_mn = sum_a sum_b rho(x_b - x_a) (S_a W[a, m])^T (S_b W[b, n]),
so Cov(e_a, e_a) is a's own covariance, the whole covariance is positive semi-definite, and with cov_uv = 0 the u and
v parts are sigma_u(a) sigma_u(b) rho and sigma_v(a) sigma_v(b) rho exactly. (Rounds 1 and 2 took the row point's
covariance for every entry; ruling 58 1.28 (a) corrected that after KR-223 (d) failed on VD-SY-NR20, disclosed in
plans/logs/S8A.md.)
Exact (KR-223: "delta u_i = sum_x a_i(x) e(x)"): A_m(x) = sum_k W[k, m, 0] a_u,i_k(x) + W[k, m, 1] a_v,i_k(x) over the
reference pixels, a the influence functions of S6 at the solution (u and v are the scaled parameters 0 and n_mono,
order 0, so they are in px), and
    Cov_mn = sum_x A_m(x) A_n(x) s^2(x)                                   (independent pixel noise)
    Cov_mn = sum_x sum_x' A_m(x) s(x) rho_pix(x' - x) s(x') A_n(x')      (correlated, |lag| <= 3 px)
with s^2 the S6 residual noise variance of the subsets that cover x (their mean where several cover it; at q = 0 on
one image every subset gives the same value). NaN where any influence or variance is NaN.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import convolve2d

from kdic.theory.kernels import kernel, kernel_autocorrelation, noise_covariance

WINDOW_OF_SHAPE = {"square": "square", "circle": "disc"}     # settings Subset.shape -> theory window
CHUNK_ROWS = 1024                                            # rows per stationary block (memory bound)
# Lead ruling 45 (a): the domain of S8.lab_linear_form_two_orders (one linear or bilinear form summed in two orders),
# n * sum|t_i| <= 4.5e3, the two-order rounding bound 2 gamma_n sum|t_i|; each test asserts it from its own fixture.
TWO_ORDER_DOMAIN = 4.5e3


@dataclass(frozen=True)
class PairImages:
    """The pair of frame `frame` as the run correlated it (rule 3): paths, LoadedImages or arrays (float arrays need
    full_scale); current None means q = 0 on the reference alone (KR-073 (c), ruling 45 (b)); noise: the run's
    NoiseModel or sigma_I in GL (None: the run's recorded noise model of the pair, else single-image estimates);
    mask: the ROI mask image of a mask-ROI run (a path, LoadedImage or bool array; `run_mask.mask_of_run`);
    image_pair: the run's own prepared pair of these images (`PairSolver.pair`, the "image_pair" of plan S7b rule 6),
    which the exact form then uses instead of building the pair again (AUD2-ENGINE round 4b-G; None: built);
    profile: the run's analysis profile (`kdic.robust.profile`; None: the one default), under which the points are
    solved again and a pair is built (D-166e's saturation rule under "robust" only; unit FIX-GATE2, ruling 240)."""

    reference: Any
    current: Any = None
    noise: Any = None
    frame: int = 0
    full_scale: float | None = None
    mask: Any = None
    image_pair: Any = None
    profile: str | None = None


@dataclass(frozen=True)
class LinearForm:
    """One linear QOI per row: points (R, 2) (frame, point) where it is reported; index (R, K) the points it reads
    (-1 padding); weights (R, K, 2) on u and on v."""

    points: Any
    index: Any
    weights: Any


def pair_of(result, images) -> PairImages:
    """PairImages as given, or frame 0's pair from the run's image list (images[pair_ref_index[0]],
    images[frame_index[0]]); with no noise given, the run's recorded noise model of that pair (rule 3: never
    re-derived), else single-image estimates."""
    if not isinstance(images, PairImages):
        listed = list(images)
        images = PairImages(listed[int(result.pair_ref_index[0])], listed[int(result.frame_index[0])])
    if images.noise is not None:
        return images
    docs = result.blocks.get("noise_model") or []
    doc = docs[min(int(images.frame), len(docs) - 1)] if docs else None
    model = noise_from_document(doc) if isinstance(doc, dict) else None
    return images if model is None else dataclasses.replace(images, noise=model)


def subset_correlation(size: int, degree: int, shape: str = "square", pixel_rho=None) -> np.ndarray:
    """rho(d) of two subset centres d px apart, (2h + 1, 2h + 1) with row = dy + h, column = dx + h, rho(0) = 1."""
    k = kernel(int(size), int(degree), WINDOW_OF_SHAPE[shape], "value")
    c = kernel_autocorrelation(k) if pixel_rho is None else noise_covariance(k, 1.0, np.asarray(pixel_rho, float))
    c = c / c[c.shape[0] // 2, c.shape[1] // 2]
    c.setflags(write=False)
    return c


def _rho_of(dx, dy, rho):
    h = rho.shape[0] // 2
    inside = (np.abs(dx) <= h) & (np.abs(dy) <= h)
    return np.where(inside, rho[np.clip(dy + h, 0, 2 * h), np.clip(dx + h, 0, 2 * h)], 0.0)


def stationary_cov(x, y, points, index, weights, sigma_u, sigma_v, cov_uv, rho) -> np.ndarray:
    """(R, M, M) stationary covariance of the rows' forms.

    x, y (P,) point centres (integer px); points (R, 2) (frame, point) of each row (its frame); index (R, K);
    weights (R, K, M, 2); sigma_u, sigma_v, cov_uv (F, P) predicted (each entry's own local sigma); rho from
    `subset_correlation`."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    index, weights = np.asarray(index, np.int64), np.asarray(weights, np.float64)
    n_rows, m = index.shape[0], weights.shape[2]
    out = np.empty((n_rows, m, m))
    f = np.asarray(points)[:, 0]
    root = sqrt_cov2(sigma_u, sigma_v, cov_uv)                      # (F, P, 2, 2)
    own = np.empty(np.shape(sigma_u) + (2, 2))                      # each point's own covariance
    own[..., 0, 0], own[..., 1, 1] = np.asarray(sigma_u, np.float64) ** 2, np.asarray(sigma_v, np.float64) ** 2
    own[..., 0, 1] = own[..., 1, 0] = np.asarray(cov_uv, np.float64)
    for start in range(0, n_rows, CHUNK_ROWS):
        sl = slice(start, start + CHUNK_ROWS)
        idx = index[sl]
        used = idx >= 0
        safe = np.where(used, idx, 0)
        xk, yk = np.rint(x[safe]).astype(np.int64), np.rint(y[safe]).astype(np.int64)
        r = _rho_of(xk[:, None, :] - xk[:, :, None], yk[:, None, :] - yk[:, :, None], rho)
        r = np.where(used[:, :, None] & used[:, None, :], r, 0.0)
        r = np.where(np.eye(idx.shape[1], dtype=bool)[None], 0.0, r)  # an entry with itself: its own Sigma below
        w = np.where(used[:, :, None, None], weights[sl], 0.0)
        s_ent = np.where(used[:, :, None, None], root[f[sl][:, None], safe], 0.0)
        sw = np.einsum("rkdc,rkmc->rkdm", s_ent, w)                  # S_a W[a]
        sig = np.where(used[:, :, None, None], own[f[sl][:, None], safe], 0.0)
        # S_a S_a is Sigma_a in exact arithmetic; the entry's own term takes Sigma_a itself, so a one-point form
        # gives the point's own predicted sigma bit for bit (rho(0) = 1).
        out[sl] = np.einsum("rkdm,rkl,rldn->rmn", sw, r, sw) + np.einsum("rkmc,rkcd,rknd->rmn", w, sig, w)
    return out


def sqrt_cov2(sigma_u, sigma_v, cov_uv) -> np.ndarray:
    """(..., 2, 2) symmetric square roots of the (u, v) covariances [[su^2, c], [c, sv^2]]: for a 2 x 2 positive
    semi-definite M, sqrt(M) = (M + s I) / sqrt(tr M + 2 s) with s = sqrt(det M) (det clipped at 0 for rounding);
    a zero covariance gives zero, NaN stays NaN."""
    su2, sv2, c = np.asarray(sigma_u, np.float64) ** 2, np.asarray(sigma_v, np.float64) ** 2, np.asarray(cov_uv, float)
    s = np.sqrt(np.maximum(su2 * sv2 - c * c, 0.0))
    t = np.sqrt(su2 + sv2 + 2 * s)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where(t > 0, 1.0 / np.where(t > 0, t, 1.0), np.where(np.isnan(t), np.nan, 0.0))
    out = np.empty(np.shape(su2) + (2, 2))
    out[..., 0, 0], out[..., 1, 1] = (su2 + s) * inv, (sv2 + s) * inv
    out[..., 0, 1] = out[..., 1, 0] = c * inv
    return out


def exact_cov(xs, ys, influence, s2, geometry, n_mono: int, index, weights, pixel_rho=None) -> np.ndarray:
    """(R, M, M) exact covariance of the rows' forms from S6's influence functions.

    xs, ys (n,) the centres of the points the rows read; influence (n, n_p, n_pix) at their solutions; s2 (n, n_pix)
    residual noise variance; index (R, K) into these n points (-1 padding); weights (R, K, M, 2); pixel_rho the
    (7, 7) pixel autocorrelation table of the correlated model (`uncertainty.rho_table`), or None (independent)."""
    xs, ys = np.rint(np.asarray(xs, np.float64)).astype(np.int64), np.rint(np.asarray(ys, np.float64)).astype(np.int64)
    index, weights = np.asarray(index, np.int64), np.asarray(weights, np.float64)
    m = weights.shape[2]
    out = np.full((index.shape[0], m, m), np.nan)
    for r in range(index.shape[0]):
        used = index[r] >= 0
        sel, w = index[r][used], weights[r][used]
        px = xs[sel][:, None] + geometry.dx[None, :]
        py = ys[sel][:, None] + geometry.dy[None, :]
        x0, y0 = int(px.min()), int(py.min())
        shape = (int(py.max()) - y0 + 1, int(px.max()) - x0 + 1)
        cy, cx = (py - y0).ravel(), (px - x0).ravel()
        a = np.zeros((m,) + shape)
        for c, comp in ((0, 0), (1, n_mono)):
            contrib = w[:, :, c][:, :, None] * influence[sel, comp, :][:, None, :]      # (k, M, n_pix)
            for j in range(m):
                np.add.at(a[j], (cy, cx), contrib[:, j, :].ravel())
        total, count = np.zeros(shape), np.zeros(shape)
        np.add.at(total, (cy, cx), s2[sel].ravel())
        np.add.at(count, (cy, cx), 1.0)
        var = np.where(count > 0, total / np.where(count > 0, count, 1.0), 0.0)
        if pixel_rho is None:
            out[r] = np.einsum("mhw,nhw,hw->mn", a, a, var)
            continue
        b = a * np.sqrt(var)
        rho = np.asarray(pixel_rho, np.float64)
        for j in range(m):
            smooth = convolve2d(b[j], rho, mode="same")              # rho is symmetric: rho(-d) = rho(d)
            out[r, :, j] = np.einsum("mhw,hw->m", b, smooth)
    return out


def noise_from_document(doc):
    """The S5 NoiseModel a run recorded in its noise_model block (reference and current curves, autocorrelation), or
    None when the block holds no curves (no noise estimate)."""
    from kdic.image.noise_model import Autocorrelation, NoiseModel, VarianceCurve

    def curve(d):
        return VarianceCurve(tuple(d["level"]), tuple(d["variance"]), tuple(d["count"]), d["slope"], d["intercept"],
                             d["method"], d.get("confidence", "normal"))
    if not (isinstance(doc.get("reference"), dict) and isinstance(doc.get("current"), dict)):
        return None
    ac = doc.get("autocorrelation")
    auto = None if not ac else Autocorrelation(tuple(tuple(lag) for lag in ac["lags"]), tuple(ac["rho"]),
                                               ac["max_abs"], ac["correlated"], ac["threshold"], ac["n_pixels"],
                                               ac["method"])
    return NoiseModel(curve(doc["reference"]), curve(doc["current"]), auto, tuple(doc.get("notes") or ()))


def exact_for_rows(result, images, settings, index, weights, pixel_rho):
    """(R, M, M) exact covariance of the given rows (all of frame `images.frame`), with the pair built as the run did:
    the run's settings (subset, family, interpolant, gain rule, solver) on `images` (rule 3). With images.current None
    the influence is taken at q = 0 on the reference alone, gain 1 (KR-073 (c); lead ruling 45 (b)); otherwise every
    point the rows read is solved again from the run's own parameters by `kdic.solve_points` (same settings, same
    images), which gives the solution q and the gain its residual noise needs. images.image_pair (the run's own pair)
    is used for both when the current image is given (round 4b-G: one pair build per run); without it the pair is
    built and prepared as `_solve` prepares it (`pair_prep.prepare_pair`: track X's float32 coefficients, rule 7's
    margin), so the self-built and the reused pair agree under every compat (ENGINE integrator CW-1). Both follow
    images.profile, the run's profile (FIX-GATE2: a robust run's points kept with flag SATURATED stay solved)."""
    from kdic.commands.solve_points import _gain_rule, _image, _noise, _solve
    from kdic.core import pair_prep, screen
    from kdic.core.basis import get_basis
    from kdic.core.grid import roi_mask_for
    from kdic.core.subset import SubsetGeometry
    from kdic.metrology import uncertainty as uq
    from kdic.robust import profile as robust_profile
    from kdic.status import Status
    profile = robust_profile.resolve(images.profile)            # ValueError for a name that is not a profile
    index = np.asarray(index, np.int64)
    needed = np.unique(index[index >= 0])
    local = np.where(index >= 0, np.searchsorted(needed, np.where(index >= 0, index, 0)), -1)
    xs = np.asarray(result.x, np.float64)[needed]
    ys = np.asarray(result.y, np.float64)[needed]
    basis, geometry = get_basis(settings.shape_function.family), SubsetGeometry.from_settings(settings.subset)
    ref, _, _, ref_fs = _image(images.reference, "reference")
    cur = ref if images.current is None else _image(images.current, "current")[0]
    full_scale = images.full_scale if images.full_scale is not None else ref_fs
    model, _ = _noise(images.noise, ref, cur)
    if model is None:
        raise ValueError("the exact form needs a noise model of the pair (images.noise: a NoiseModel or sigma_I in GL)")
    given = None if images.current is None else images.image_pair
    if given is not None and (tuple(given.shape) != ref.shape or given.degree != settings.interpolant.degree):
        raise ValueError(f"images.image_pair: a {tuple(given.shape)} pair of degree {given.degree} is not the pair of "
                         f"these {ref.shape} images at the run's degree {settings.interpolant.degree}; fix: give the "
                         "run's own pair (PairSolver.pair) or None")
    if images.current is None:
        q, gain, solved = np.zeros((needed.size, basis.n_params)), np.ones(needed.size), np.ones(needed.size, bool)
    else:
        f = int(images.frame)
        guess = np.stack([np.asarray(result.u)[f, needed], np.asarray(result.v)[f, needed]], axis=1)
        roi = None if images.mask is None else roi_mask_for(settings, ref.shape, images.mask)   # sha256 checked
        sp = _solve(ref, cur, np.stack([xs, ys], axis=1), settings=settings, initial_guess=guess, noise=model,
                    full_scale=full_scale, uncertainty=False, roi_mask_image=roi, image_pair=given, profile=profile)
        d = sp.blocks["diagnostics"]
        q, gain = np.asarray(d["q_solved"]), np.asarray(d["gain"])
        solved = np.asarray(sp.status[0]) == Status.CONVERGED
    pair = given if given is not None else pair_prep.prepare_pair(screen.ImagePair.build(
        ref, cur, degree=settings.interpolant.degree, tap_rule=settings.interpolant.tap_rule, full_scale=full_scale),
        settings, ref, cur, profile=profile)                                  # as _solve's pair (CW-1)
    rn = uq.residual_noise(pair, model, geometry, basis, xs, ys, q, gain, solved)
    a = uq.influence_functions(pair, geometry, basis, xs, ys, np.where(solved[:, None], q, 0.0),
                               gain_rule=_gain_rule(settings), solver=settings.shape_function.solver)
    a[~solved] = np.nan
    return exact_cov(xs, ys, a, rn.s2, geometry, basis.n_mono, local, weights, pixel_rho)
