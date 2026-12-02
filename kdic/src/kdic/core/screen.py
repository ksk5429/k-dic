"""Input screening and the per-subset building blocks of the solvers (ARCH 3 `core/screen.py`; KR-012, KR-024,
KR-027; ARCH 6.3 rules 1-2).

Provenance: written from KR-012 (texture and degeneracy screening: SSSIG and the mean intensity gradient, a
bit-depth-aware FLAT threshold, a condition-number limit), KR-024 (exit reasons), KR-027 (support rule) and ARCH 6.3
rules 1-2; SSSIG after Pan et al. (2008) via A1 C17 and A4 C18-C20 (specification level). No third-party code.

- `ImagePair`: the reference tables f, f_x, f_y at integer pixels (S5's spline, exact derivatives), the current
  image's B-spline coefficients padded by whole-sample mirroring (one padded array per image, ARCH 6.3 rule 2; equal to
  S5's mirror rule, so a sample equals S5's evaluator bit for bit), and the non-finite pixels of each image dilated by
  the interpolation reach (`ref_bad`, `cur_bad`). A non-finite pixel is replaced by the mean of the valid pixels
  before the prefilter; the recursive prefilter spreads that replacement with weights decaying like |z1|^d (|z1| =
  0.43 at degree 5), beyond the reach, so such subsets are NAN_INPUT only within the reach.
- `prescreen`: OUT_OF_BOUNDS (a subset pixel outside the image or the ROI, KR-027) and NAN_INPUT (a bad reference
  pixel, a non-finite initial guess) before any kernel runs. Truncated subsets (KR-091; robust only, unit T9-EDGE):
  a pair with `ref_out` (`core.pair_prep.truncated`) gives its pixels weight 0 through `clip_args`, and `prescreen`
  then judges support by the centre and D-166e's share rule (MASKED below `pixel_mask.MIN_USABLE_SHARE`). That rule
  and `build`'s pixel preparation live in `core/screen_prep.py`, imported here (KR-155).
- `nb_reference_side` gathers the reference subset in raster order; FLAT when it has no grey-level spread or its mean
  squared gradient along x and along y is below the threshold; the Hessian of the zero-normalised criterion
  H = sum SD^T SD (SD = J - mean J - f~ (f~ . J)/|f~|^2: mean and reference-intensity direction projected out, J the
  reference steepest-descent images); DEGENERATE when H is not positive definite or kappa(H) > KAPPA_MAX (for example
  1-D texture, or a ramp, whose shift equals an offset change). It also forms C = G sum_k var_ref(x_k)
  (phi_k phi_k^T (x) I_2), the expected white-noise gradient energy in H (G = `derivative_noise_gain`, the variance
  gain of the spline derivative at integer pixels, near pi^2/3): the exact spline derivatives of a noisy reference
  carry it and the current image does not, so H exceeds the Jacobian of the IC-GN fixed-point equation by C
  (plans/logs/S6.md, track 2). `nb_compensated` returns H - alpha C, the largest alpha <= 1 that keeps COMP_FLOOR of
  H in every direction; IC-GN reports alpha as the diagnostic `compensated` (the solvers iterate with H, fix round 1,
  W2; the covariance uses the actual Jacobian of the fixed-point equation, fix round 2, W7).
- The current side, shared by IC-GN, FA-GN and the uncertainty pass (`core/screen_current.py`, imported here; KR-155):
  `nb_sample` (S5's B-spline weights on the padded
  coefficients, S5's order of operations) and `nb_evaluate` (the warped subset in raster order; OUT_OF_BOUNDS,
  NAN_INPUT, SINGULAR).
- Clipped pixels (D-166e, unit RQ2): `ImagePair.ref_clip` and `cur_clip` (uint8 (H, W) or None) mark the pixels
  that leave the correlation with weight 0 (`core.pair_prep.clip_maps`: grey at the image's full scale, or an a7 II
  superpixel whose four photosites are all near white). `nb_select` fixes a point's pixel set once per solve, before
  screening: a pixel leaves when its reference pixel is clipped or the floor pixel of its position under the initial
  warp is clipped in the current image. `nb_reference_side` and `nb_evaluate` then gather, normalise and screen over
  the kept pixels only (a dropped pixel has f~ = g~ = 0 and zero gradients, so it adds nothing to any sum; means and
  counts use the kept number n_e). With no clipped pixel every operation is the same as before, bit for bit. The
  translation test of `screen_noise` still reads the full subset; the uncertainty pass sums over the kept pixels
  (`metrology.uncertainty._response`, the set taken at the solution; unit SIGMA, THEORY F3).

Thresholds (KR-012 (d); reported in every result): FLAT when max(sum f_x^2, sum f_y^2) / N < tau^2 with tau =
full scale / 512 grey levels per px [prop] (8 bit: 0.50, 12 bit: 8.0, 16 bit: 128 GL/px); DEGENERATE when kappa(H) >
1e6 [prop], H in scaled coordinates (every parameter in px). With a noise model the measures are net of the
predicted noise (core/screen_noise.py; fix round 3, W8): the gradient measure loses G sum var, a spread that is not
significant is FLAT, and a subset whose weakest translation direction holds no texture above the noise at
SCREEN_Z (Scharr's derivative at the subset's interior pixels, rotation-invariant for band-limited texture; fix
rounds 4-7, the lead's rulings 7, 16 and 21) is DEGENERATE. Without one (var = 0) the rules are the noise-free ones
above. Design constants, to be revisited in S5.5.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from kdic.core.linalg import cholesky_factor, symmetric_eigenvalues
from kdic.core.pair_tables import tables_and_coeffs      # X6-PERF: an image's products once per run
from kdic.core.screen_current import (NAN_INPUT, OUT_OF_BOUNDS, SINGULAR, TO_SOLVE,  # noqa: F401
                                      nb_evaluate, nb_sample)
from kdic.core.screen_noise import SCREEN_Z, nb_translation_z, noise_table  # noqa: F401
from kdic.core.screen_prep import _dilated, _filled, _full_scale, _truncated_support  # noqa: F401  (KR-155)
from kdic.core.subset import ReferenceTables, subset_inside
from kdic.image.bspline import BSplineImage
from kdic.status import Status

FLAT, DEGENERATE = int(Status.FLAT), int(Status.DEGENERATE)
FLAT_GRADIENT_FRACTION = 1.0 / 512.0     # rms gradient per px as a fraction of full scale [prop]
KAPPA_MAX = 1.0e6                        # condition-number limit of the zero-normalised Hessian [prop]
COMP_FLOOR = 0.1                         # the compensated Hessian keeps >= 10 % of H in every direction [prop]
BIT_DEPTHS = (8, 12, 16)
# columns of a point's statistics row (shared by core/icgn.py, core/fagn.py and the command)
STAT_NAMES = ("zncc", "znssd", "gain", "var_f", "var_g", "f_mean", "g_mean", "sssig_x", "sssig_y", "mig", "kappa",
              "compat_c", "step", "noise_share", "compensated", "spread_z", "translation_z")
(Z_ZNCC, Z_ZNSSD, Z_GAIN, Z_VARF, Z_VARG, Z_FMEAN, Z_GMEAN, Z_SX, Z_SY, Z_MIG, Z_KAPPA, Z_C, Z_STEP, Z_NOISE,
 Z_COMP, Z_SPREAD, Z_TRANS) = range(17)
N_STATS = len(STAT_NAMES)


def tap_reach(degree: int) -> int:
    """Pixels a sample can reach from floor(x) under either tap rule (and the mirror padding needed)."""
    return int(degree) // 2 + 2


def flat_threshold(full_scale: float) -> float:
    """The FLAT threshold tau in grey levels per px (KR-012 (d))."""
    return FLAT_GRADIENT_FRACTION * float(full_scale)


def thresholds_by_bit_depth() -> dict[str, float]:
    return {str(b): flat_threshold(2.0 ** b - 1.0) for b in BIT_DEPTHS}


@functools.cache
def derivative_noise_gain(degree: int) -> float:
    """Var(d/dx e) / Var(e) for white noise e under S5's interpolating spline, at integer pixels (a delta image)."""
    n = 257
    delta = np.zeros((9, n))
    delta[4, n // 2] = 1.0
    fx = ReferenceTables.from_spline(BSplineImage.from_image(delta, degree)).fx
    return float(np.sum(fx[4] ** 2))


_NO_CLIP = np.zeros((1, 1), np.uint8)       # the kernels' "no clipped pixel" placeholder (`nb_select`)
_NO_CLIP.setflags(write=False)
ALL_KEPT = np.zeros(0, np.uint8)            # `keep` of a caller without a pixel set: every pixel is used
ALL_KEPT.setflags(write=False)


@dataclass(frozen=True, eq=False)
class ImagePair:
    tables: ReferenceTables
    coeffs: np.ndarray            # padded current-image coefficients (read-only, C order)
    pad: int
    degree: int
    compat: bool
    ref_bad: np.ndarray           # uint8 (H, W)
    cur_bad: np.ndarray
    reference: np.ndarray         # finite float64 grey levels (non-finite pixels filled)
    current: np.ndarray
    full_scale: float
    ref_clip: np.ndarray | None = None    # uint8 (H, W): clipped pixels, weight 0 (D-166e; `pair_prep.clip_maps`)
    cur_clip: np.ndarray | None = None
    ref_out: np.ndarray | None = None     # uint8 (H, W): reference pixels outside the ROI's kept region, weight 0
                                          # (truncated subsets, KR-091; robust only, T9-EDGE, `pair_prep.truncated`)
    saturation_scale: float | None = None  # the full scale of the saturation and clip maps for integer frames other
                                           # than RAW (the caller's; robust only, T9-NOISE Q3, `core.pair_prep`)

    def clip_args(self) -> tuple[np.ndarray, np.ndarray]:
        """(ref_clip, cur_clip) as the kernels read them: a (1, 1) zero placeholder for a side without a map; on
        the reference side the union with `ref_out` (made once per pair), so a truncated subset's pixels outside the
        ROI leave the correlation and the uncertainty pass like clipped ones."""
        ref = self.ref_clip
        if self.ref_out is not None:
            ref = self.__dict__.get("_ref_union")
            if ref is None:
                ref = np.ascontiguousarray(self.ref_out if self.ref_clip is None
                                           else np.maximum(self.ref_clip, self.ref_out), dtype=np.uint8)
                ref.setflags(write=False)
                object.__setattr__(self, "_ref_union", ref)      # a cache on a frozen pair (not a field)
        return tuple(_NO_CLIP if m is None else m for m in (ref, self.cur_clip))

    @property
    def shape(self) -> tuple[int, int]:
        return self.tables.shape

    @classmethod
    def build(cls, reference, current, *, degree: int = 5, tap_rule: str = "correct", full_scale=None,
              fill=None) -> ImagePair:            # fill: `core.pair_tables` (X6-PERF; clipped pixels filled)
        ref, cur = np.asarray(reference), np.asarray(current)
        if ref.ndim != 2 or ref.shape != cur.shape:
            raise ValueError(f"reference and current must be 2-D images of one size, got {ref.shape} and {cur.shape}")
        fs = _full_scale((ref, cur), full_scale)
        rf, rbad = _filled(ref)
        cf, cbad = _filled(cur)
        reach = tap_reach(degree)
        if min(ref.shape) <= reach:
            raise ValueError(f"images of {ref.shape} px are too small for degree {degree}")
        tables, coeffs = tables_and_coeffs(rf, cf, degree, tap_rule, reach, fill)
        for a in (coeffs, rf, cf):
            a.setflags(write=False)
        return cls(tables, coeffs, reach, int(degree), tap_rule == "compat", _dilated(rbad, reach),
                   _dilated(cbad, reach), rf, cf, fs)


def reference_noise(pair: ImagePair, model) -> np.ndarray:
    """var_ref at every reference pixel from an S5 noise model (zeros without a model: no compensation)."""
    if model is None:
        return np.zeros(pair.shape)
    return np.ascontiguousarray(model.reference.variance_at(pair.reference), dtype=np.float64)


def prescreen(geometry, xs, ys, image, q0, roi=None) -> np.ndarray:
    """int8 per point: TO_SOLVE, OUT_OF_BOUNDS (support, KR-027) or NAN_INPUT. `image` is an ImagePair or a shape.

    A pair holding `ref_out` (truncated subsets, KR-091; robust only, unit T9-EDGE): OUT_OF_BOUNDS only when the subset
    leaves the image or its centre pixel lies outside `roi`; MASKED when fewer than `pixel_mask.MIN_USABLE_SHARE` of
    its pixels are off `ref_out` (D-166e's share rule); NAN_INPUT judged on the pixels off `ref_out`."""
    pair = image if isinstance(image, ImagePair) else None
    shape = pair.shape if pair is not None else tuple(image)
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    status = np.full(xs.size, TO_SOLVE, dtype=np.int8)
    out = None if pair is None or pair.ref_out is None else np.asarray(pair.ref_out) != 0
    inside = subset_inside(geometry, xs, ys, shape, roi if out is None else None)
    if out is not None:
        inside = _truncated_support(geometry, xs, ys, shape, roi, out, inside, status)
    status[~inside] = Status.OUT_OF_BOUNDS
    if pair is not None and pair.ref_bad.any():
        clean = subset_inside(geometry, xs, ys, shape, (pair.ref_bad == 0) if out is None else
                              (pair.ref_bad == 0) | out)
        status[inside & ~clean & (status == TO_SOLVE)] = Status.NAN_INPUT
    q = np.asarray(q0, dtype=np.float64).reshape(xs.size, -1)
    status[(status == TO_SOLVE) & ~np.all(np.isfinite(q), axis=1)] = Status.NAN_INPUT
    return status


@njit(nogil=True, cache=True)
def nb_select(ref_clip, cur_clip, xc, yc, dx, dy, phi, q, keep):
    """keep[k] = 0 where pixel k leaves the correlation (D-166e): its reference pixel is clipped, or the floor pixel
    of its position under the warp q (scaled) is clipped in the current image; 1 elsewhere. A (1, 1) map is the
    placeholder of a side without clipped pixels. Returns the kept count n_e."""
    n = dx.size
    nm = phi.shape[1]
    for k in range(n):
        keep[k] = 1
    if not (ref_clip.shape[0] == 1 and ref_clip.shape[1] == 1):
        for k in range(n):
            if ref_clip[yc + dy[k], xc + dx[k]] != 0:
                keep[k] = 0
    if not (cur_clip.shape[0] == 1 and cur_clip.shape[1] == 1):
        h = cur_clip.shape[0]
        w = cur_clip.shape[1]
        for k in range(n):
            u = 0.0
            v = 0.0
            for m in range(nm):
                u += q[m] * phi[k, m]
                v += q[nm + m] * phi[k, m]
            x = (xc + dx[k]) + u
            y = (yc + dy[k]) + v
            if math.isfinite(x) and math.isfinite(y) and x >= 0.0 and y >= 0.0 and x <= w - 1.0 and y <= h - 1.0:
                if cur_clip[int(y), int(x)] != 0:
                    keep[k] = 0
    kept = 0
    for k in range(n):
        kept += int(keep[k])
    return kept


@njit(nogil=True, cache=True)
def nb_reference_side(f, fx, fy, rvar, ntab, xc, yc, dx, dy, inner, phi, fs, fxs, fys, ft, hess, cnoise, jsum, fj,
                      work, eig, flat_tau2, kappa_max, stats, keep):
    """Gather and screen the reference subset; hess = H and cnoise = C, the expected noise energy in H (both full).
    ntab = core/screen_noise.py noise_table (ntab[0] = G; ntab[1:3] the translation test's constants); inner the
    subset's interior mask (`SubsetGeometry.interior`); keep the pixel set of `nb_select` (ALL_KEPT: every pixel): a
    dropped pixel gets f~ = 0 and zero gradients, and every mean and count is over the n_e kept pixels. Writes
    f_mean, var_f, sssig_x, sssig_y, mig, kappa,
    noise_share = tr C / tr H, spread_z and translation_z (NaN without noise) into stats. Returns TO_SOLVE, FLAT or
    DEGENERATE."""
    n = dx.size
    nm = phi.shape[1]
    npar = 2 * nm
    gain_g = ntab[0]
    every = keep.size == 0
    sf = 0.0
    sxx = 0.0
    syy = 0.0
    mig = 0.0
    svar = 0.0
    svar2 = 0.0
    kept = 0
    for k in range(n):
        r = yc + dy[k]
        c = xc + dx[k]
        fs[k] = f[r, c]
        if not every and keep[k] == 0:
            fxs[k] = 0.0
            fys[k] = 0.0
            continue
        kept += 1
        svar += rvar[r, c]
        svar2 += rvar[r, c] * rvar[r, c]
        a = fx[r, c]
        b = fy[r, c]
        fxs[k] = a
        fys[k] = b
        sf += fs[k]
        sxx += a * a
        syy += b * b
        mig += math.sqrt(a * a + b * b)
    ne = float(max(kept, 1))
    f_mean = sf / ne
    sff = 0.0
    for k in range(n):
        if not every and keep[k] == 0:
            ft[k] = 0.0
            continue
        t = fs[k] - f_mean
        ft[k] = t
        sff += t * t
    stats[Z_FMEAN] = f_mean
    stats[Z_VARF] = sff / ne
    stats[Z_SX] = sxx
    stats[Z_SY] = syy
    stats[Z_MIG] = mig / ne
    stats[Z_SPREAD] = np.nan
    stats[Z_TRANS] = np.nan
    noisy = svar > 0.0
    if noisy:                                              # spread above the noise, in its standard deviations
        stats[Z_SPREAD] = (sff - (1.0 - 1.0 / ne) * svar) / math.sqrt(2.0 * svar2)
    if not (sff > 0.0) or max(sxx, syy) - gain_g * svar < flat_tau2 * ne or (noisy and stats[Z_SPREAD] < SCREEN_Z):
        return FLAT
    for i in range(npar):
        jsum[i] = 0.0
        fj[i] = 0.0
        for j in range(npar):
            hess[i, j] = 0.0
            cnoise[i, j] = 0.0
    for k in range(n):
        if not every and keep[k] == 0:
            continue
        a = fxs[k]
        b = fys[k]
        t = ft[k]
        w = gain_g * rvar[yc + dy[k], xc + dx[k]]
        for m in range(nm):
            pm = phi[k, m]
            jsum[m] += a * pm
            jsum[nm + m] += b * pm
            fj[m] += t * a * pm
            fj[nm + m] += t * b * pm
            for el in range(m + 1):
                pp = pm * phi[k, el]
                hess[m, el] += a * a * pp
                hess[nm + m, nm + el] += b * b * pp
                cnoise[m, el] += w * pp                    # E[noise energy]: equal u and v blocks, no cross block
            for el in range(nm):
                hess[nm + m, el] += a * b * pm * phi[k, el]
    trace_h = 0.0
    trace_c = 0.0
    for i in range(npar):
        for j in range(i + 1):
            hess[i, j] -= jsum[i] * jsum[j] / ne + fj[i] * fj[j] / sff
            hess[j, i] = hess[i, j]
        trace_h += hess[i, i]
    for m in range(nm):
        for el in range(m + 1):
            cnoise[nm + m, nm + el] = cnoise[m, el]
    for i in range(npar):
        trace_c += cnoise[i, i]
        for j in range(i):
            cnoise[j, i] = cnoise[i, j]
    stats[Z_NOISE] = trace_c / trace_h if trace_h > 0.0 else np.nan
    if symmetric_eigenvalues(hess, work, eig) < 0:
        stats[Z_KAPPA] = np.inf
        return DEGENERATE
    lo = eig[0]
    hi = eig[npar - 1]
    stats[Z_KAPPA] = hi / lo if lo > 0.0 else np.inf
    if not (lo > 0.0) or hi > kappa_max * lo:
        return DEGENERATE
    if noisy:
        stats[Z_TRANS] = nb_translation_z(f, rvar, ntab, xc, yc, dx, dy, inner)
        if stats[Z_TRANS] < SCREEN_Z:                       # NaN (no noise energy): the rule is off
            return DEGENERATE
    return TO_SOLVE


@njit(nogil=True, cache=True)
def nb_compensated(hess, cnoise, lfac, hit, work, eig):
    """hit = H - alpha C with the largest alpha <= 1 such that hit >= COMP_FLOOR H (alpha from the largest eigenvalue
    mu of L^-1 C L^-T, H = L L^T); lfac = L. Returns alpha (0 when C vanishes), or -1 when H is not positive
    definite. A direction whose energy is all noise keeps COMP_FLOOR of H, so its steps grow at most 1/COMP_FLOOR."""
    npar = hess.shape[0]
    if not cholesky_factor(hess, lfac):
        return -1.0
    for j in range(npar):                                   # work = L^-1 C (forward substitution per column)
        for i in range(npar):
            s = cnoise[i, j]
            for k in range(i):
                s -= lfac[i, k] * work[k, j]
            work[i, j] = s / lfac[i, i]
    for j in range(npar):                                   # hit = L^-1 (L^-1 C)^T = L^-1 C L^-T (symmetric)
        for i in range(npar):
            s = work[j, i]
            for k in range(i):
                s -= lfac[i, k] * hit[k, j]
            hit[i, j] = s / lfac[i, i]
    if symmetric_eigenvalues(hit, work, eig) < 0:
        return -1.0
    mu = eig[npar - 1]
    alpha = 1.0 if mu <= 1.0 - COMP_FLOOR else (1.0 - COMP_FLOOR) / mu
    if not (mu > 0.0):
        alpha = 0.0
    for i in range(npar):
        for j in range(npar):
            hit[i, j] = hess[i, j] - alpha * cnoise[i, j]
    return alpha
