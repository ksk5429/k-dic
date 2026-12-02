"""Inverse-compositional Gauss-Newton subset solver for group warps (ARCH 3 `core/icgn.py`; ARCH 6 rows 1, 3, 4, 6;
KR-010, KR-011, KR-020, KR-023, KR-024, KR-121; ARCH 6.3 rules 1-9; mutation 11).

Provenance: written from the published IC-GN formulation for the ZNSSD criterion (Baker and Matthews 2004; Pan, Li
and Tong 2013, Exp. Mech. 53:1277-1289; A4 C7 and C9, specification level): the reference subset is warped by the
increment, its steepest-descent images J = grad f . dW/dq are taken on the reference grid, the increment solves
H dq = -sum J^T [(f - f_m) - (|f~|/|g~|)(g(W(q)) - g_m)], and the warp is updated by W(q) <- W(q) o W(dq)^-1
(core/basis.py). OpteCAL's least-squares gain (A1 C14) is the compat gain rule. The kernel layout follows the P2
evidence notes (README only): per-chunk scratch, one point per serial loop, no cross-thread reduction; nothing was
copied. No third-party code.

Choices made here (derivations and measurements in plans/logs/S6.md, track 2):
- H is the Hessian of the zero-normalised criterion, sum SD^T SD with SD = J - mean J - f~ (f~ . J)/|f~|^2
  (core/screen.py), constant per subset; a subset whose shift equals a contrast or offset change (a ramp) is then
  DEGENERATE instead of returning a garbage step. The gradient keeps Pan, Li and Tong's form, whose fixed point is
  unbiased for equal noise in both images.
- The increment solves with H itself, the constant reference Hessian of ARCH 6 row 3, so the solver path does not
  depend on the noise model (fix round 1, W2). The exact spline derivatives of a noisy reference carry the
  white-noise gradient energy C (core/screen.py), which the current image does not share, so H = E[Jacobian of the
  fixed-point equation] + C and the iteration contracts only by r/(1 + r) per pass, r the noise-to-signal gradient
  energy (dev row VD-SY-LOWC: r = 5.6, contraction 0.85). The compensated K = H - alpha C of the first build made
  that row converge faster but refused correct registrations at ordinary SNR (verifier W2: 3-5 times the failures
  from the exact registration, OUT_OF_BOUNDS exits among them), so the solver does not use it. The statistic
  `compensated` reports its alpha as a diagnostic (alpha < 1: a direction of the subset whose gradient energy is
  mostly noise); the covariance uses the Jacobian of the fixed-point equation at the solution
  (metrology/uncertainty.py; fix round 2, W7). The fixed point, and so every converged value, is the same either
  way. VD-SY-LOWC needs about 76 iterations (median), but the default cap stays ARCH 6 row 6's 50 for Lab Release
  1.0 (the lead's ruling 6 of 2026-10-25, fix round 4, W10, superseding ruling 5's 500): at 500 low-contrast subsets
  matched against unrelated content reach spurious fixed points that pass the noise-referenced rule; at 50 they stop
  as MAX_ITER (an honest gap). S5.5 re-decides the cap in 1.1.
- Anderson tail (unit S6.1-L; ruling 35 (a), a plan mutation of ARCH 6 row 3 inside KR-023): on a subset whose
  noise_share tr C / tr H exceeds ANDERSON_GATE = 1/2 (r > CERT_R = 1), with the ZNSSD gain and the correct taps,
  the passes from ANDERSON_START = 10 on mix the last ANDERSON_DEPTH + 1 = 6 iterates by type-II Anderson (Walker and
  Ni 2011, SIAM J. Numer. Anal. 49:1715-1735; core/linalg.py anderson_mix): f_k = G(x_k) - x_k, gamma = argmin
  ||f_k - dF gamma||, x_(k+1) = G(x_k) - dG gamma. Equation, fixed point and H (factorised once) are unchanged;
  CONVERGED is KR-023's test on the kernel's increment, met at x for q = G(x) and again by a plain pass at q (verify
  round 1, W3); every map evaluation is an iteration under the same cap (KR-024). Plain passes keep the DIVERGED rule;
  a mix that is rank-deficient, not finite or not evaluable is replaced by the plain step. FA-GN and the compat gain
  and taps never take it; accelerate=False is the plain iteration. Elsewhere the plain path's operations are S6's
  (the 24 KR-080 (b) cases are bit-identical).
- Gain rules: 0 norm ratio |f~|/|g~| (ZNSSD, the default), 1 least-squares gain f~.g~/|g~|^2 (Compat.gain, A1 C14),
  2 plain SSD f - g without mean or gain (teeth T3 only).
- Translation-only warp (teeth T2 only, `SolverOptions.translation_only`): the increment solves the translation block
  of H, H_tt dq_t = b_t, every gradient term of the warp stays zero (the initial warp's gradients are dropped), so
  the subset is matched by a pure shift (ARCH 7.10).
- Every evaluation samples the current subset at W(q), so ZNCC = f~.g~/(|f~||g~|) and ZNSSD = sum (f~/|f~| -
  g~/|g~|)^2 (summed directly, not as 2 - 2 ZNCC) belong to the reported parameters. Convergence: the scaled edge
  increment |dq| <= tol (KR-023). Exit reasons (KR-024): CONVERGED; MAX_ITER; DIVERGED when the objective rose at two
  successive passes (by more than DIVERGE_REL, relative) while the increment did not shrink (under noise the IC-GN
  fixed point is not the ZNSSD minimum, so a contracting iteration may raise the ZNSSD slightly at every pass;
  measured, plans/logs/S6.md); SINGULAR (a uniform current subset, a non-finite step, a singular update);
  OUT_OF_BOUNDS (a sample outside [0, W-1] x [0, H-1]); NAN_INPUT (a sample within reach of a non-finite current
  pixel); FLAT and DEGENERATE from screening.
Serial kernels are nogil (mutation 11); the parallel chunk drivers are launched one at a time through `launch`
(core/drivers.py, with the inputs and the fastmath copies IC-GN and FA-GN share).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from kdic.core.basis import nb_compose_inverse, nb_increment_norm
from kdic.core.drivers import _fastmath_driver, launch, prepare, reference_variance
from kdic.core.linalg import anderson_mix, anderson_push, cholesky_solve
from kdic.core.screen import (DEGENERATE, FLAT_GRADIENT_FRACTION, KAPPA_MAX, N_STATS, SINGULAR, STAT_NAMES, TO_SOLVE,
                              Z_C, Z_COMP, Z_FMEAN, Z_GAIN, Z_GMEAN, Z_NOISE, Z_STEP, Z_VARF, Z_VARG, Z_ZNCC, Z_ZNSSD,
                              nb_compensated, nb_evaluate, nb_reference_side, nb_sample, nb_select, noise_table)
from kdic.status import Status

DIVERGE_REL = 1e-6           # a rise counts above one part in 10^6 [prop] (round-off of the summed ZNSSD ~ sqrt(N) eps)
GAIN_RULES = {"norm_ratio": 0, "least_squares": 1, "ssd": 2}
CONVERGED, MAX_ITER, DIVERGED = int(Status.CONVERGED), int(Status.MAX_ITER), int(Status.DIVERGED)
ANDERSON_START = 10          # K0: plain passes before the tail mixes [prop] (lead ruling 35 (a))
ANDERSON_DEPTH = 5           # M: differences of the last M + 1 iterates [prop] (lead ruling 35 (a))
ANDERSON_GATE = 0.5          # noise_share above r / (1 + r) at r = CERT_R = 1 (S6.small_subset_cert_r; ruling 35 (a))
assert ANDERSON_START > ANDERSON_DEPTH, "the tail starts with a full history"


@njit(nogil=True, cache=True)
def nb_compat_c(ft, gt, f_mean, g_mean, sgg, sfg, ne):
    """OpteCAL's mean-normalised residual C = (1/N) sum (a g~/g_m - f~/f_m)^2, a = f~.g~/|g~|^2 (A1 C15); N = ne, the
    kept pixels (a dropped pixel has f~ = g~ = 0, D-166e)."""
    a = sfg / sgg
    s = 0.0
    for k in range(ft.size):
        d = a * gt[k] / g_mean - ft[k] / f_mean
        s += d * d
    return s / ne


@njit(nogil=True, cache=True)
def nb_unscaled_norm(ex, ey, dq, scale):
    """sqrt(sum (dq_i / s^(a + b))^2) in index order: the increment's true-derivative norm, pixels and gradients
    mixed, OpteCAL's unscaled ||dp||_2 (A1 C24; track X2, KR-140)."""
    n = ex.size
    s = 0.0
    for i in range(dq.size):
        f = 1.0
        for _ in range(ex[i % n] + ey[i % n]):
            f *= scale                                  # s^(a + b), as Basis.to_scaled
        d = dq[i] / f
        s += d * d
    return math.sqrt(s)


@njit(nogil=True, cache=True)
def nb_translation_step(hess, b, dq, nm):
    """Teeth T2: dq = 0 but for the translation block, which solves H_tt dq_t = b_t (u at 0, v at nm). Returns False
    when that 2 x 2 block is singular or the step is not finite."""
    a00, a01, a11 = hess[0, 0], hess[0, nm], hess[nm, nm]
    det = a00 * a11 - a01 * a01
    for i in range(dq.size):
        dq[i] = 0.0
    if not (det > 0.0) or not math.isfinite(det):
        return False
    dq[0] = (a11 * b[0] - a01 * b[nm]) / det
    dq[nm] = (a00 * b[nm] - a01 * b[0]) / det
    return math.isfinite(dq[0]) and math.isfinite(dq[nm])


# ------------------------------------------------------------------ one point
@njit(nogil=True, cache=True)
def _measure(fs, ft, g, gt, fxs, fys, phi, df, sgg, sfg, g_mean, gain_rule, want_c, b, stats, ne):
    """b = sum J^T r at the current samples and the reported statistics there (var_g over the ne kept pixels);
    returns the ZNSSD."""
    n = ft.size
    nm = phi.shape[1]
    dg = math.sqrt(sgg)
    lam = sfg / sgg if gain_rule == 1 else df / dg
    z = 0.0
    for i in range(2 * nm):
        b[i] = 0.0
    for k in range(n):
        e = ft[k] / df - gt[k] / dg
        z += e * e
        r = fs[k] - g[k] if gain_rule == 2 else ft[k] - lam * gt[k]
        a = fxs[k] * r
        c = fys[k] * r
        for m in range(nm):
            b[m] += a * phi[k, m]
            b[nm + m] += c * phi[k, m]
    stats[Z_ZNCC] = sfg / (df * dg)
    stats[Z_ZNSSD] = z
    stats[Z_GAIN] = lam
    stats[Z_VARG] = sgg / ne
    stats[Z_GMEAN] = g_mean
    if want_c:
        stats[Z_C] = nb_compat_c(ft, gt, stats[Z_FMEAN], g_mean, sgg, sfg, ne)
    return z


@njit(nogil=True, cache=True)
def _increment(lfac, hess, b, dq, trans_only, ex, ey, coef, mult, q, scale, mat, rows, piv):
    """One map evaluation: dq = -H^-1 b (teeth T2: the translation block only, nb_translation_step) and
    q <- q o W(dq)^-1 (core/basis.py); SINGULAR on a singular translation block, a non-finite step or a singular
    update, else TO_SOLVE."""
    if trans_only:
        if not nb_translation_step(hess, b, dq, dq.size // 2):
            return SINGULAR
    else:
        cholesky_solve(lfac, b, dq)
    for i in range(dq.size):
        dq[i] = -dq[i]
        if not math.isfinite(dq[i]):
            return SINGULAR
    if not nb_compose_inverse(ex, ey, coef, mult, q, dq, scale, q, mat, rows, piv):
        return SINGULAR
    return TO_SOLVE


@njit(nogil=True, cache=True)
def icgn_point(f, fx, fy, rvar, ntab, cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, inner, phi, ex, ey, coef,
               mult, scale, q, stats, tol, max_iter, gain_rule, flat_tau2, kappa_max, want_c, accelerate, trans_only,
               fs, fxs, fys, ft, g, gt, gxs, gys, hess, cnoise, lfac, hit, jsum, fj, work, eig, b, dq, mat, rows, piv,
               wx, dwx, wy, dwy, hist, avec, amat, apiv, unscaled, ref_clip, cur_clip, keep):
    """Solve one point; q (n_p,) scaled parameters in and out; stats (N_STATS,) out. Returns (status, iterations,
    accelerated): the plain passes, then on a gated subset the Anderson tail from pass ANDERSON_START (module text).
    unscaled: the convergence test reads the true-derivative norm of the increment (Compat.unscaled_convergence).
    ref_clip, cur_clip: the clipped pixels (`ImagePair.clip_args`); the pixel set `keep` is fixed at the initial warp
    (`nb_select`, D-166e)."""
    npar = 2 * phi.shape[1]
    ne = nb_select(ref_clip, cur_clip, xc, yc, dx, dy, phi, q, keep)
    code = nb_reference_side(f, fx, fy, rvar, ntab, xc, yc, dx, dy, inner, phi, fs, fxs, fys, ft, hess, cnoise, jsum,
                             fj, work, eig, flat_tau2, kappa_max, stats, keep)
    if code != TO_SOLVE:
        return code, 0, False
    alpha = nb_compensated(hess, cnoise, lfac, hit, work, eig)     # leaves lfac = chol(H): the iteration matrix
    if alpha < 0.0:
        return DEGENERATE, 0, False
    stats[Z_COMP] = alpha                                            # a diagnostic only
    df = math.sqrt(stats[Z_VARF] * ne)
    gated = accelerate and gain_rule == 0 and not compat and stats[Z_NOISE] > ANDERSON_GATE
    code, g_mean, sgg, sfg = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g, gt, gxs,
                                         gys, wx, dwx, wy, dwy, False, keep)
    if code != TO_SOLVE:
        return code, 0, False
    it = 0
    z_prev = np.inf
    step = np.inf
    step_prev = np.inf
    rises = 0
    converged = False
    while True:                                                      # the plain passes
        z = _measure(fs, ft, g, gt, fxs, fys, phi, df, sgg, sfg, g_mean, gain_rule, want_c, b, stats, ne)
        if it > 0:
            stats[Z_STEP] = step
        if converged:
            return CONVERGED, it, False
        rises = rises + 1 if z > z_prev * (1.0 + DIVERGE_REL) and step >= step_prev else 0
        if rises >= 2:
            return DIVERGED, it, False
        if it >= max_iter:
            return MAX_ITER, it, False
        if gated and it >= ANDERSON_START:
            break
        z_prev = z
        if gated:
            for i in range(npar):
                avec[0, i] = q[i]
        code = _increment(lfac, hess, b, dq, trans_only, ex, ey, coef, mult, q, scale, mat, rows, piv)
        if code != TO_SOLVE:
            return code, it, False
        it += 1
        if gated:
            anderson_push(hist, it - 1, ANDERSON_DEPTH, avec[0], q)
        step_prev = step
        step = nb_increment_norm(dq)
        converged = (nb_unscaled_norm(ex, ey, dq, scale) if unscaled else step) <= tol      # track X2 (KR-140)
        code, g_mean, sgg, sfg = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g, gt,
                                             gxs, gys, wx, dwx, wy, dwy, False, keep)
        if code != TO_SOLVE:
            return code, it, False
    fresh, check = True, False               # the samples and b belong to q; check: q = G(x) met tol, q is checked
    while True:                                                      # the tail: q = G(x_last)
        mixed = not check and it < max_iter and anderson_mix(hist, it, ANDERSON_DEPTH, avec, amat, apiv)
        if mixed:
            code, gm, sg2, sf2 = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, avec[1], ft, g,
                                             gt, gxs, gys, wx, dwx, wy, dwy, False, keep)
            mixed = code == TO_SOLVE
            if mixed:
                for i in range(npar):
                    q[i] = avec[1, i]
                g_mean, sgg, sfg = gm, sg2, sf2
        if not mixed and not fresh:                                  # the plain step from G(x_last)
            code, g_mean, sgg, sfg = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g,
                                                 gt, gxs, gys, wx, dwx, wy, dwy, False, keep)
            if code != TO_SOLVE:
                return code, it, True
        if mixed or not fresh:
            _measure(fs, ft, g, gt, fxs, fys, phi, df, sgg, sfg, g_mean, gain_rule, want_c, b, stats, ne)
        if it >= max_iter:                                           # reported at the map value, as the plain passes
            stats[Z_STEP] = step
            return MAX_ITER, it, True
        for i in range(npar):
            avec[0, i] = q[i]
        code = _increment(lfac, hess, b, dq, trans_only, ex, ey, coef, mult, q, scale, mat, rows, piv)
        if code != TO_SOLVE:
            return code, it, True
        it += 1
        anderson_push(hist, it - 1, ANDERSON_DEPTH, avec[0], q)
        step = nb_increment_norm(dq)
        met = (nb_unscaled_norm(ex, ey, dq, scale) if unscaled else step) <= tol    # track X2 (KR-140)
        if check and met:                                    # KR-023 met at the reported value q itself
            for i in range(npar):
                q[i] = avec[0, i]
            stats[Z_STEP] = step
            return CONVERGED, it, True
        check, fresh = met, False


# ------------------------------------------------------------------ chunk driver (per-chunk scratch, ARCH 6.3 rule 4)
@njit(nogil=True, parallel=True, cache=True)
def _icgn_chunks(f, fx, fy, rvar, ntab, cpad, pad, cur_bad, degree, compat, xs, ys, dx, dy, inner, phi, ex, ey, coef,
                 mult, scale, q, status, iters, accel, stats, tol, max_iter, gain_rule, flat_tau2, kappa_max, want_c,
                 accelerate, trans_only, chunk, unscaled, ref_clip, cur_clip):
    n_pts = xs.size
    n = dx.size
    nm = phi.shape[1]
    npar = 2 * nm
    taps = degree + 1
    for c in prange((n_pts + chunk - 1) // chunk):
        fs, fxs, fys, ft = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        g, gt, gxs, gys = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        hess, cnoise, lfac, hit, work = (np.empty((npar, npar)), np.empty((npar, npar)), np.empty((npar, npar)),
                                         np.empty((npar, npar)), np.empty((npar, npar)))
        jsum, fj, eig, b, dq, qv = (np.empty(npar), np.empty(npar), np.empty(npar), np.empty(npar), np.empty(npar),
                                    np.empty(npar))
        mat, rows, piv = np.empty((nm, nm)), np.empty((2, nm)), np.empty(nm, np.int64)
        wx, dwx, wy, dwy = np.empty(taps), np.empty(taps), np.empty(taps), np.empty(taps)
        hist, avec = np.empty((2 * (ANDERSON_DEPTH + 1), npar)), np.empty((5, npar))
        amat, apiv = np.empty((npar, ANDERSON_DEPTH)), np.empty(ANDERSON_DEPTH, np.int64)
        keep = np.empty(n, np.uint8)
        for i in range(c * chunk, min(n_pts, (c + 1) * chunk)):
            for j in range(stats.shape[1]):
                stats[i, j] = np.nan
            iters[i] = 0
            accel[i] = False
            if status[i] != TO_SOLVE:
                continue
            for j in range(npar):
                qv[j] = q[i, j]
            st, it, acc = icgn_point(f, fx, fy, rvar, ntab, cpad, pad, cur_bad, degree, compat, int(xs[i]),
                                     int(ys[i]), dx, dy, inner, phi, ex, ey, coef, mult, scale, qv, stats[i], tol,
                                     max_iter, gain_rule, flat_tau2, kappa_max, want_c, accelerate, trans_only, fs,
                                     fxs, fys, ft, g, gt, gxs, gys, hess, cnoise, lfac, hit, jsum, fj, work, eig, b, dq,
                                     mat, rows, piv, wx, dwx, wy, dwy, hist, avec, amat, apiv, unscaled, ref_clip,
                                     cur_clip, keep)
            for j in range(npar):
                q[i, j] = qv[j]
            status[i] = st
            iters[i] = it
            accel[i] = acc


@functools.cache
def _fastmath_icgn():
    return _fastmath_driver(_icgn_chunks, "icgn_point", icgn_point, ("_measure", "_increment"))


# ------------------------------------------------------------------ Python front end
@dataclass(frozen=True)
class SolverOptions:
    tol_px: float = 1e-5
    max_iter: int = 50           # = S1's Solver default (the lead's ruling 6 for Lab Release 1.0; fix round 4, W10)
    gain_rule: str = "norm_ratio"
    kappa_max: float = KAPPA_MAX
    compat_c: bool = False
    threads: int | None = None
    chunk: int = 64
    fastmath: bool = False
    accelerate: bool = True      # the Anderson tail (ruling 35 (a)); False: the plain iteration (tests, measurements)
    translation_only: bool = False   # teeth T2 only (KDIC_MUTANT=T2): a pure-shift warp, never a user setting
    unscaled: bool = False       # Compat.unscaled_convergence (kdic.core.compat.solver_options; track X2)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tol_px) and self.tol_px > 0):
            raise ValueError(f"tol_px must be > 0, got {self.tol_px!r}")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, int) or self.max_iter < 0:
            raise ValueError(f"max_iter must be an int >= 0, got {self.max_iter!r}")
        if self.gain_rule not in GAIN_RULES:
            raise ValueError(f"gain_rule must be one of {tuple(GAIN_RULES)}, got {self.gain_rule!r}")
        if isinstance(self.chunk, bool) or not isinstance(self.chunk, int) or self.chunk < 1:
            raise ValueError(f"chunk must be an int >= 1, got {self.chunk!r}")


@dataclass(frozen=True, eq=False)
class RawSolution:
    q: np.ndarray                # (n, n_p) scaled parameters (px), the last iterate of every solved point
    status: np.ndarray           # int8 exit reasons
    iterations: np.ndarray       # int32
    stats: np.ndarray            # (n, N_STATS), columns STAT_NAMES
    accelerated: np.ndarray | None = None    # bool: the point reached the Anderson tail (IC-GN only)

    def column(self, name: str) -> np.ndarray:
        return self.stats[:, STAT_NAMES.index(name)]


def run_icgn(pair, geometry, basis, xs, ys, q0, options: SolverOptions = SolverOptions(), preset=None,
             ref_var=None) -> RawSolution:
    """IC-GN at the given integer centres from the initial scaled parameters q0 (n, n_p); ref_var: the reference
    noise variance per pixel (core/screen.py reference_noise) for the noise-compensated increment, or None."""
    xs, ys, q, status, phi = prepare(pair, geometry, basis, xs, ys, q0, preset)
    if options.translation_only:                       # teeth T2: the initial warp's gradients never reach the solve
        q[:, [m for m in range(basis.n_params) if m not in (0, basis.n_mono)]] = 0.0
    iters = np.zeros(xs.size, dtype=np.int32)
    accel = np.zeros(xs.size, dtype=np.bool_)
    stats = np.full((xs.size, N_STATS), np.nan)
    kernel = _fastmath_icgn() if options.fastmath else _icgn_chunks
    tau = FLAT_GRADIENT_FRACTION * pair.full_scale
    t = pair.tables
    launch(kernel, (t.f, t.fx, t.fy, reference_variance(pair, ref_var), noise_table(pair.degree),
                    pair.coeffs, pair.pad, pair.cur_bad, pair.degree, pair.compat, xs, ys, geometry.dx, geometry.dy,
                    geometry.interior, phi, *basis.kernel_args, geometry.scale, q, status, iters, accel, stats,
                    float(options.tol_px), int(options.max_iter), GAIN_RULES[options.gain_rule], tau * tau,
                    float(options.kappa_max), bool(options.compat_c), bool(options.accelerate),
                    bool(options.translation_only), int(options.chunk), bool(options.unscaled), *pair.clip_args()),
           options.threads)
    return RawSolution(q, status, iters, stats, accel)


def sample(pair, x: float, y: float) -> tuple[float, float, float]:
    """(value, d/dx, d/dy) of the current image's spline at one point (Python access to `nb_sample`)."""
    taps = pair.degree + 1
    scratch = [np.empty(taps) for _ in range(4)]
    return nb_sample(pair.coeffs, pair.pad, float(x), float(y), pair.degree, pair.compat, *scratch, True)
