"""Forward-additive Gauss-Newton on the ZNSSD for any basis descriptor (ARCH 3 `core/fagn.py`; ARCH 6 rows 4-5;
KR-020, KR-221): the verification twin of IC-GN and its fallback; in S11 the canonical quartic solver.

Provenance: written from the forward-additive Newton-Raphson/Gauss-Newton formulation (Bruck et al. 1989, A4 C6,
specification level) applied to the zero-normalised criterion: with F = f~/|f~| and G(q) = g~(q)/|g~(q)| the
residual e = F - G(q) is minimised by Gauss-Newton, A = dG/dq = P_G D / |g~| with D_kj = grad g(W(x_k; q)) . phi_kj
(current-image gradients at the warped samples, S5's exact spline derivatives) and P_G the projection removing the
mean and G itself; dq = (A^T A)^-1 A^T e, q <- q + dq. Expanding the projection, A^T A = (D^T D - (D^T 1)(1^T D)/N -
(D^T G)(G^T D)) / |g~|^2 and A^T e = (D^T F - ZNCC D^T G) / |g~| (1^T e = 0, G^T e = ZNCC - 1). No third-party code.

FA-GN minimises the ZNSSD exactly; IC-GN solves Pan, Li and Tong's fixed-point equation with reference gradients.
Both vanish at a zero residual, so on exact noise-free pairs they agree (S6.icgn_vs_fagn); under noise they differ
by a fraction of the random error. Screening, sampling, statistics and exit reasons are those of core/icgn.py
(the convergence test is |dq| <= tol on the additive increment). The normal matrix changes every iteration and is
factorised by the own Cholesky (SINGULAR when it is not positive definite). The predicted covariance of an FA-GN
result comes from FA-GN's own stationarity equation at its solution (`fagn_response`, fix round 3, W9), not from
IC-GN's fixed-point Jacobian, which is not zero at the FA-GN solution.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from numba import njit, prange

from kdic.core.basis import nb_increment_norm
from kdic.core.icgn import (CONVERGED, DIVERGE_REL, DIVERGED, MAX_ITER, RawSolution, SolverOptions, _fastmath_driver,
                            launch, nb_compat_c, prepare, reference_variance)
from kdic.core.linalg import cholesky_factor, cholesky_solve, lu_factor, lu_solve
from kdic.core.screen import (FLAT_GRADIENT_FRACTION, N_STATS, SINGULAR, TO_SOLVE, Z_C, Z_FMEAN, Z_GAIN, Z_GMEAN,
                              Z_STEP, Z_VARF, Z_VARG, Z_ZNCC, Z_ZNSSD, ALL_KEPT, nb_evaluate, nb_reference_side,
                              nb_sample, nb_select, noise_table)

SECOND_STEP = 1e-3     # px: central-difference step of the second derivatives in `fagn_response` (error ~ h^2/6)


@njit(nogil=True, cache=True)
def _normal_equations(ft, df, gt, dg, gxs, gys, phi, zncc, ata, ate, dsum, dgv, dfv, ne):
    """A^T A (lower triangle and mirrored) and A^T e of the exact ZNSSD Gauss-Newton step, in raster order; the mean
    of D over the ne kept pixels (a dropped pixel has g~ = 0 and zero gradients, D-166e)."""
    n = ft.size
    nm = phi.shape[1]
    npar = 2 * nm
    for i in range(npar):
        dsum[i] = 0.0
        dgv[i] = 0.0
        dfv[i] = 0.0
        for j in range(npar):
            ata[i, j] = 0.0
    for k in range(n):
        gk = gt[k] / dg
        fk = ft[k] / df
        for i in range(npar):
            di = (gxs[k] if i < nm else gys[k]) * phi[k, i % nm]
            dsum[i] += di
            dgv[i] += di * gk
            dfv[i] += di * fk
            for j in range(i + 1):
                ata[i, j] += di * (gxs[k] if j < nm else gys[k]) * phi[k, j % nm]
    for i in range(npar):
        ate[i] = (dfv[i] - zncc * dgv[i]) / dg
        for j in range(i + 1):
            ata[i, j] = (ata[i, j] - dsum[i] * dsum[j] / ne - dgv[i] * dgv[j]) / (dg * dg)
            ata[j, i] = ata[i, j]


@njit(nogil=True, cache=True)
def fagn_point(f, fx, fy, rvar, ntab, cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, inner, phi, q, stats,
               tol, max_iter, flat_tau2, kappa_max, want_c, fs, fxs, fys, ft, g, gt, gxs, gys, hess, cnoise, lfac,
               jsum, fj, work, eig, ate, dq, dgv, dfv, wx, dwx, wy, dwy, ref_clip, cur_clip, keep):
    """Solve one point by FA-GN; q (n_p,) in and out; stats (N_STATS,) out. Returns (status, iterations). The pixel
    set `keep` is fixed at the initial warp (`nb_select`, D-166e)."""
    n = dx.size
    npar = 2 * phi.shape[1]
    ne = nb_select(ref_clip, cur_clip, xc, yc, dx, dy, phi, q, keep)
    code = nb_reference_side(f, fx, fy, rvar, ntab, xc, yc, dx, dy, inner, phi, fs, fxs, fys, ft, hess, cnoise, jsum,
                             fj, work, eig, flat_tau2, kappa_max, stats, keep)
    if code != TO_SOLVE:
        return code, 0
    df = math.sqrt(stats[Z_VARF] * ne)
    code, g_mean, sgg, sfg = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g, gt, gxs,
                                         gys, wx, dwx, wy, dwy, True, keep)
    if code != TO_SOLVE:
        return code, 0
    it = 0
    z_prev = np.inf
    step = np.inf
    step_prev = np.inf
    rises = 0
    converged = False
    while True:
        dg = math.sqrt(sgg)
        zncc = sfg / (df * dg)
        z = 0.0
        for k in range(n):
            e = ft[k] / df - gt[k] / dg
            z += e * e
        stats[Z_ZNCC] = zncc
        stats[Z_ZNSSD] = z
        stats[Z_GAIN] = df / dg
        stats[Z_VARG] = sgg / ne
        stats[Z_GMEAN] = g_mean
        if want_c:
            stats[Z_C] = nb_compat_c(ft, gt, stats[Z_FMEAN], g_mean, sgg, sfg, ne)
        if it > 0:
            stats[Z_STEP] = step
        if converged:
            return CONVERGED, it
        rises = rises + 1 if z > z_prev * (1.0 + DIVERGE_REL) and step >= step_prev else 0
        if rises >= 2:
            return DIVERGED, it
        if it >= max_iter:
            return MAX_ITER, it
        z_prev = z
        _normal_equations(ft, df, gt, dg, gxs, gys, phi, zncc, hess, ate, jsum, dgv, dfv, ne)
        if not cholesky_factor(hess, lfac):
            return SINGULAR, it
        cholesky_solve(lfac, ate, dq)
        for i in range(npar):
            if not math.isfinite(dq[i]):
                return SINGULAR, it
            q[i] += dq[i]
        it += 1
        step_prev = step
        step = nb_increment_norm(dq)
        converged = step <= tol
        code, g_mean, sgg, sfg = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g, gt,
                                             gxs, gys, wx, dwx, wy, dwy, True, keep)
        if code != TO_SOLVE:
            return code, it


@njit(nogil=True, parallel=True, cache=True)
def _fagn_chunks(f, fx, fy, rvar, ntab, cpad, pad, cur_bad, degree, compat, xs, ys, dx, dy, inner, phi, q, status,
                 iters, stats, tol, max_iter, flat_tau2, kappa_max, want_c, chunk, ref_clip, cur_clip):
    n_pts = xs.size
    n = dx.size
    npar = 2 * phi.shape[1]
    taps = degree + 1
    for c in prange((n_pts + chunk - 1) // chunk):
        fs, fxs, fys, ft = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        g, gt, gxs, gys = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        hess, cnoise, lfac, work = (np.empty((npar, npar)), np.empty((npar, npar)), np.empty((npar, npar)),
                                    np.empty((npar, npar)))
        jsum, fj, eig, ate, dq, dgv, dfv, qv = (np.empty(npar), np.empty(npar), np.empty(npar), np.empty(npar),
                                                np.empty(npar), np.empty(npar), np.empty(npar), np.empty(npar))
        wx, dwx, wy, dwy = np.empty(taps), np.empty(taps), np.empty(taps), np.empty(taps)
        keep = np.empty(n, np.uint8)
        for i in range(c * chunk, min(n_pts, (c + 1) * chunk)):
            for j in range(stats.shape[1]):
                stats[i, j] = np.nan
            iters[i] = 0
            if status[i] != TO_SOLVE:
                continue
            for j in range(npar):
                qv[j] = q[i, j]
            st, it = fagn_point(f, fx, fy, rvar, ntab, cpad, pad, cur_bad, degree, compat, int(xs[i]), int(ys[i]),
                                dx, dy, inner, phi, qv, stats[i], tol, max_iter, flat_tau2, kappa_max, want_c, fs,
                                fxs, fys, ft, g, gt, gxs, gys, hess, cnoise, lfac, jsum, fj, work, eig, ate, dq, dgv,
                                dfv, wx, dwx, wy, dwy, ref_clip, cur_clip, keep)
            for j in range(npar):
                q[i, j] = qv[j]
            status[i] = st
            iters[i] = it


@njit(nogil=True, cache=True)
def fagn_response(f, cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, sd, pix, vec, amat, piv, taps,
                  resp):
    """First-order response of the FA-GN solution (fix round 3, W9). FA-GN's stationarity equation is Psi(q) =
    A^T e = grad_q ZNCC(q) = 0 (module docstring); a residual image noise e(x) = e_ref(x) - lambda e_cur(x')
    (lambda = |f~|/|g~|) moves it by A^T e / |f~|, so dq = M^-1 sum_x sd(x)^T e(x) with sd = A / |f~| and M =
    -dPsi/dq = -Hess ZNCC at q. With c = F . g~, s = |g~|, c_i = F . D_i, s_i = g~ . D_i / s:
    M_ij = -sum_k D_kij w_k + (c/s^3)(D~_i . D~_j) + (c_i s_j + c_j s_i)/s^2 - 3 c s_i s_j / s^3,
    w_k = (F_k - (c/s) G_k)/s, D_kij the second derivatives of g(W(x_k; q)) along phi (central differences of S5's
    exact spline gradients, step SECOND_STEP px). The Gauss-Newton normal matrix A^T A alone (rho N) carries the
    current image's noise gradient energy and under-predicts sigma (plans/logs/S6.md, fix round 3). Writes sd
    (n_pix, n_p) and resp = M^-1; False when the subset leaves the image, cannot be sampled, or M is singular.
    Scratch: pix (9, n_pix), vec (8, n_p), amat (n_p, n_p), piv (n_p,) int64, taps (4, degree + 1)."""
    n = dx.size
    nm = phi.shape[1]
    npar = 2 * nm
    for k in range(n):
        if yc + dy[k] < 0 or xc + dx[k] < 0 or yc + dy[k] >= f.shape[0] or xc + dx[k] >= f.shape[1]:
            return False
    fs, gxx, gxy, ft, g, gt, gxs, gys, gyy = pix[0], pix[1], pix[2], pix[3], pix[4], pix[5], pix[6], pix[7], pix[8]
    dsum, ci, gd, si, e, x = vec[0], vec[1], vec[2], vec[3], vec[4], vec[5]
    sf = 0.0
    for k in range(n):
        fs[k] = f[yc + dy[k], xc + dx[k]]
        sf += fs[k]
    sff = 0.0
    for k in range(n):
        ft[k] = fs[k] - sf / n
        sff += ft[k] * ft[k]
    if not (sff > 0.0):
        return False
    wx, dwx, wy, dwy = taps[0], taps[1], taps[2], taps[3]
    code, _, sgg, sfg = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g, gt, gxs, gys,
                                    wx, dwx, wy, dwy, True, ALL_KEPT)
    if code != TO_SOLVE:
        return False
    df, dg = math.sqrt(sff), math.sqrt(sgg)
    c = sfg / df
    h = SECOND_STEP
    for k in range(n):
        u = 0.0
        v = 0.0
        for m in range(nm):
            u += q[m] * phi[k, m]
            v += q[nm + m] * phi[k, m]
        xk, yk = (xc + dx[k]) + u, (yc + dy[k]) + v
        _, ap, bp = nb_sample(cpad, pad, xk + h, yk, degree, compat, wx, dwx, wy, dwy, True)
        _, am, bm = nb_sample(cpad, pad, xk - h, yk, degree, compat, wx, dwx, wy, dwy, True)
        _, _, cp = nb_sample(cpad, pad, xk, yk + h, degree, compat, wx, dwx, wy, dwy, True)
        _, _, cm = nb_sample(cpad, pad, xk, yk - h, degree, compat, wx, dwx, wy, dwy, True)
        gxx[k], gxy[k], gyy[k] = (ap - am) / (2.0 * h), (bp - bm) / (2.0 * h), (cp - cm) / (2.0 * h)
    for i in range(npar):
        dsum[i] = 0.0
        ci[i] = 0.0
        gd[i] = 0.0
        for j in range(npar):
            amat[i, j] = 0.0
    cs3 = c / (dg * dg * dg)
    for k in range(n):
        wk = (ft[k] / df - (c / dg) * gt[k] / dg) / dg
        a, b, uu, uv, vv = gxs[k], gys[k], gxx[k] * wk, gxy[k] * wk, gyy[k] * wk
        for m in range(nm):
            pm = phi[k, m]
            dsum[m] += a * pm
            dsum[nm + m] += b * pm
            ci[m] += ft[k] / df * a * pm
            ci[nm + m] += ft[k] / df * b * pm
            gd[m] += gt[k] * a * pm
            gd[nm + m] += gt[k] * b * pm
            for el in range(nm):
                pp = pm * phi[k, el]
                amat[m, el] += cs3 * a * a * pp - uu * pp
                amat[m, nm + el] += cs3 * a * b * pp - uv * pp
                amat[nm + m, el] += cs3 * b * a * pp - uv * pp
                amat[nm + m, nm + el] += cs3 * b * b * pp - vv * pp
    for i in range(npar):
        si[i] = gd[i] / dg
    for i in range(npar):
        for j in range(npar):
            amat[i, j] += (-cs3 * dsum[i] * dsum[j] / n + (ci[i] * si[j] + ci[j] * si[i]) / (dg * dg)
                           - 3.0 * cs3 * si[i] * si[j])
    for k in range(n):                          # sd = A / |f~|, A = (D~ - G (G . D~)) / |g~|
        a, b = gxs[k], gys[k]
        for i in range(npar):
            dk = (a if i < nm else b) * phi[k, i % nm]
            sd[k, i] = (dk - dsum[i] / n - gt[k] * gd[i] / sgg) / (dg * df)
    if not lu_factor(amat, amat, piv):
        return False
    for j in range(npar):
        for i in range(npar):
            e[i] = 0.0
        e[j] = 1.0
        lu_solve(amat, piv, e, x)
        for i in range(npar):
            resp[i, j] = x[i]
    return True


@functools.cache
def _fastmath_fagn():
    return _fastmath_driver(_fagn_chunks, "fagn_point", fagn_point)


def run_fagn(pair, geometry, basis, xs, ys, q0, options: SolverOptions = SolverOptions(), preset=None,
             ref_var=None) -> RawSolution:
    """FA-GN at the given integer centres from the initial scaled parameters q0 (n, n_p); ZNSSD gain only. ref_var
    only fills the noise_share statistic: FA-GN's normal matrix is not compensated (it is the verification twin)."""
    if options.gain_rule != "norm_ratio":
        raise ValueError("FA-GN minimises the ZNSSD itself; the compat gain and SSD rules exist for IC-GN only")
    if options.translation_only:
        raise ValueError("teeth T2 (KDIC_MUTANT=T2, translation-only warp) exists for IC-GN only; FA-GN refuses it "
                         "rather than run an unmutated solve")
    xs, ys, q, status, phi = prepare(pair, geometry, basis, xs, ys, q0, preset)
    iters = np.zeros(xs.size, dtype=np.int32)
    stats = np.full((xs.size, N_STATS), np.nan)
    kernel = _fastmath_fagn() if options.fastmath else _fagn_chunks
    tau = FLAT_GRADIENT_FRACTION * pair.full_scale
    t = pair.tables
    launch(kernel, (t.f, t.fx, t.fy, reference_variance(pair, ref_var), noise_table(pair.degree),
                    pair.coeffs, pair.pad, pair.cur_bad, pair.degree, pair.compat, xs, ys, geometry.dx, geometry.dy,
                    geometry.interior, phi, q, status, iters, stats, float(options.tol_px), int(options.max_iter),
                    tau * tau, float(options.kappa_max), bool(options.compat_c), int(options.chunk),
                    *pair.clip_args()), options.threads)
    return RawSolution(q, status, iters, stats)
