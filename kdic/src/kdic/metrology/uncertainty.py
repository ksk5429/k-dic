"""Predicted point covariance and influence functions of the IC-GN solution (ARCH 3 `metrology/uncertainty.py`;
ARCH 6.4 items 2 and 4; KR-080, KR-223; EV3).

Provenance: written from ARCH 6.4 and KR-080 (Cov(p) = H^-1 (sum SD^T SD var) H^-1, EV3) and the first-order
perturbation of the IC-GN fixed point derived in plans/logs/S6.md (track 2; fix round 2); no third-party code.

The solver's fixed point Phi(q) = sum_k J_k^T (f~_k - lambda g~_k(q)) = 0 (core/icgn.py) moves, to first order in the
residual image noise e(x) = e_ref(x) - lambda e_cur(x') (x' the warped sample), by dq = A^-1 sum_x SD(x)^T e(x), where
- SD = J - mean(J) - f~ (f~ . J)/|f~|^2 are the steepest-descent images of the zero-normalised criterion (the means
  and the gain absorb the projected directions);
- A = -dPhi/dq is the Jacobian of the fixed-point equation at the solution, from the current image's exact spline
  gradients along the additive parameters, D_kj = grad g(x'_k) . dx'_k/dq_j (x'_k = x_k + sum_m q_m phi_km):
  A = lambda J^T (D - mean D) + (J^T g~) w^T with w = d lambda/dq = -lambda g~^T D/|g~|^2 for the norm ratio
  |f~|/|g~| and (f~^T D - 2 lambda g~^T D)/|g~|^2 for the least-squares gain f~.g~/|g~|^2 (Compat.gain); A = J^T D
  for plain SSD (teeth T3). A maps straight to the parameters q; for a noise-free exact registration A M = H (M the
  composition Jacobian of W(q) o W(dq)^-1), so the result is EV3's sandwich. Under noise E[A] = H - C (C the
  reference noise gradient energy, core/screen.py), but A at one realisation differs from its expectation, most for
  weakly determined subsets, whose sigma the expected forms H - alpha C (first build) and H over- and under-predicted
  (fix round 2, W7: KR-080 (b) on SYN-translation at S = 9).
Hence
  influence functions  a(x) = A^-1 SD(x)^T                     (ARCH 6.4 item 4, per grey level of e)
  point covariance     Cov(q) = A^-1 B A^-T, B = sum_x SD(x)^T SD(x) s^2(x)               (independent noise)
                       B = sum_x sum_x' SD(x)^T SD(x') s(x) s(x') rho(x' - x)       (correlated model, |lag| <= 3)
with s^2(x) = var_ref(I_ref(x)) + lambda^2 var_cur(I_cur(x')) from the S5 noise model (ARCH 6.4 item 1). The smoothing
of the current image's noise by sub-pixel interpolation (which lowers its variance) is not modelled. FA-GN results
(solver="fagn") use FA-GN's own first-order response instead: A^T e = grad ZNCC = 0 at its solution gives
a(x) = M^-1 sd(x)^T with M = -Hess ZNCC and sd = A/|f~| (core/fagn.py `fagn_response`; fix round 3, W9: IC-GN's
Jacobian at an FA-GN solution, which does not solve IC-GN's equation, mispredicted sigma by up to 10^5).
sigma_u and sigma_v are labelled "predicted; random part only; bias not included (KR-203, KR-173)". In Lab Release
1.0 commands/solve_points.py reports no sigma for FA-GN results (FAGN_SIGMA_WITHHELD; the lead's rulings 18 and 19 (d):
its per-realisation coverage at S = 9 is 1.4-4.6 % beyond 3 sigma per component, against twice nominal 0.54 %); the
FA-GN response stays here for the tests and for S5.5. Serial nogil kernels per point inside chunked parallel drivers,
own linear algebra (ARCH 6.3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

import kdic._testing as _testing   # by full name, not through kdic.__getattr__ (lead ruling 60 (e))
from kdic.core.fagn import fagn_response
from kdic.core.icgn import GAIN_RULES, launch
from kdic.core.linalg import lu_factor, lu_solve
from kdic.core.screen import TO_SOLVE, nb_evaluate, nb_sample, nb_select
from kdic.core.subset import gather

PREDICTED_LABEL = "predicted; random part only; bias not included (KR-203, KR-173)"
FAGN_SIGMA_WITHHELD = "not validated for FA-GN: per-point sigma under-predicts at small subsets"   # rulings 18, 19 (d)
MAX_LAG = 3
CHUNK = 64
BLOCK = 4096                              # points per Python block of the residual-noise pass (memory bound)


@njit(nogil=True, cache=True)
def _response(f, fx, fy, cpad, pad, cur_bad, degree, compat, gain_rule, xc, yc, dx, dy, phi, q, sd, pix, vec, amat,
              piv, taps, resp, ref_clip, cur_clip, keep):
    """sd = SD rows (n_pix, n_p); resp = A^-1 at q (A = -dPhi/dq, module docstring). False when the subset leaves the
    image, the reference subset has no spread, the current subset cannot be sampled at q, or A is singular.
    Scratch: pix (8, n_pix), vec (8, n_p), amat (n_p, n_p), piv (n_p,) int64, taps (4, degree + 1), keep (n_pix,)
    uint8. ref_clip, cur_clip: the pair's clipped pixels (`ImagePair.clip_args`; the robust profile's pairs only): the
    sums run over the pixels the solver keeps (`screen.nb_select`, here at q), so a dropped pixel has a zero SD row
    and adds nothing to A, B or a mean (unit SIGMA; THEORY F3 and E2: the all-pixel sums stated a sigma 1.1 to 5.8
    times too small where pixels were dropped). With no pixel dropped every operation is the one before, bit for
    bit."""
    n = dx.size
    nm = phi.shape[1]
    npar = 2 * nm
    for k in range(n):
        r = yc + dy[k]
        c = xc + dx[k]
        if r < 0 or c < 0 or r >= f.shape[0] or c >= f.shape[1]:
            return False
    ne = nb_select(ref_clip, cur_clip, xc, yc, dx, dy, phi, q, keep)
    every = ne == n
    if ne == 0:
        return False
    fs, fxs, fys, ft, g, gt, gxs, gys = pix[0], pix[1], pix[2], pix[3], pix[4], pix[5], pix[6], pix[7]
    jsum, fj, jg, gd, fd, dsum, e, x = vec[0], vec[1], vec[2], vec[3], vec[4], vec[5], vec[6], vec[7]
    gather(f, fx, fy, xc, yc, dx, dy, fs, fxs, fys)
    if not every:
        for k in range(n):
            if keep[k] == 0:
                fs[k] = 0.0
                fxs[k] = 0.0
                fys[k] = 0.0
    f_mean = 0.0
    for k in range(n):
        f_mean += fs[k]
    f_mean /= ne
    sff = 0.0
    for k in range(n):
        ft[k] = fs[k] - f_mean if every or keep[k] != 0 else 0.0
        sff += ft[k] * ft[k]
    if not (sff > 0.0):
        return False
    code, _, sgg, sfg = nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g, gt, gxs, gys,
                                    taps[0], taps[1], taps[2], taps[3], True, keep)
    if code != TO_SOLVE:
        return False
    for i in range(npar):
        jsum[i] = 0.0
        fj[i] = 0.0
        jg[i] = 0.0
        gd[i] = 0.0
        fd[i] = 0.0
        dsum[i] = 0.0
        for j in range(npar):
            amat[i, j] = 0.0
    for k in range(n):                       # sd holds J here; amat accumulates J^T D by its 2 x 2 blocks of phi phi^T
        a, b, ga, gb, tk, uk = fxs[k], fys[k], gxs[k], gys[k], ft[k], gt[k]
        for m in range(nm):
            pm = phi[k, m]
            ja, jb, da, db = a * pm, b * pm, ga * pm, gb * pm
            sd[k, m] = ja
            sd[k, nm + m] = jb
            jsum[m] += ja
            jsum[nm + m] += jb
            fj[m] += tk * ja
            fj[nm + m] += tk * jb
            jg[m] += uk * ja
            jg[nm + m] += uk * jb
            gd[m] += uk * da
            gd[nm + m] += uk * db
            fd[m] += tk * da
            fd[nm + m] += tk * db
            dsum[m] += da
            dsum[nm + m] += db
            for el in range(nm):
                pp = pm * phi[k, el]
                amat[m, el] += a * ga * pp
                amat[m, nm + el] += a * gb * pp
                amat[nm + m, el] += b * ga * pp
                amat[nm + m, nm + el] += b * gb * pp
    if gain_rule != 2:                                   # A = lambda J^T (D - mean D) + (J^T g~) w^T
        lam = sfg / sgg if gain_rule == 1 else math.sqrt(sff / sgg)
        for j in range(npar):
            w = (fd[j] - 2.0 * lam * gd[j]) / sgg if gain_rule == 1 else -lam * gd[j] / sgg
            for i in range(npar):
                amat[i, j] = lam * (amat[i, j] - jsum[i] * dsum[j] / ne) + jg[i] * w
    for k in range(n):
        for i in range(npar):
            if every or keep[k] != 0:
                sd[k, i] -= jsum[i] / ne + ft[k] * fj[i] / sff
            else:
                sd[k, i] = 0.0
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


@njit(nogil=True, cache=True)
def _respond(method, f, fx, fy, cpad, pad, cur_bad, degree, compat, gain_rule, xc, yc, dx, dy, phi, q, sd, pix, vec,
             amat, piv, taps, resp, ref_clip, cur_clip, keep):
    """IC-GN's response (method 0, over the kept pixels: `_response`) or FA-GN's (method 1, core/fagn.py) at q."""
    if method == 1:
        return fagn_response(f, cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, sd, pix, vec, amat, piv,
                             taps, resp)
    return _response(f, fx, fy, cpad, pad, cur_bad, degree, compat, gain_rule, xc, yc, dx, dy, phi, q, sd, pix, vec,
                     amat, piv, taps, resp, ref_clip, cur_clip, keep)


@njit(nogil=True, parallel=True, cache=True)
def _covariance_chunks(f, fx, fy, cpad, pad, cur_bad, degree, compat, gain_rule, xs, ys, dx, dy, phi, q, s2, rho, index,
                       out, chunk, method, ref_clip, cur_clip):
    n_pts, n, nm = xs.size, dx.size, phi.shape[1]
    npar, lag, half = 2 * nm, (rho.shape[0] - 1) // 2, index.shape[0] // 2
    for c in prange((n_pts + chunk - 1) // chunk):
        sd, pix, vec, amat = np.empty((n, npar)), np.empty((9, n)), np.empty((8, npar)), np.empty((npar, npar))
        piv, taps, keep = np.empty(npar, np.int64), np.empty((4, degree + 1)), np.empty(n, np.uint8)
        resp, bmat, tmp = np.empty((npar, npar)), np.empty((npar, npar)), np.empty(npar)
        for p in range(c * chunk, min(n_pts, (c + 1) * chunk)):
            for i in range(npar):
                for j in range(npar):
                    out[p, i, j] = np.nan
            if not np.isfinite(s2[p, 0]):
                continue
            if not _respond(method, f, fx, fy, cpad, pad, cur_bad, degree, compat, gain_rule, int(xs[p]), int(ys[p]),
                            dx, dy, phi, q[p], sd, pix, vec, amat, piv, taps, resp, ref_clip, cur_clip, keep):
                continue
            for i in range(npar):
                for j in range(npar):
                    bmat[i, j] = 0.0
            for k in range(n):
                for i in range(npar):
                    tmp[i] = sd[k, i] * s2[p, k] if lag == 0 else 0.0
                if lag > 0:
                    for ly in range(-lag, lag + 1):
                        iy = dy[k] + ly + half
                        for lx in range(-lag, lag + 1):
                            ix = dx[k] + lx + half
                            kk = -1
                            if 0 <= iy < index.shape[0] and 0 <= ix < index.shape[1]:
                                kk = index[iy, ix]
                            if kk >= 0:
                                wgt = math.sqrt(s2[p, k] * s2[p, kk]) * rho[ly + lag, lx + lag]
                                for i in range(npar):
                                    tmp[i] += sd[kk, i] * wgt
                for i in range(npar):
                    for j in range(npar):
                        bmat[i, j] += tmp[i] * sd[k, j]
            for i in range(npar):                         # out = resp B resp^T (resp = A^-1)
                for j in range(npar):
                    s = 0.0
                    for a in range(npar):
                        for b in range(npar):
                            s += resp[i, a] * bmat[a, b] * resp[j, b]
                    out[p, i, j] = s


@njit(nogil=True, parallel=True, cache=True)
def _influence_chunks(f, fx, fy, cpad, pad, cur_bad, degree, compat, gain_rule, xs, ys, dx, dy, phi, q, out, chunk,
                      method, ref_clip, cur_clip):
    n_pts, n, nm = xs.size, dx.size, phi.shape[1]
    npar = 2 * nm
    for c in prange((n_pts + chunk - 1) // chunk):
        sd, pix, vec, amat = np.empty((n, npar)), np.empty((9, n)), np.empty((8, npar)), np.empty((npar, npar))
        piv, taps, resp = np.empty(npar, np.int64), np.empty((4, degree + 1)), np.empty((npar, npar))
        keep = np.empty(n, np.uint8)
        for p in range(c * chunk, min(n_pts, (c + 1) * chunk)):
            ok = _respond(method, f, fx, fy, cpad, pad, cur_bad, degree, compat, gain_rule, int(xs[p]), int(ys[p]), dx,
                          dy, phi, q[p], sd, pix, vec, amat, piv, taps, resp, ref_clip, cur_clip, keep)
            for i in range(npar):
                for k in range(n):
                    s = np.nan
                    if ok:
                        s = 0.0
                        for a in range(npar):
                            s += resp[i, a] * sd[k, a]
                    out[p, i, k] = s


@njit(nogil=True, parallel=True, cache=True)
def _warped_values(cpad, pad, degree, compat, xs, ys, dx, dy, phi, q, out, chunk):
    n_pts, n, nm = xs.size, dx.size, phi.shape[1]
    for c in prange((n_pts + chunk - 1) // chunk):
        wx, dwx, wy, dwy = np.empty(degree + 1), np.empty(degree + 1), np.empty(degree + 1), np.empty(degree + 1)
        for p in range(c * chunk, min(n_pts, (c + 1) * chunk)):
            for k in range(n):
                u = 0.0
                v = 0.0
                for m in range(nm):
                    u += q[p, m] * phi[k, m]
                    v += q[p, nm + m] * phi[k, m]
                val, _, _ = nb_sample(cpad, pad, (xs[p] + dx[k]) + u, (ys[p] + dy[k]) + v, degree, compat, wx, dwx,
                                      wy, dwy, False)
                out[p, k] = val


# ------------------------------------------------------------------ Python front end
@dataclass(frozen=True, eq=False)
class ResidualNoise:
    s2: np.ndarray                # (n, n_pix) residual noise variance per subset pixel (GL^2); NaN rows: not solved
    var_ref_mean: np.ndarray      # (n,) mean reference noise variance over the subset (s1 of core/accept.py)
    var_cur_mean: np.ndarray      # (n,) mean current noise variance at the warped samples (s2)


def residual_noise(pair, model, geometry, basis, xs, ys, q, gain, solved, threads=None) -> ResidualNoise:
    """s^2 = var_ref(I_ref(x)) + gain^2 var_cur(I_cur(x')) at every pixel of every solved subset (S5 noise model)."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    n, n_pix = xs.size, geometry.n_pix
    s2 = np.full((n, n_pix), np.nan)
    ref_mean, cur_mean = np.full(n, np.nan), np.full(n, np.nan)
    idx = np.flatnonzero(np.asarray(solved, dtype=bool))
    phi = np.ascontiguousarray(geometry.shape_table(basis))
    for start in range(0, idx.size, BLOCK):
        sel = idx[start:start + BLOCK]
        g = np.empty((sel.size, n_pix))
        launch(_warped_values, (pair.coeffs, pair.pad, pair.degree, pair.compat, xs[sel], ys[sel], geometry.dx,
                                geometry.dy, phi, np.ascontiguousarray(q[sel]), g, CHUNK), threads)
        rows = ys[sel].astype(np.int64)[:, None] + geometry.dy[None, :]
        cols = xs[sel].astype(np.int64)[:, None] + geometry.dx[None, :]
        v_ref = model.reference.variance_at(pair.reference[rows, cols])
        v_cur = model.current.variance_at(g)
        s2[sel] = v_ref + np.asarray(gain, dtype=np.float64)[sel, None] ** 2 * v_cur
        ref_mean[sel], cur_mean[sel] = v_ref.mean(axis=1), v_cur.mean(axis=1)
    if _testing.mutant_is("T14"):                # teeth T14: the noise variance the sigma takes, halved
        s2 = 0.5 * s2
    return ResidualNoise(s2, ref_mean, cur_mean)


def rho_table(autocorrelation) -> np.ndarray | None:
    """(2L + 1, 2L + 1) correlation of the pixel noise by lag (row = dy + L, column = dx + L), or None."""
    if autocorrelation is None:
        return None
    t = np.zeros((2 * MAX_LAG + 1, 2 * MAX_LAG + 1))
    t[MAX_LAG, MAX_LAG] = 1.0
    for (dx, dy), r in zip(autocorrelation.lags, autocorrelation.rho):
        if max(abs(dx), abs(dy)) <= MAX_LAG and np.isfinite(r):
            t[MAX_LAG + dy, MAX_LAG + dx] = t[MAX_LAG - dy, MAX_LAG - dx] = r
    return t


def _index_grid(geometry) -> np.ndarray:
    h = geometry.half
    grid = np.full((2 * h + 1, 2 * h + 1), -1, dtype=np.int64)
    grid[geometry.dy + h, geometry.dx + h] = np.arange(geometry.n_pix)
    return grid


SOLVERS = {"icgn": 0, "fagn": 1}
_NO_CLIP = np.zeros((1, 1), np.uint8)      # `screen.nb_select`'s "no clipped pixel" placeholder


def _clips(pair) -> tuple[np.ndarray, np.ndarray]:
    """The pair's clip maps as the kernels read them (`ImagePair.clip_args`); placeholders for a pair without them
    (a stand-in pair of a test, or one built before the clip maps existed)."""
    args = getattr(pair, "clip_args", None)
    return tuple(np.ascontiguousarray(m, dtype=np.uint8) for m in args()) if args is not None else (_NO_CLIP, _NO_CLIP)


def _common(pair, geometry, basis, xs, ys, q, gain_rule, solver="icgn"):
    if gain_rule not in GAIN_RULES:
        raise ValueError(f"gain_rule must be one of {tuple(GAIN_RULES)}, got {gain_rule!r}")
    if solver not in SOLVERS or (solver == "fagn" and gain_rule != "norm_ratio"):
        raise ValueError(f"solver must be one of {tuple(SOLVERS)} (FA-GN with the norm-ratio gain), got {solver!r}")
    t = pair.tables
    return (t.f, t.fx, t.fy, pair.coeffs, pair.pad, pair.cur_bad, pair.degree, pair.compat, GAIN_RULES[gain_rule],
            np.ascontiguousarray(xs, dtype=np.float64), np.ascontiguousarray(ys, dtype=np.float64), geometry.dx,
            geometry.dy, np.ascontiguousarray(geometry.shape_table(basis)), np.ascontiguousarray(q, dtype=np.float64))


def point_covariance(pair, geometry, basis, xs, ys, q, s2, rho=None, ref_var=None, threads=None, *,
                     gain_rule: str = "norm_ratio", solver: str = "icgn") -> np.ndarray:
    """(n, n_p, n_p) covariance of the scaled parameters (px^2) at the solutions q; NaN where s2 is NaN or the
    response does not exist. gain_rule and solver: the solver's (core/icgn.py GAIN_RULES; "icgn" or "fagn"). ref_var
    is not used (the actual Jacobian needs no noise model, fix round 2); it is kept so that existing callers keep
    working."""
    out = np.empty((np.size(xs), basis.n_params, basis.n_params))
    table = np.ones((1, 1)) if rho is None else np.ascontiguousarray(rho, dtype=np.float64)
    launch(_covariance_chunks, (*_common(pair, geometry, basis, xs, ys, q, gain_rule, solver),
                                np.ascontiguousarray(s2, dtype=np.float64), table, _index_grid(geometry), out, CHUNK,
                                SOLVERS[solver], *_clips(pair)), threads)
    return out


def influence_functions(pair, geometry, basis, xs, ys, q, ref_var=None, threads=None, *,
                        gain_rule: str = "norm_ratio", solver: str = "icgn") -> np.ndarray:
    """(n, n_p, n_pix) response of the scaled parameters to the residual noise e (per GL) at each subset pixel, at
    the solutions q (NaN where the response does not exist). ref_var is not used (see point_covariance)."""
    out = np.empty((np.size(xs), basis.n_params, geometry.n_pix))
    launch(_influence_chunks, (*_common(pair, geometry, basis, xs, ys, q, gain_rule, solver), out, CHUNK,
                               SOLVERS[solver], *_clips(pair)), threads)
    return out


def cross_covariance(geometry, a_i, a_j, s2_i, offset) -> np.ndarray:
    """sum over the reference pixels two subsets share of a_i(x) a_j(x)^T s^2(x) (independent noise); offset is
    centre_j - centre_i in px."""
    grid, h = _index_grid(geometry), geometry.half
    jx, jy = geometry.dx - int(offset[0]), geometry.dy - int(offset[1])
    inside = (np.abs(jx) <= h) & (np.abs(jy) <= h)
    kj = np.full(geometry.n_pix, -1)
    kj[inside] = grid[jy[inside] + h, jx[inside] + h]
    ki = np.flatnonzero(kj >= 0)
    return (np.asarray(a_i)[:, ki] * np.asarray(s2_i)[ki]) @ np.asarray(a_j)[:, kj[ki]].T


def to_true_units(basis, scale, cov) -> np.ndarray:
    """Covariance of the true-derivative parameters p = q / s^(a + b) (KR-022: exported parameters are derivatives)."""
    order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
    d = float(scale) ** order
    return np.asarray(cov) / (d[:, None] * d[None, :])
