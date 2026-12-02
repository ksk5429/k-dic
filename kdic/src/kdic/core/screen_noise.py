"""Noise-aware screening measures (KR-012 under image noise; plan S6 fix rounds 3-7, W8; the lead's rulings 7, 16
and 21).

Provenance: written from KR-012 (FLAT, DEGENERATE), the lead's ruling 7 of 2026-10-25 (a rotation-invariant,
noise-referenced DEGENERATE test on the weakest direction of the translation structure tensor), rulings 16 and 21 (a)
of 2026-10-26 (Scharr's derivative on the subset's interior pixels only), Scharr's 3 x 3 derivative (H. Scharr, PhD
thesis, Heidelberg 2000: the cross-smoothing (3, 10, 3) / 16 chosen so that the gradient direction is nearly
independent of the frequency), the white-noise response of a linear stencil and the chi-square law of a sum of
squares of correlated Gaussian noise (Satterthwaite's matching of two moments, Wilson and Hilferty's cube-root normal
approximation); no third-party code.

The exact spline derivatives of a noisy reference carry the white-noise gradient energy G var(x) per pixel (G the
interpolant's derivative noise factor), which fills the directions a texture leaves empty, so kappa(H) and the mean
squared gradient of a noisy 1-D stripe or uniform patch look like texture. With a noise model (var > 0)
core/screen.py therefore also applies, net of the predicted noise:
- FLAT when the subset's grey-level spread is not significant, (sum f~^2 - (1 - 1/N) sum var) / sqrt(2 sum var^2) <
  SCREEN_Z, or the KR-012 gradient measure net of its noise energy, max(sum f_x^2, sum f_y^2) - G sum var, is below
  tau^2 N (fix round 3);
- DEGENERATE when the weakest direction of the subset's translation structure tensor holds no texture above the
  noise at SCREEN_Z (fix round 4, ruling 7; it replaced fix round 3's anisotropy ratio, which used S5's mirror at the
  subset border and so was not rotation-invariant).

The translation structure tensor T = sum g g^T - (sum g)(sum g)^T / m - (sum f~ g)(sum f~ g)^T / sum f~^2 is formed
from Scharr's derivative g = (D_x f, D_y f), D_x = (-1, 0, 1) / 2 along x times (3, 10, 3) / 16 along y (D_y its
transpose), at the m interior pixels of the subset (`SubsetGeometry.interior`: the pixels whose 3 x 3 stencil lies
inside the subset, the outer one-pixel ring left out; ruling 16), so the stencil reads subset pixels only and a
subset wholly inside a 1-D patch is judged on the patch alone (no border rule is applied). The mean and the reference
intensity direction are projected out as in H, f~ about the mean of the m pixels. For a 1-D texture
p(x cos t + y sin t) a plane-wave component of frequency w along t has the gradient direction
(sin w_x L(w_y), L(w_x) sin w_y), L(w) = (10 + 6 cos w) / 16, and sin w / (w L(w)) stays within 3 % of 1 for
w <= 2 rad/px, so every component of a band-limited grating (periods down to about 3 px) points very nearly the same
way and the field stays rank one to well below the noise at any angle (rotation-invariant). Fix round 4 used central
differences, whose response sin w makes the harmonics of a non-sinusoidal grating point in different directions off
the pixel axes: a two-harmonic grating filled the weak direction with 1.0-1.1 times the 0.5 GL noise energy and was
never DEGENERATE at 15-75 deg (check 5, W8 (d)). Fix round 6 built ruling 19 (a)'s test on S5's spline derivatives
(the H of the solver); ruling 21 withdrew it: their effective filter reaches several pixels beyond the interior
(weight h_(m+2) m px inside a patch), so subsets 1-3 px inside a 1-D patch beside other texture were accepted with
wrong values along the stripes, and their noise gain G = 1.89 against Scharr's 0.23 refused most of a low-contrast
row (plans/logs/S6.md, fix round 6). An aliased 1-D texture (content above the Nyquist rate, for example a sharp
square-wave grating) is 2-D in every derivative of its samples, and band-limited content near the Nyquist rate is
not rank one under any 3 x 3 stencil; this test does not refuse either at low noise (rulings 19 (b) and 21 (c): a
named limitation of Lab Release 1.0, measured by validation/measurements/S6/).

With lambda the smaller eigenvalue of T and e its unit eigenvector, the noise-only energy along e has
    mu0 = sum_k c_k,  c_k = e_x^2 v_x,k + e_y^2 v_y,k + 2 e_x e_y v_xy,k,
    v_x = sum_ij D_x,ij^2 var(x + ij),  v_y = sum_ij D_y,ij^2 var(x + ij),  v_xy = sum_ij D_x,ij D_y,ij var(x + ij)
(white noise of variance var at each pixel; v_xy, the cross-covariance of the two derivatives at a pixel, vanishes
for constant var), and Var = 2 ell sum_k c_k^2 with ell(e) = L1 + K e_x^2 e_y^2, the sum over lags of the squared
noise autocorrelation of e . g for white noise (`stencil_constants`: L1 = 2.293, K = 0.534), so lambda / mu0 ~
chi2(nu) / nu with nu = mu0^2 / (ell sum c_k^2) under "no texture along e", and
    z = ((lambda / mu0)^(1/3) - (1 - a)) / sqrt(a),  a = 2 / (9 nu)   (-inf when lambda <= 0).
DEGENERATE when z < SCREEN_Z. The two projections remove about two of the m noise degrees of freedom and the
eigenvalue is the minimum over directions; both make z smaller under the null, so the test errs towards DEGENERATE.
Noise is treated as white, as in C of core/screen.py. SCREEN_Z is a design constant [prop] for S5.5.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from numba import njit

from kdic.core.subset import ReferenceTables
from kdic.image.bspline import BSplineImage

SCREEN_Z = 3.09                 # one-sided normal quantile at 0.999 [prop] (the FLAT level; ruling 7)
SCHARR_D = (-0.5, 0.0, 0.5)     # Scharr's derivative along the axis (offsets -1, 0, 1)
SCHARR_L = (3.0 / 16.0, 10.0 / 16.0, 3.0 / 16.0)   # and his cross-smoothing (offsets -1, 0, 1)


def _stencils() -> tuple[np.ndarray, np.ndarray]:
    """D_x and D_y as 3 x 3 correlation stencils, rows y and columns x (offsets -1, 0, 1)."""
    dx = np.outer(np.array(SCHARR_L), np.array(SCHARR_D))
    return dx, dx.T.copy()


def _lag_products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """sum_p a[p] b[p + lag] for every lag of two 3 x 3 stencils (a 5 x 5 table, lags -2 ... 2)."""
    out = np.zeros((5, 5))
    for ly in range(-2, 3):
        for lx in range(-2, 3):
            s = 0.0
            for py in range(3):
                for px in range(3):
                    qy, qx = py + ly, px + lx
                    if 0 <= qy < 3 and 0 <= qx < 3:
                        s += a[py, px] * b[qy, qx]
            out[ly + 2, lx + 2] = s
    return out


@functools.cache
def stencil_constants() -> tuple[float, float]:
    """(L1, K) of ell(e) = L1 + K e_x^2 e_y^2 for Scharr's stencil (module docstring): ell is a quartic form in e,
    symmetric under x <-> y and each sign flip, so it is fixed by its values along an axis and at 45 deg."""
    dx, dy = _stencils()
    rxx, ryy = _lag_products(dx, dx), _lag_products(dy, dy)
    rxy = _lag_products(dx, dy) + _lag_products(dy, dx)
    g = float(np.sum(dx * dx))

    def ell(ex: float, ey: float) -> float:
        r = ex * ex * rxx + ey * ey * ryy + ex * ey * rxy
        return float(np.sum(r * r)) / (g * g)
    l1 = ell(1.0, 0.0)
    return l1, 4.0 * (ell(math.sqrt(0.5), math.sqrt(0.5)) - l1)


@functools.cache
def noise_table(degree: int) -> np.ndarray:
    """[G, L1, K]: G the derivative noise factor sum h^2 of S5's spline derivative at integer pixels (a delta image;
    the FLAT measure and C of core/screen.py), L1 and K the translation test's `stencil_constants`."""
    n = 257
    delta = np.zeros((9, n))
    delta[4, n // 2] = 1.0
    h = ReferenceTables.from_spline(BSplineImage.from_image(delta, degree)).fx[4]
    out = np.array([float(np.sum(h ** 2)), *stencil_constants()])
    out.setflags(write=False)
    return out


@njit(nogil=True, cache=True)
def stencil_inside(f, r, c):
    """True when the 3 x 3 stencil of pixel (r, c) lies inside the image."""
    return 0 < r < f.shape[0] - 1 and 0 < c < f.shape[1] - 1


@njit(nogil=True, cache=True)
def _sweep(f, rvar, xc, yc, dx, dy, inner, f_mean, sums):
    """One pass over the subset's interior pixels (inner; their stencil also inside the image). Returns (m, sum f);
    when f_mean is finite it also fills sums with the sums of gx^2, gy^2, gx gy, gx, gy, f~ gx, f~ gy, f~^2
    (Scharr's g) and of the noise terms vx, vy, vxy, vx^2, vy^2, vxy^2, vx vy, vx vxy, vy vxy (module docstring)."""
    m = sf = 0.0
    second = not math.isnan(f_mean)
    for i in range(sums.size):
        sums[i] = 0.0
    for k in range(dx.size):
        r = yc + dy[k]
        c = xc + dx[k]
        if not (inner[k] and stencil_inside(f, r, c)):
            continue
        v = f[r, c]
        m += 1.0
        sf += v
        if second:
            a = (3.0 * (f[r - 1, c + 1] - f[r - 1, c - 1]) + 10.0 * (f[r, c + 1] - f[r, c - 1])
                 + 3.0 * (f[r + 1, c + 1] - f[r + 1, c - 1])) / 32.0
            b = (3.0 * (f[r + 1, c - 1] - f[r - 1, c - 1]) + 10.0 * (f[r + 1, c] - f[r - 1, c])
                 + 3.0 * (f[r + 1, c + 1] - f[r - 1, c + 1])) / 32.0
            corners = rvar[r - 1, c - 1] + rvar[r - 1, c + 1] + rvar[r + 1, c - 1] + rvar[r + 1, c + 1]
            vx = (9.0 * corners + 100.0 * (rvar[r, c + 1] + rvar[r, c - 1])) / 1024.0
            vy = (9.0 * corners + 100.0 * (rvar[r + 1, c] + rvar[r - 1, c])) / 1024.0
            vxy = 9.0 * (rvar[r + 1, c + 1] + rvar[r - 1, c - 1] - rvar[r - 1, c + 1] - rvar[r + 1, c - 1]) / 1024.0
            t = v - f_mean
            sums[0] += a * a
            sums[1] += b * b
            sums[2] += a * b
            sums[3] += a
            sums[4] += b
            sums[5] += t * a
            sums[6] += t * b
            sums[7] += t * t
            sums[8] += vx
            sums[9] += vy
            sums[10] += vxy
            sums[11] += vx * vx
            sums[12] += vy * vy
            sums[13] += vxy * vxy
            sums[14] += vx * vy
            sums[15] += vx * vxy
            sums[16] += vy * vxy
    return m, sf


@njit(nogil=True, cache=True)
def nb_translation_z_parts(f, rvar, ntab, xc, yc, dx, dy, inner):
    """(z, lambda / mu0, nu, e_x, e_y) of the weakest translation direction over the interior pixels (module
    docstring); ntab = noise_table (ntab[1], ntab[2] = L1, K). z is NaN without noise energy or usable pixels, -inf
    when lambda <= 0."""
    sums = np.empty(17)
    m, sf = _sweep(f, rvar, xc, yc, dx, dy, inner, np.nan, sums)
    if not (m > 0.0):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    _sweep(f, rvar, xc, yc, dx, dy, inner, sf / m, sums)
    sxx, syy, sxy, jx, jy, fjx, fjy, sff = sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums[7]
    p = sxx - jx * jx / m
    s_ = syy - jy * jy / m
    o = sxy - jx * jy / m
    if sff > 0.0:
        p -= fjx * fjx / sff
        s_ -= fjy * fjy / sff
        o -= fjx * fjy / sff
    dif = math.sqrt(0.25 * (p - s_) * (p - s_) + o * o)
    lam = 0.5 * (p + s_) - dif
    if o == 0.0:
        ex, ey = (1.0, 0.0) if p <= s_ else (0.0, 1.0)
    else:
        ax, ay = lam - s_, o                      # two forms of the eigenvector; keep the better conditioned
        bx, by = o, lam - p
        if ax * ax + ay * ay >= bx * bx + by * by:
            ex, ey = ax, ay
        else:
            ex, ey = bx, by
        norm = math.sqrt(ex * ex + ey * ey)
        ex, ey = ex / norm, ey / norm
    wx, wy, wxy = ex * ex, ey * ey, ex * ey
    mu0 = wx * sums[8] + wy * sums[9] + 2.0 * wxy * sums[10]
    c2 = (wx * wx * sums[11] + wy * wy * sums[12] + 4.0 * wx * wy * sums[13] + 2.0 * wx * wy * sums[14]
          + 4.0 * wx * wxy * sums[15] + 4.0 * wy * wxy * sums[16])
    if not (mu0 > 0.0 and c2 > 0.0):
        return np.nan, np.nan, np.nan, ex, ey
    ell = ntab[1] + ntab[2] * wx * wy
    nu = mu0 * mu0 / (ell * c2)
    ratio = lam / mu0
    if not (ratio > 0.0):
        return -np.inf, ratio, nu, ex, ey
    a = 2.0 / (9.0 * nu)
    return (ratio ** (1.0 / 3.0) - (1.0 - a)) / math.sqrt(a), ratio, nu, ex, ey


@njit(nogil=True, cache=True)
def nb_translation_z(f, rvar, ntab, xc, yc, dx, dy, inner):
    """z of the weakest translation direction against the noise (DEGENERATE below SCREEN_Z)."""
    return nb_translation_z_parts(f, rvar, ntab, xc, yc, dx, dy, inner)[0]
