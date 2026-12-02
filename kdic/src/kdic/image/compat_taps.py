"""The compat tap rule's weights (KR-140; plan S7b track X; lead ruling 58 1.25 (b), X-g).

Provenance: written by the S7b X author from re/analysis/A1_correlation_core.md (A1) C34 and C35 and KDIC_REQUIREMENTS.md
KR-140 at specification level; no OpteCAL source or output, no third-party code. Owner: the X author alone.

Under `Interpolant.tap_rule = "compat"` the n + 1 taps of the odd degree n start at floor(x + 0.5) - floor(n/2), and
each tap's weight is the polynomial of the B-spline piece that the tap takes for local offsets w = x - floor(x + 0.5)
in [0, 1), evaluated at the actual w (A1 C34). Below a fractional part of 0.5 that is the true spline, bit for bit.
From 0.5 on, w lies in [-0.5, 0): the polynomials extrapolate, so the far-right tap gets a (negative) weight and the
far-left tap of the true spline is dropped. The derivative along an axis is the exact derivative of the spline,
beta^(n-1)(t + 1/2) - beta^(n-1)(t - 1/2) on the true window floor(x) - floor(n/2), and only the cross axis takes the
compat weights (A1 C35): d/dx = sum_i wy_i sum_j beta^n'(x - l_j) c[k_i, l_j], with the rows k from the compat window
in y and the columns l from the true window in x.

`compat_sample` serves both evaluators with one order of operations, so they agree bit for bit: S5's `BSplineImage`
(through `evaluate`, coefficients indexed by the whole-sample mirror) and S6's per-sample `core.screen.nb_sample`
(coefficients padded by that mirror).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from kdic.image.bspline import _mirror, _weights


@njit(nogil=True, cache=True)
def _piece(t, m, degree):
    """The polynomial of beta^n (n = 3 or 5) on [m, m + 1), at any t: no range check, so it extrapolates. beta^n is
    even, so the piece on [m, m + 1) with m < 0 is the piece on [-m - 1, -m) at -t."""
    a = t if m >= 0 else -t
    k = m if m >= 0 else -m - 1
    if degree == 3:
        if k == 0:
            return 2.0 / 3.0 - a * a + 0.5 * a * a * a
        d = 2.0 - a
        return d * d * d / 6.0
    if k == 0:
        a2 = a * a
        return 0.55 + a2 * (-0.5 + a2 * (0.25 - a / 12.0))
    if k == 1:
        return 0.425 + a * (0.625 + a * (-1.75 + a * (1.25 + a * (-0.375 + a / 24.0))))
    d = 3.0 - a
    d2 = d * d
    return d2 * d2 * d / 120.0


@njit(nogil=True, cache=True)
def _axis(x, degree, w, d):
    """One axis: (s, t), the compat window's first tap with its weights in w and the true window's first tap with the
    exact derivative in d. Below a fractional part of 0.5, s == t and w holds the true spline's weights."""
    half = degree // 2
    t = int(math.floor(x)) - half
    _weights(x, t, degree, w, d)
    s = int(math.floor(x + 0.5)) - half
    if s != t:
        for j in range(degree + 1):
            w[j] = _piece(x - (s + j), half - j, degree)
    return s, t


@njit(nogil=True, cache=True)
def _at(k, n, pad, mirror):
    return _mirror(k, n) if mirror else k + pad


@njit(nogil=True, cache=True)
def compat_sample(coeffs, pad, mirror, x, y, degree, wx, dwx, wy, dwy, grad):
    """Value (and, with grad, d/dx and d/dy) at (x, y) under the compat rule. `mirror`: index `coeffs` by the
    whole-sample mirror (S5's layout); else `coeffs` is padded by `pad` (S6's). wx, dwx, wy, dwy: scratch of n + 1."""
    h, w = coeffs.shape
    m = degree + 1
    sx, tx = _axis(x, degree, wx, dwx)
    sy, ty = _axis(y, degree, wy, dwy)
    v = 0.0
    gx = 0.0
    gy = 0.0
    for i in range(m):
        row = _at(sy + i, h, pad, mirror)
        rv = 0.0
        rd = 0.0
        for j in range(m):
            rv += wx[j] * coeffs[row, _at(sx + j, w, pad, mirror)]
            if grad:
                rd += dwx[j] * coeffs[row, _at(tx + j, w, pad, mirror)]
        v += wy[i] * rv
        if grad:
            gx += wy[i] * rd
    if grad:
        for i in range(m):
            row = _at(ty + i, h, pad, mirror)
            rv = 0.0
            for j in range(m):
                rv += wx[j] * coeffs[row, _at(sx + j, w, pad, mirror)]
            gy += dwy[i] * rv
    return v, gx, gy


@njit(cache=True)
def evaluate(coeffs, xs, ys, degree, out_v, out_gx, out_gy):
    """`BSplineImage.values_and_gradients` under the compat rule (serial; NaN where a coordinate is not finite)."""
    m = degree + 1
    wx = np.empty(m)
    dwx = np.empty(m)
    wy = np.empty(m)
    dwy = np.empty(m)
    for p in range(xs.size):
        x = xs[p]
        y = ys[p]
        if not (math.isfinite(x) and math.isfinite(y)):
            out_v[p] = np.nan
            out_gx[p] = np.nan
            out_gy[p] = np.nan
            continue
        v, gx, gy = compat_sample(coeffs, 0, True, x, y, degree, wx, dwx, wy, dwy, True)
        out_v[p] = v
        out_gx[p] = gx
        out_gy[p] = gy
