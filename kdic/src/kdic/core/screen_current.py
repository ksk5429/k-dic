"""The current side of a subset, shared by IC-GN, FA-GN and the uncertainty pass (ARCH 6.3 rules 1-2; KR-024).

Provenance: `nb_sample` and `nb_evaluate` were moved here unchanged from `core/screen.py` by unit RQ-MERGE2
(KR-155: screen.py had grown to 476 lines with D-166e's pixel set); their provenance is screen.py's (KR-012, KR-024,
KR-027, ARCH 6.3 rules 1-2; the pixel set `keep` of `screen.nb_select`, D-166e, unit RQ2). No third-party code.
`core/screen.py` imports both back, and the exit codes below, so every caller reads them there as before.

- `nb_sample`: S5's B-spline weights on the padded coefficients, S5's order of operations (track X: A1's weights).
- `nb_evaluate`: the warped subset in raster order; OUT_OF_BOUNDS, NAN_INPUT, SINGULAR.
"""
from __future__ import annotations

import math

from numba import njit

from kdic.image.bspline import _weights      # S5 exposes no per-point nogil kernel (lead informed)
from kdic.image.compat_taps import compat_sample           # track X (KR-140; lead ruling 58 1.25 (b))
from kdic.status import Status

TO_SOLVE = -1
SINGULAR, OUT_OF_BOUNDS, NAN_INPUT = int(Status.SINGULAR), int(Status.OUT_OF_BOUNDS), int(Status.NAN_INPUT)


# ------------------------------------------------------------------ the current side of a subset
@njit(nogil=True, cache=True)
def nb_sample(cpad, pad, x, y, degree, compat, wx, dwx, wy, dwy, grad):
    """Value (and, with grad, the exact gradient) of the current spline at (x, y); S5's order of operations."""
    if compat:                                  # track X: A1 C34's weights, A1 C35's derivatives (ruling 58 1.25 (b))
        return compat_sample(cpad, pad, False, x, y, degree, wx, dwx, wy, dwy, grad)
    half = degree // 2
    sx = int(math.floor(x)) - half
    sy = int(math.floor(y)) - half
    _weights(x, sx, degree, wx, dwx)
    _weights(y, sy, degree, wy, dwy)
    v = 0.0
    gx = 0.0
    gy = 0.0
    for i in range(degree + 1):
        row = sy + i + pad
        rv = 0.0
        rd = 0.0
        for j in range(degree + 1):
            c = cpad[row, sx + j + pad]
            rv += wx[j] * c
            if grad:
                rd += dwx[j] * c
        v += wy[i] * rv
        if grad:
            gx += wy[i] * rd
            gy += dwy[i] * rv
    return v, gx, gy


@njit(nogil=True, cache=True)
def nb_evaluate(cpad, pad, cur_bad, degree, compat, xc, yc, dx, dy, phi, q, ft, g, gt, gxs, gys, wx, dwx, wy, dwy,
                grad, keep):
    """Sample the current subset at W(q) in raster order. Returns (code, g_mean, sum g~^2, sum f~ g~); code is
    TO_SOLVE on success, else OUT_OF_BOUNDS, NAN_INPUT or SINGULAR (a non-finite position, no grey-level spread).
    keep: the pixel set of `nb_select` (ALL_KEPT: every pixel); a dropped pixel is not sampled, gets g~ = 0 and zero
    gradients, and g_mean is over the kept pixels."""
    h = cur_bad.shape[0]
    w = cur_bad.shape[1]
    n = dx.size
    nm = phi.shape[1]
    every = keep.size == 0
    sg = 0.0
    kept = 0
    for k in range(n):
        u = 0.0
        v = 0.0
        for m in range(nm):
            u += q[m] * phi[k, m]
            v += q[nm + m] * phi[k, m]
        x = (xc + dx[k]) + u
        y = (yc + dy[k]) + v
        if not (math.isfinite(x) and math.isfinite(y)):
            return SINGULAR, 0.0, 0.0, 0.0
        if x < 0.0 or y < 0.0 or x > w - 1.0 or y > h - 1.0:
            return OUT_OF_BOUNDS, 0.0, 0.0, 0.0
        if cur_bad[int(y), int(x)] != 0:
            return NAN_INPUT, 0.0, 0.0, 0.0
        if not every and keep[k] == 0:
            g[k] = 0.0
            gxs[k] = 0.0
            gys[k] = 0.0
            continue
        kept += 1
        val, gx, gy = nb_sample(cpad, pad, x, y, degree, compat, wx, dwx, wy, dwy, grad)
        g[k] = val
        gxs[k] = gx
        gys[k] = gy
        sg += val
    g_mean = sg / float(max(kept, 1))
    sgg = 0.0
    sfg = 0.0
    for k in range(n):
        if not every and keep[k] == 0:
            gt[k] = 0.0
            continue
        t = g[k] - g_mean
        gt[k] = t
        sgg += t * t
        sfg += ft[k] * t
    if not (sgg > 0.0):
        return SINGULAR, g_mean, 0.0, 0.0
    return TO_SOLVE, g_mean, sgg, sfg
