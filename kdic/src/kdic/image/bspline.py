"""B-spline interpolation of degree 3 or 5 with exact derivatives (KR-030, KR-031; ARCH 3 `image/bspline.py`).

Provenance: written from KR-030 and the published definitions of the centred B-spline beta^n, its derivative
beta^n'(t) = beta^(n-1)(t + 1/2) - beta^(n-1)(t - 1/2), the interpolation condition and the whole-sample
mirror extension (Unser 1999, IEEE Signal Process. Mag. 16(6):22-38; Thevenaz, Blu and Unser 2000, IEEE Trans.
Med. Imaging 19(7):739-758). The prefilter is scipy.ndimage.spline_filter in mode "mirror" (KR-030). The compat
tap rule is written from the KR-030 statement only (specification level, KR-140). No OpteCAL, EPFL or other
third-party DIC code.

Model: f(x, y) = sum_i sum_j c[i, j] beta^n(y - i) beta^n(x - j), with c the coefficients extended by
whole-sample mirror symmetry (index k reflected about 0 and N - 1). x is the column, y the row, integers at
pixel centres (ARCH 4.4). For odd n the n + 1 non-zero taps start at floor(x) - floor(n/2) ("correct"). The
"compat" rule starts at floor(x + 0.5) - floor(n/2): past every half-integer it drops a non-zero tap, the
OpteCAL 1.0.8 defect that teeth T1 and KR-031 (c) detect; its weights are A1 C34's, in kdic.image.compat_taps
(track X, KR-140). Points outside the image take the mirror extension;
screening them is the solver's job (core/screen.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import ndimage

from kdic.settings import Interpolant

DEGREES = (3, 5)
TAP_RULES = ("correct", "compat")
_LATER = {7: "S10.6", 9: "S10.6"}       # KR-032: own poles for degrees 7 and 9 (plan S10.6)


def _check(degree: int, tap_rule: str) -> None:
    if degree in _LATER:
        raise ValueError(f"B-spline degree {degree} is not available before plan step {_LATER[degree]} (KR-032)")
    if isinstance(degree, bool) or not isinstance(degree, int) or degree not in DEGREES:
        raise ValueError(f"B-spline degree must be one of {DEGREES}, got {degree!r}")
    if tap_rule not in TAP_RULES:
        raise ValueError(f"tap_rule must be one of {TAP_RULES}, got {tap_rule!r}")


# ------------------------------------------------------------------ centred B-splines (piecewise polynomials)
@njit(cache=True)
def _b2(t):
    a = abs(t)
    if a < 0.5:
        return 0.75 - a * a
    if a < 1.5:
        d = a - 1.5
        return 0.5 * d * d
    return 0.0


@njit(cache=True)
def _b3(t):
    a = abs(t)
    if a < 1.0:
        return 2.0 / 3.0 - a * a + 0.5 * a * a * a
    if a < 2.0:
        d = 2.0 - a
        return d * d * d / 6.0
    return 0.0


@njit(cache=True)
def _b4(t):
    a = abs(t)
    if a < 0.5:
        a2 = a * a
        return 115.0 / 192.0 + a2 * (-0.625 + 0.25 * a2)
    if a < 1.5:
        return 55.0 / 96.0 + a * (5.0 / 24.0 + a * (-1.25 + a * (5.0 / 6.0 - a / 6.0)))
    if a < 2.5:
        d = 2.5 - a
        d2 = d * d
        return d2 * d2 / 24.0
    return 0.0


@njit(cache=True)
def _b5(t):
    a = abs(t)
    if a < 1.0:
        a2 = a * a
        return 0.55 + a2 * (-0.5 + a2 * (0.25 - a / 12.0))
    if a < 2.0:
        return 0.425 + a * (0.625 + a * (-1.75 + a * (1.25 + a * (-0.375 + a / 24.0))))
    if a < 3.0:
        d = 3.0 - a
        d2 = d * d
        return d2 * d2 * d / 120.0
    return 0.0


@njit(cache=True)
def _mirror(k, n):
    """Whole-sample mirror index: ... 2 1 | 0 1 2 ... n-1 | n-2 n-3 ..."""
    if n == 1:
        return 0
    period = 2 * (n - 1)
    k = abs(k) % period
    if k >= n:
        k = period - k
    return k


@njit(cache=True)
def _weights(x, start, degree, w, d):
    for j in range(degree + 1):
        t = x - (start + j)
        if degree == 3:
            w[j] = _b3(t)
            d[j] = _b2(t + 0.5) - _b2(t - 0.5)
        else:
            w[j] = _b5(t)
            d[j] = _b4(t + 0.5) - _b4(t - 0.5)


@njit(nogil=True, cache=True)
def _evaluate(coeffs, xs, ys, degree, compat, out_v, out_gx, out_gy):
    """Value and exact gradient (d/dx, d/dy) of the spline at every point (serial; one fixed summation order)."""
    h, w = coeffs.shape
    m = degree + 1
    half = degree // 2
    wx = np.empty(m)
    dx = np.empty(m)
    wy = np.empty(m)
    dy = np.empty(m)
    for p in range(xs.size):
        x = xs[p]
        y = ys[p]
        if not (math.isfinite(x) and math.isfinite(y)):
            out_v[p] = np.nan
            out_gx[p] = np.nan
            out_gy[p] = np.nan
            continue
        sx = int(math.floor(x + 0.5 if compat else x)) - half
        sy = int(math.floor(y + 0.5 if compat else y)) - half
        _weights(x, sx, degree, wx, dx)
        _weights(y, sy, degree, wy, dy)
        v = 0.0
        gx = 0.0
        gy = 0.0
        for i in range(m):
            row = _mirror(sy + i, h)
            rv = 0.0
            rd = 0.0
            for j in range(m):
                c = coeffs[row, _mirror(sx + j, w)]
                rv += wx[j] * c
                rd += dx[j] * c
            v += wy[i] * rv
            gx += wy[i] * rd
            gy += dy[i] * rv
        out_v[p] = v
        out_gx[p] = gx
        out_gy[p] = gy


# ------------------------------------------------------------------ public helpers
_BASIS = {2: _b2, 3: _b3, 4: _b4, 5: _b5}


def basis(t, degree: int) -> np.ndarray:
    """The centred B-spline beta^n(t) for n = 2-5 (vectorised)."""
    if degree not in _BASIS:
        raise ValueError(f"basis degree must be one of {tuple(_BASIS)}, got {degree!r}")
    f = _BASIS[degree]
    t = np.asarray(t, dtype=np.float64)
    return np.array([f(v) for v in t.ravel()], dtype=np.float64).reshape(t.shape)


def basis_derivative(t, degree: int) -> np.ndarray:
    """beta^n'(t) = beta^(n-1)(t + 1/2) - beta^(n-1)(t - 1/2), n = 3-5."""
    if degree not in (3, 4, 5):
        raise ValueError(f"derivative degree must be 3, 4 or 5, got {degree!r}")
    t = np.asarray(t, dtype=np.float64)
    return basis(t + 0.5, degree - 1) - basis(t - 0.5, degree - 1)


def tap_start(x: float, degree: int, tap_rule: str = "correct") -> int:
    """First of the n + 1 taps: floor(x) - floor(n/2) ("correct") or floor(x + 0.5) - floor(n/2) ("compat")."""
    _check(degree, tap_rule)
    return int(math.floor(x + 0.5 if tap_rule == "compat" else x)) - degree // 2


def spline_coefficients(image, degree: int) -> np.ndarray:
    """B-spline coefficients of an image: scipy.ndimage.spline_filter, mode "mirror", float64 (KR-030 (b))."""
    _check(degree, "correct")
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2 or img.size == 0:
        raise ValueError(f"a B-spline image must be a non-empty 2-D array, got shape {img.shape}")
    if not np.all(np.isfinite(img)):
        raise ValueError("a B-spline image must be finite (NaN or inf found)")
    return ndimage.spline_filter(img, order=degree, mode="mirror", output=np.float64)


@dataclass(frozen=True, eq=False)
class BSplineImage:
    """Prefiltered image (coefficients computed once per image, ARCH 3) with value and gradient evaluation."""

    coeffs: np.ndarray
    degree: int = 5
    tap_rule: str = "correct"

    def __post_init__(self) -> None:
        _check(self.degree, self.tap_rule)
        c = np.ascontiguousarray(self.coeffs, dtype=np.float64)
        if c.ndim != 2 or c.size == 0:
            raise ValueError(f"coefficients must be a non-empty 2-D array, got shape {c.shape}")
        if c.flags.writeable:                  # never share a writeable buffer with the caller
            c = c.copy()
            c.setflags(write=False)
        object.__setattr__(self, "coeffs", c)

    @classmethod
    def from_image(cls, image, degree: int = 5, tap_rule: str = "correct") -> BSplineImage:
        _check(degree, tap_rule)
        c = spline_coefficients(image, degree)
        c.setflags(write=False)                # fresh array: frozen here, not copied again
        return cls(c, degree, tap_rule)

    @classmethod
    def from_settings(cls, image, interpolant: Interpolant) -> BSplineImage:
        """Degree and tap rule from GPG row A4 (`AnalysisSettings.interpolant`)."""
        return cls.from_image(image, interpolant.degree, interpolant.tap_rule)

    @property
    def shape(self) -> tuple[int, int]:
        return self.coeffs.shape

    def values_and_gradients(self, x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """f, df/dx and df/dy at the points (x, y) (broadcast); exact derivatives of the spline model."""
        bx, by = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        shape = bx.shape
        xs, ys = np.ascontiguousarray(bx.ravel()), np.ascontiguousarray(by.ravel())
        v, gx, gy = np.empty(xs.size), np.empty(xs.size), np.empty(xs.size)
        if self.tap_rule == "compat":          # track X: A1 C34's weights (lead ruling 58 1.25 (b))
            from kdic.image.compat_taps import evaluate  # noqa: PLC0415  (compat_taps imports this module)
            evaluate(self.coeffs, xs, ys, self.degree, v, gx, gy)
        else:
            _evaluate(self.coeffs, xs, ys, self.degree, False, v, gx, gy)
        return v.reshape(shape), gx.reshape(shape), gy.reshape(shape)

    def values(self, x, y) -> np.ndarray:
        return self.values_and_gradients(x, y)[0]
