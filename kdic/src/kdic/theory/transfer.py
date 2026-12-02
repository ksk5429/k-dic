"""Transfer functions, the theoretical l10%, the Star theory cut and the F1 12th-order l10% with L_fit.

Provenance: written clean-room by the plan S5 track A builder; no oracle or third-party code was opened.
- Transfer: the response of a kernel to a sampled sinusoid at its crest, normalised as the R22 line cut
  (R22:555-574, the ratio measured / truth at a constant-amplitude row); for gradient and strain kernels the
  ratio to the true derivative at the centre (KR-074).
- Diagonal convention (wave along n = (1, 1) / sqrt 2): a "dy" kernel's response is divided by the wave's true
  d/dy at the centre, w / sqrt 2. Every kdic operator (isotropic windows, the total-degree basis, CD steps along
  the y axis, square or disc PLS node grids) is symmetric under x <-> y, so this equals n.grad of the axis
  operators normalised by the strain amplitude along n: theory_bf's convention (ORACLE_API_CARD v2 section 7.2).
  CD differences along the axis, never along n, so the diagonal CD gain carries sin(w s / sqrt 2) /
  (w s / sqrt 2), not sin(w s) / (w s) (card C19; kdic/tests/test_theory_diagonal.py).
- l10%: "the spatial period 10 %" (R22:626-664), here the period above which the response stays >= 0.9
  (validation/METRIC_DEFINITIONS.md v2 F2 item 1 (a)).
- Star fields: R22 Eq. 1 and footnote 1 (period law) and DATASETS.md C27-C28 (u = 0, v = 0.5 cos(2 pi (y - 250)
  / lambda(x)) for the displacement Stars, v = 0.05 lambda / (2 pi) sin(...) for the strain Stars).
- Fit: METRIC_DEFINITIONS.md v2 F1 items 1-6 (common columns x in [44, W - 46], domain periods >= L_fit =
  min(L, 0.80 l10%(a)), 12th-order least squares, first upward crossing of 0.90, upper- and lower-bound rules)
  and F0 (the constants).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq
from scipy.signal import oaconvolve

from kdic.theory.kernels import kernel

DIRECTIONS = ("axis", "diagonal")
TRANSFER_QUANTITIES = ("value", "dy")
L10_THRESHOLD = 0.9          # MD F1 item 3: 10 % attenuation
L10_ORDER = 12               # MD F1 item 2 / F0
L10_FIT_RHO = 0.80           # MD F1 item 2 / F0; step_tolerances.json S5.l10_fit_rho
COVERAGE_MIN = 0.95          # MD F1 item 5 / F0
COVERAGE_SPAN = 2.0          # MD F1 item 5: columns with periods <= 2 x l10%
PERIOD_MAX = 2000.0          # longest period of the exact-theory search, px
STAR_CENTRE_ROW = 250.0
STAR_COLUMN_MARGINS = (44, 46)
STAR_AMPLITUDE = {"disp": 0.5, "strain": 0.05}
_SCAN_POINTS = 20001         # samples of the fitted polynomial when scanning for the crossing


def _check_kernel(k) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 == 0:
        raise ValueError(f"a kernel is an odd square array, got shape {k.shape}")
    return k


def _profile(k: np.ndarray, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """Sum the kernel along lines of constant phase: (weights, coordinate along the wave in px)."""
    n = k.shape[0]
    m = n // 2
    if direction == "axis":
        return k.sum(axis=1), np.arange(-m, m + 1, dtype=float)
    if direction == "diagonal":
        flipped = k[::-1, :]                      # diagonal o of the flipped kernel holds eta + xi = o
        offsets = np.arange(-(n - 1), n)
        weights = np.array([np.diagonal(flipped, offset=int(o)).sum() for o in offsets])
        return weights, offsets.astype(float) / np.sqrt(2.0)
    raise ValueError(f"unknown direction {direction!r}; choose one of {DIRECTIONS}")


def kernel_transfer(k, period, quantity: str = "value", direction: str = "axis") -> np.ndarray:
    """Response of kernel k to a unit sinusoid of the given period(s) (px), along y ("axis") or along the
    (1, 1) diagonal: sum K cos(2 pi s / lambda) for a value kernel, and sum K sin(2 pi s / lambda) divided by
    the true centre derivative d/dy for a gradient or strain kernel ("dy"), s the coordinate along the wave.
    On the diagonal that derivative is w / sqrt 2 (w = 2 pi / lambda); for the x <-> y symmetric kdic operators
    the result equals n.grad normalised by the strain amplitude along n (module docstring; card v2 7.2, C19)."""
    k = _check_kernel(k)
    if quantity not in TRANSFER_QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; choose one of {TRANSFER_QUANTITIES}")
    period = np.atleast_1d(np.asarray(period, dtype=float))
    if not np.all(np.isfinite(period)) or np.any(period <= 0):
        raise ValueError("periods must be finite and > 0 px")
    weights, s = _profile(k, direction)
    omega = 2.0 * np.pi / period
    phase = np.outer(omega, s)
    if quantity == "value":
        return np.cos(phase) @ weights
    dy_per_unit = 1.0 if direction == "axis" else 1.0 / np.sqrt(2.0)
    return (np.sin(phase) @ weights) / (omega * dy_per_unit)


def transfer(period, size: int, order: int, window: str = "square", quantity: str = "value",
             direction: str = "axis", **window_params) -> np.ndarray:
    """kernel_transfer of the equivalent kernel of (size, order, window, quantity)."""
    return kernel_transfer(kernel(size, order, window, quantity, **window_params), period, quantity, direction)


def kernel_l10(k, quantity: str = "value", direction: str = "axis", threshold: float = L10_THRESHOLD,
               period_max: float = PERIOD_MAX) -> float:
    """Exact theoretical l10% (px): the period above which the response stays >= threshold (MD F2 (a)),
    refined by bisection; NaN when the response is below the threshold at period_max or never below it."""
    k = _check_kernel(k)
    n_f = max(4096, 64 * k.shape[0])
    f = np.linspace(1.0 / period_max, 0.5, n_f)
    resp = kernel_transfer(k, 1.0 / f, quantity, direction)
    if resp[0] < threshold:
        return math.nan
    below = np.nonzero(resp < threshold)[0]
    if below.size == 0:
        return math.nan
    i = int(below[0])

    def gap(lam: float) -> float:
        return float(kernel_transfer(k, lam, quantity, direction)[0]) - threshold

    return float(brentq(gap, 1.0 / f[i], 1.0 / f[i - 1], xtol=1e-12, rtol=4 * np.finfo(float).eps))


def theoretical_l10(size: int, order: int, window: str = "square", quantity: str = "value",
                    threshold: float = L10_THRESHOLD, direction: str = "axis", **window_params) -> float:
    """Exact theoretical l10% (px) of the equivalent kernel of (size, order, window, quantity)."""
    return kernel_l10(kernel(size, order, window, quantity, **window_params), quantity, direction, threshold)


# --- the Star fields and the noise-free theory cut ----------------------------------------------------------

def star_period(x, width: int):
    """Star period lambda (px) at 0-based column x: Stars 1-4 (width 2000) 10 + 140 (x + 1) / 2000, Stars 5-6
    (width 4000) 10 + 290 x / 4000 (R22 footnote 1 and Eq. 1; DATASETS.md C27, x1 = x + 1)."""
    x = np.asarray(x, dtype=float)
    if width == 2000:
        return 10.0 + 140.0 * (x + 1.0) / 2000.0
    if width == 4000:
        return 10.0 + 290.0 * x / 4000.0
    raise ValueError(f"Star images are 2000 or 4000 px wide, got {width!r}")


def star_field(x, y, width: int, kind: str):
    """v (px) of the Star at reference pixel (x, y) (DATASETS.md C28): "disp" 0.5 cos(2 pi (y - 250) / lambda),
    "strain" 0.05 lambda / (2 pi) sin(2 pi (y - 250) / lambda), so dv/dy = 0.05 on row 250; u = 0."""
    if kind not in STAR_AMPLITUDE:
        raise ValueError(f"unknown Star kind {kind!r}; choose 'disp' or 'strain'")
    lam = star_period(x, width)
    phase = 2.0 * np.pi * (np.asarray(y, dtype=float) - STAR_CENTRE_ROW) / lam
    if kind == "disp":
        return STAR_AMPLITUDE["disp"] * np.cos(phase)
    return STAR_AMPLITUDE["strain"] * lam / (2.0 * np.pi) * np.sin(phase)


def star_columns(width: int) -> np.ndarray:
    """The common scoring columns x in [44, W - 46] (MD F1 item 1)."""
    star_period(0, width)
    lo, hi = STAR_COLUMN_MARGINS
    return np.arange(lo, width - hi + 1)


def star_theory_cut(k, width: int = 4000, quantity: str = "value") -> tuple[np.ndarray, np.ndarray]:
    """Noise-free expected cut on row 250 by the 2-D projection of the Star field over each kernel footprint
    (the period varies inside it): (x, ratio) with ratio = filtered value / centre-row truth, NaN where the
    footprint leaves the image. A value kernel reads the displacement Star, a "dy" kernel the strain Star."""
    k = _check_kernel(k)
    if quantity not in TRANSFER_QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; choose one of {TRANSFER_QUANTITIES}")
    n = k.shape[0]
    if n > width:
        raise ValueError(f"a {n}-px kernel does not fit a {width}-px Star")
    m = n // 2
    kind = "disp" if quantity == "value" else "strain"
    x = np.arange(width, dtype=float)
    rows = STAR_CENTRE_ROW + np.arange(-m, m + 1, dtype=float)
    field_strip = star_field(x[None, :], rows[:, None], width, kind)
    filtered = oaconvolve(field_strip, k[::-1, ::-1], mode="valid")[0]     # correlation with K
    ratio = np.full(width, np.nan)
    ratio[m:width - m] = filtered / STAR_AMPLITUDE[kind]
    return x, ratio


# --- MD F1: the 12th-order l10% with the fit domain L_fit -------------------------------------------------

@dataclass(frozen=True)
class L10Fit:
    """One F1 evaluation. status "value" (value set), "bound" (bound_kind "upper": l10% <= bound; "lower":
    l10% >= bound) or "none"; l_fit the rule's domain start, domain_start the start actually used."""

    value: float
    status: str
    bound_kind: str | None
    bound: float | None
    l_fit: float
    domain_start: float
    coverage: float
    n_points: int
    notes: tuple[str, ...] = field(default=())


def fit_domain_start(length: float, l10_exact: float, rho: float | None = L10_FIT_RHO) -> float:
    """L_fit = min(L, rho x l10%(a)) (MD F1 item 2); L when the exact theory is unknown or rho is None."""
    if rho is None or not math.isfinite(l10_exact):
        return length
    return min(length, rho * l10_exact)


def _none(l_fit, start, n, note) -> L10Fit:
    return L10Fit(math.nan, "none", None, None, l_fit, start, math.nan, n, (note,))


def l10_polyfit(period, ratio, length: float, l10_exact: float = math.nan, rho: float | None = L10_FIT_RHO,
                order: int = L10_ORDER, threshold: float = L10_THRESHOLD) -> L10Fit:
    """MD F1 items 2-5 on one cut (period, ratio), both per scoring column: the 12th-order least-squares fit
    over the finite periods >= L_fit, the first upward crossing of the threshold from the short-period side,
    the upper bound when the fit starts at or above it, and the coverage lower bound."""
    period = np.asarray(period, dtype=float)
    ratio = np.asarray(ratio, dtype=float)
    if period.shape != ratio.shape or period.ndim != 1:
        raise ValueError("period and ratio must be 1-D arrays of one length")
    l_fit = fit_domain_start(float(length), float(l10_exact), rho)
    ok = np.isfinite(ratio) & np.isfinite(period) & (period >= l_fit)
    p, r = period[ok], ratio[ok]
    if p.size <= order + 1:
        return _none(l_fit, math.nan, int(p.size), f"too few points ({p.size}) for an order-{order} fit")
    start = float(p.min())
    poly = Polynomial.fit(p, r, order)
    if poly(start) >= threshold:
        return L10Fit(math.nan, "bound", "upper", start, l_fit, start, math.nan, int(p.size),
                      ("the fit starts at or above the threshold (MD F1 item 4)",))
    grid = np.linspace(start, float(p.max()), _SCAN_POINTS)
    above = np.nonzero(poly(grid) >= threshold)[0]
    if above.size == 0:
        return _none(l_fit, start, int(p.size), "no upward crossing of the threshold")
    j = int(above[0])
    value = float(brentq(lambda t: poly(t) - threshold, grid[j - 1], grid[j], xtol=1e-12))
    span = np.isfinite(period) & (period <= COVERAGE_SPAN * value)
    coverage = float(np.isfinite(ratio[span]).mean()) if span.any() else math.nan
    if not coverage >= COVERAGE_MIN:
        shortest = float(period[np.isfinite(ratio) & np.isfinite(period)].min())
        return L10Fit(math.nan, "bound", "lower", shortest, l_fit, start, coverage, int(p.size),
                      (f"coverage {coverage:.3f} below {COVERAGE_MIN} (MD F1 item 5)",))
    return L10Fit(value, "value", None, None, l_fit, start, coverage, int(p.size))


def theory_cut_l10(k, length: float, quantity: str = "value", width: int = 4000,
                   rho: float | None = L10_FIT_RHO) -> L10Fit:
    """The F1 12th-order l10% of the noise-free Star theory cut of kernel k (MD F2 (b)) on the common
    columns, with L_fit from the kernel's own exact l10% (rho None keeps the domain at L, R22's domain)."""
    x, ratio = star_theory_cut(k, width, quantity)
    cols = star_columns(width)
    exact = kernel_l10(k, quantity)
    return l10_polyfit(star_period(x[cols], width), ratio[cols], length, exact, rho)
