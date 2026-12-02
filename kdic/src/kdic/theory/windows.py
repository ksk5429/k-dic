"""Subset weighting windows of the equivalent-kernel theory (KR-208 window set; NSF section 2 C1; ARCH 3).

Provenance: written clean-room by the plan S5 track A builder from the least-squares definition of the subset
fit (R22 Eq. 6 and Appendix, R22:1068-1119) and the window list of plan S5 / KR-208. The parameter conventions
(disc and Epanechnikov radius S / 2, Gaussian sigma_w = S / 4 truncated to the S x S square) were chosen so that
the L_fit table of validation/METRIC_DEFINITIONS.md v2 F1 item 2 is reproduced. No oracle or third-party code.

Coordinates: integer offsets from the subset centre, eta (rows, y down) and xi (columns, x right), each in
-m..m with m = (size - 1) // 2. Arrays are (size, size) with row index = eta, column index = xi.
The kernels do not depend on the window's overall scale, so the windows are not normalised.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

WINDOWS = ("square", "disc", "gaussian", "epanechnikov")
_PARAMS = {"square": (), "disc": ("radius",), "gaussian": ("sigma",), "epanechnikov": ("radius",)}


def check_size(size) -> int:
    """An odd subset size of at least 3 px (KR-026)."""
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise ValueError(f"the subset size must be an odd integer >= 3 px, got {size!r}")
    if size < 3 or size % 2 == 0:
        raise ValueError(f"the subset size must be an odd integer >= 3 px, got {size}")
    return int(size)


def offsets(size: int) -> tuple[np.ndarray, np.ndarray]:
    """(eta, xi) offset arrays in px, each (size, size); eta varies down the rows, xi along the columns."""
    m = check_size(size) // 2
    c = np.arange(-m, m + 1, dtype=float)
    eta, xi = np.meshgrid(c, c, indexing="ij")
    return eta, xi


def resolve_params(window: str, size: int, **params) -> dict:
    """The window's parameters with their defaults filled in (px)."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}; choose one of {WINDOWS}")
    size = check_size(size)
    allowed = _PARAMS[window]
    extra = sorted(set(params) - set(allowed))
    if extra:
        raise ValueError(f"window {window!r} takes the parameter(s) {allowed or 'none'}, not {extra}")
    defaults = {"radius": size / 2, "sigma": size / 4}
    out = {}
    for name in allowed:
        value = float(params.get(name, defaults[name]))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"window parameter {name} must be a positive number of px, got {params.get(name)!r}")
        out[name] = value
    return out


@lru_cache(maxsize=512)
def _weights(size: int, window: str, items: tuple) -> np.ndarray:
    p = dict(items)
    eta, xi = offsets(size)
    r2 = xi * xi + eta * eta
    if window == "square":
        w = np.ones_like(r2)
    elif window == "disc":
        w = (r2 <= p["radius"] * p["radius"]).astype(float)
    elif window == "gaussian":
        w = np.exp(-r2 / (2.0 * p["sigma"] * p["sigma"]))
    else:  # epanechnikov
        w = np.clip(1.0 - r2 / (p["radius"] * p["radius"]), 0.0, None)
    w.setflags(write=False)
    return w


def window_weights(size: int, window: str = "square", **params) -> np.ndarray:
    """Read-only (size, size) weights w(eta, xi) >= 0: uniform square, uniform disc (pixel centres with
    r <= radius), Gaussian exp(-r^2 / (2 sigma^2)) on the square, Epanechnikov max(0, 1 - r^2 / radius^2)."""
    resolved = resolve_params(window, size, **params)
    return _weights(check_size(size), window, tuple(sorted(resolved.items())))


def describe(window: str, size: int, **params) -> str:
    """Plain-words name of a window, for GPG row A6 and the advisor report."""
    p = resolve_params(window, size, **params)
    if window == "square":
        return f"uniform square {size} x {size} px"
    if window == "disc":
        return f"uniform disc, radius {p['radius']:g} px (pixel centres inside)"
    if window == "gaussian":
        return f"Gaussian, sigma_w = {p['sigma']:g} px, truncated to the {size} x {size} px square"
    return f"Epanechnikov disc, 1 - r^2 / R^2 with R = {p['radius']:g} px"
