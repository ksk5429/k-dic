"""Equivalent kernels of linear subset formulations, strain operators and the noise covariance K*K.

Provenance: written clean-room by the plan S5 track A builder from the primary equations; no oracle or
third-party code was opened (step log plans/logs/S5.md, clean-room declaration).
- R22 Eq. 6 and Appendix (R22:1068-1119): at convergence, with an infinitely resolved texture, the subset
  returns the least-squares projection of the true field on its shape functions (the Savitzky-Golay filter).
- NSF section 2 C1: the centre value is the linear filter K0 = e0^T (Phi^T W Phi)^-1 Phi^T W, the subset
  gradient K_y = e_y^T (Phi^T W Phi)^-1 Phi^T W; a linear post-filter F gives K * F; under white per-pixel
  displacement-equivalent noise sigma_d the measured noise is sigma_d ||K||_2.
- NSF section 6 items 1 and 4: scaled coordinates (xi / R, R = (h - 1) / 2 + 0.5); the spatial noise
  covariance of a dense map is the kernel autocorrelation K*K.
- KR-070 / GPG2 App. C (C.1 WG, C.6 CD, C.3 PLS) and KR-074 (strain transfer = displacement gain x derivative
  gain), with the window of a PLS fit counted in data points (GPG2 Eqn 7.3).

Kernels are (n, n) arrays, row index = eta (y offset, down), column index = xi (x offset, right), so that the
filtered value at a point p is sum_{eta, xi} K[eta, xi] f(p_y + eta, p_x + xi). Value kernels are dimensionless;
gradient and strain kernels are in px^-1. Returned arrays are cached and read-only.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.signal import convolve2d, correlate2d

from kdic.theory.windows import check_size, resolve_params, window_weights

ORDERS = (1, 2, 3, 4, 5, 6)            # 1-4: solver families (affine, quadratic, cubic, quartic); 5-6: analysis
QUANTITIES = ("value", "dy", "dx")     # centre value; centre d/dy (K_y); centre d/dx (K_x)
STRAIN_METHODS = ("WG", "CD", "PLS1", "PLS3")
RANK_RTOL = 1e-10                      # |R_ii| / max |R_jj| below this: the weighted fit is rank-deficient


def _check_order(order) -> int:
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or int(order) not in ORDERS:
        raise ValueError(f"the basis order must be an integer in {ORDERS}, got {order!r}")
    return int(order)


def monomial_exponents(order: int) -> tuple[tuple[int, int], ...]:
    """(a, b) exponents of xi^a eta^b with a + b <= order, by total degree, then decreasing a."""
    order = _check_order(order)
    return tuple((a, d - a) for d in range(order + 1) for a in range(d, -1, -1))


def basis_size(order: int) -> int:
    """Number of unknowns per displacement component: (order + 1)(order + 2) / 2."""
    order = _check_order(order)
    return (order + 1) * (order + 2) // 2


@lru_cache(maxsize=1024)
def _kernel(size: int, order: int, window: str, quantity: str, items: tuple) -> np.ndarray:
    w = window_weights(size, window, **dict(items)).ravel()
    keep = w > 0
    m = size // 2
    scale = m + 0.5                                       # NSF section 6 item 1
    c = np.arange(-m, m + 1, dtype=float) / scale
    eta, xi = np.meshgrid(c, c, indexing="ij")
    t, s = xi.ravel()[keep], eta.ravel()[keep]
    exps = monomial_exponents(order)
    if keep.sum() < len(exps):
        raise ValueError(f"rank-deficient fit: {len(exps)} unknowns on {int(keep.sum())} weighted pixels "
                         f"(size {size}, order {order}, window {window})")
    sw = np.sqrt(w[keep])
    design = np.stack([t ** a * s ** b for a, b in exps], axis=1) * sw[:, None]
    q, r = np.linalg.qr(design)
    diag = np.abs(np.diag(r))
    if diag.min() <= RANK_RTOL * diag.max():
        raise ValueError(f"rank-deficient fit (size {size}, order {order}, window {window})")
    target = {"value": (0, 0), "dy": (0, 1), "dx": (1, 0)}[quantity]
    e = np.zeros(len(exps))
    e[exps.index(target)] = 1.0
    row = (q @ solve_triangular(r, e, trans="T")) * sw    # e^T (A^T W A)^-1 A^T W, A in scaled coordinates
    if quantity != "value":
        row = row / scale                                 # d/d(eta / R) -> d/d(eta) in px^-1
    out = np.zeros(size * size)
    out[keep] = row
    out = out.reshape(size, size)
    out.setflags(write=False)
    return out


def kernel(size: int, order: int, window: str = "square", quantity: str = "value", **window_params) -> np.ndarray:
    """Equivalent kernel of the least-squares fit of a total-degree polynomial of `order` over the window:
    K0 (quantity "value"), K_y ("dy", px^-1) or K_x ("dx", px^-1). Read-only (size, size) array."""
    size, order = check_size(size), _check_order(order)
    if quantity not in QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; choose one of {QUANTITIES}")
    params = resolve_params(window, size, **window_params)
    return _kernel(size, order, window, quantity, tuple(sorted(params.items())))


def kernel_norm2(size: int, order: int, window: str = "square", quantity: str = "value", **window_params) -> float:
    """||K||_2: the noise gain of the kernel under white per-pixel noise (NSF section 2 C1)."""
    return float(np.linalg.norm(kernel(size, order, window, quantity, **window_params)))


def _int_at_least(name: str, value, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")
    return int(value)


def _dilate(nodes: np.ndarray, step: int) -> np.ndarray:
    """Place the node weights of a (2R + 1)^2 window on the pixel grid at spacing `step` px."""
    n = nodes.shape[0]
    out = np.zeros(((n - 1) * step + 1,) * 2)
    out[::step, ::step] = nodes
    return out


def strain_kernel(size: int, order: int, method: str = "WG", step: int | None = None,
                  half_width: int | None = None, window: str = "square", node_window: str = "square",
                  **window_params) -> np.ndarray:
    """Effective kernel (px^-1) of the strain dv/dy at a point, on the dense map of subset values at `step`:
    - WG (GPG2 C.1): the subset's own gradient K_y; no step, no half-width;
    - CD (C.6): (v(y + s) - v(y - s)) / (2 s) of the subset values, support size + 2 s;
    - PLS1, PLS3 (C.3): the centre slope of a total-degree polynomial of order 1 or 3 fitted over the
      (2R + 1)^2 nodes at spacing s (node_window "square" or "disc"), support 2 R s + size, the GPG2
      Eqn 7.3 VSG with L_window = 2R + 1.
    `window` and `window_params` weight the subset; the result is cached and read-only."""
    size, order = check_size(size), _check_order(order)
    if method not in STRAIN_METHODS:
        raise ValueError(f"unknown strain method {method!r}; choose one of {STRAIN_METHODS}")
    params = tuple(sorted(resolve_params(window, size, **window_params).items()))
    if method == "WG":
        if step is not None or half_width is not None:
            raise ValueError("WG uses the subset's own gradient: it takes no step and no half-width")
        return _kernel(size, order, window, "dy", params)
    step = _int_at_least("the strain step", step, 1)
    if method == "CD":
        if half_width is not None:
            raise ValueError("CD takes no half-width (its window is 3 data points, GPG2:6276)")
        return _strain(size, order, window, params, "CD", step, 1, "square")
    half_width = _int_at_least("the PLS half-width R", half_width, 1)
    resolve_params(node_window, 2 * half_width + 1)
    return _strain(size, order, window, params, method, step, half_width, node_window)


@lru_cache(maxsize=256)
def _strain(size, order, window, params, method, step, half_width, node_window) -> np.ndarray:
    if method == "CD":
        nodes = np.zeros((3, 3))
        nodes[2, 1], nodes[0, 1] = 0.5, -0.5              # d/d(node index), per node spacing
    else:
        pls_order = 1 if method == "PLS1" else 3
        nodes = _kernel(2 * half_width + 1, pls_order, node_window, "dy",
                        tuple(sorted(resolve_params(node_window, 2 * half_width + 1).items())))
    k0 = _kernel(size, order, window, "value", params)
    out = convolve2d(_dilate(np.asarray(nodes) / step, step), k0, mode="full")
    out.setflags(write=False)
    return out


def kernel_autocorrelation(k: np.ndarray) -> np.ndarray:
    """(K*K)(d) = sum_x K(x) K(x + d), shape (2n - 1, 2n - 1), centre = ||K||_2^2 (NSF section 6 item 4)."""
    k = np.asarray(k, dtype=float)
    return correlate2d(k, k, mode="full")


def noise_covariance(k: np.ndarray, sigma_d: float = 1.0, pixel_autocorrelation: np.ndarray | None = None
                     ) -> np.ndarray:
    """Covariance of the filtered field between points d apart: sigma_d^2 (K*K)(d) for white pixel noise,
    or sigma_d^2 ((K*K) conv rho)(d) for pixel noise with autocorrelation rho (odd square, rho[centre] = 1;
    the correlated model of ARCH 6.4 item 1). sigma_d is the per-pixel displacement-equivalent noise (px)."""
    sigma_d = float(sigma_d)
    if not np.isfinite(sigma_d) or sigma_d < 0:
        raise ValueError(f"sigma_d must be >= 0 px, got {sigma_d!r}")
    kk = kernel_autocorrelation(k)
    if pixel_autocorrelation is None:
        return sigma_d ** 2 * kk
    rho = np.asarray(pixel_autocorrelation, dtype=float)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or rho.shape[0] % 2 == 0:
        raise ValueError(f"the pixel autocorrelation must be an odd square array, got shape {rho.shape}")
    c = rho.shape[0] // 2
    if rho[c, c] != 1.0:
        raise ValueError("the pixel autocorrelation must be 1 at zero lag")
    return sigma_d ** 2 * convolve2d(kk, rho, mode="full")
