"""Subset shape-function families affine-6 and quadratic-12 (ARCH 3 `core/basis.py`; KR-020-023; ARCH 6 rows 3-6).

Provenance: written from the definitions in KR-021, KR-022 (Taylor's 1/2 convention) and KR-023 (scaled edge
increment), the inverse-compositional update W(p) <- W(p) o W(dp)^-1 of Baker and Matthews (2004) and Pan, Li and
Tong (2013) (A4 C7, specification level), and the idea of a lifted matrix representation for the 12-parameter
warp (Gao et al. 2015, A4 C10); the lifting below is derived here from polynomial composition, not copied. No
OpteCAL or other third-party code.

Conventions. Offsets dx, dy (px) from the subset centre; scaled coordinates xi = dx / s, eta = dy / s, with
s = (S - 1)/2 in the solver. A family of degree d uses every monomial xi^a eta^b with a + b <= d, ordered by
degree, then by falling power of xi: index(a, b) = (a + b)(a + b + 1)/2 + b. Parameter vector (u block, then v
block): affine-6 (u, u_x, u_y, v, v_x, v_y); quadratic-12 (u, u_x, u_y, u_xx, u_xy, u_yy, v, ...). True derivatives
p carry the Taylor factor 1/(a! b!): u(dx, dy) = u + u_x dx + u_y dy + 1/2 u_xx dx^2 + u_xy dx dy + 1/2 u_yy dy^2.
Scaled parameters q = p s^(a + b) are in px, u = sum_m q_m phi_m(xi, eta) with phi_m = xi^a eta^b / (a! b!), and
sqrt(sum dq^2) is the KR-023 edge increment (h for first, h^2 for second derivatives).

Composition. The warp maps (xi, eta) to X = xi + u/s, Y = eta + v/s; its lift L(q) has row (a, b) = coefficients
of trunc_d(X^a Y^b). As W(q1) has degree d, the X, Y rows of L(q1) L(q2) are exactly trunc_d(W(q1) o W(q2))
(`compose`). The IC-GN update is the X, Y rows of L(q) L(dq)^-1 (`compose_inverse`); invert(q) = compose_inverse(0,
q). Exact for every degree: compose(compose_inverse(q, dq), dq) = q, compose(invert(q), q) = 0, compose_inverse(q,
q) = 0, identity element, round trip. Affine-6 is a group. For d >= 2 truncated composition is not associative once
the inner warp translates, so compose(q, invert(q)) = 0 does not hold there.

Every `nb_*` kernel is serial, `nogil=True`, allocation-free (per-chunk scratch from the caller: mat (n_mono, n_mono),
rows (2, n_mono), piv int64 (n_mono,)) and takes the descriptor arrays `Basis.kernel_args` (ARCH 6.3 rules 4, 9).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from kdic.core.linalg import cholesky_factor, cholesky_solve, lu_factor, lu_solve

FAMILY_DEGREE = {"affine6": 1, "quadratic12": 2}
_LATER = {"cubic20": "S11", "quartic30": "S11 (selectable only after its gate, ARCH 8)"}


# ------------------------------------------------------------------ kernels (runtime descriptors)
@njit(nogil=True, cache=True)
def _phi(a, b, coef, xi, eta):
    v = coef
    for _ in range(a):
        v *= xi
    for _ in range(b):
        v *= eta
    return v


@njit(nogil=True, cache=True)
def nb_shape_values(ex, ey, coef, xi, eta, out):
    """out[m] = phi_m(xi, eta) = coef[m] xi^ex[m] eta^ey[m] (one fixed product order)."""
    for m in range(coef.size):
        out[m] = _phi(ex[m], ey[m], coef[m], xi, eta)


@njit(nogil=True, cache=True)
def nb_shape_table(ex, ey, coef, xi, eta, out):
    """out[k, m] = phi_m(xi[k], eta[k]) for 1-D xi, eta."""
    for k in range(xi.size):
        nb_shape_values(ex, ey, coef, xi[k], eta[k], out[k])


@njit(nogil=True, cache=True)
def nb_displacement(ex, ey, coef, q, xi, eta, u, v):
    """u[k], v[k] = displacement (px) of scaled parameters q at (xi[k], eta[k])."""
    n = coef.size
    for k in range(xi.size):
        su = 0.0
        sv = 0.0
        for m in range(n):
            phi = _phi(ex[m], ey[m], coef[m], xi[k], eta[k])
            su += q[m] * phi
            sv += q[n + m] * phi
        u[k] = su
        v[k] = sv


@njit(nogil=True, cache=True)
def nb_increment_norm(dq):
    """sqrt(sum dq_i^2) in index order: the KR-023 scaled edge increment (px)."""
    s = 0.0
    for i in range(dq.size):
        s += dq[i] * dq[i]
    return math.sqrt(s)


@njit(nogil=True, cache=True)
def nb_map_rows(coef, q, scale, rows):
    """rows[0], rows[1] = monomial coefficients of X = xi + u/s and Y = eta + v/s."""
    n = coef.size
    for m in range(n):
        rows[0, m] = q[m] * coef[m] / scale
        rows[1, m] = q[n + m] * coef[m] / scale
    rows[0, 1] += 1.0
    rows[1, 2] += 1.0


@njit(nogil=True, cache=True)
def nb_warp_matrix(ex, ey, coef, mult, q, scale, mat, rows):
    """mat = L(q): row alpha = coefficients of trunc_d(X^a Y^b); rows is left holding X and Y of q."""
    n = coef.size
    nb_map_rows(coef, q, scale, rows)
    for j in range(n):
        mat[0, j] = 0.0
    mat[0, 0] = 1.0
    for a in range(1, n):
        if ex[a] > 0:                                  # X^a Y^b = X^(a-1) Y^b * X
            d = ex[a] - 1 + ey[a]
            parent = d * (d + 1) // 2 + ey[a]
            f = 0
        else:                                          # Y^b = Y^(b-1) * Y
            d = ey[a] - 1
            parent = d * (d + 1) // 2 + ey[a] - 1
            f = 1
        for j in range(n):
            mat[a, j] = 0.0
        for i in range(n):
            pi = mat[parent, i]
            for j in range(n):
                k = mult[i, j]
                if k >= 0:
                    mat[a, k] += pi * rows[f, j]


@njit(nogil=True, cache=True)
def _row_to_params(coef, scale, comp, row, out):
    """Parameters of one map row (comp 0: X, 1: Y), identity removed, into out[comp block]."""
    n = coef.size
    for m in range(n):
        val = row[m]
        if m == 1 + comp:
            val -= 1.0
        out[comp * n + m] = val * scale / coef[m]


@njit(nogil=True, cache=True)
def nb_compose(ex, ey, coef, mult, q1, q2, scale, out, mat, rows):
    """out = trunc_d(W(q1) o W(q2)) (scaled parameters). out may be q1 or q2."""
    n = coef.size
    nb_warp_matrix(ex, ey, coef, mult, q2, scale, mat, rows)
    nb_map_rows(coef, q1, scale, rows)
    for comp in range(2):
        for b in range(n):
            s = 0.0
            for a in range(n):
                s += rows[comp, a] * mat[a, b]
            if b == 1 + comp:
                s -= 1.0
            out[comp * n + b] = s * scale / coef[b]


@njit(nogil=True, cache=True)
def _factor_lift_transposed(ex, ey, coef, mult, dq, scale, mat, rows, piv):
    """LU of L(dq)^T in mat (to solve x L(dq) = r for map rows r). False when the warp is singular."""
    n = coef.size
    nb_warp_matrix(ex, ey, coef, mult, dq, scale, mat, rows)
    for i in range(n):
        for j in range(i + 1, n):
            t = mat[i, j]
            mat[i, j] = mat[j, i]
            mat[j, i] = t
    return lu_factor(mat, mat, piv)


@njit(nogil=True, cache=True)
def _rows_times_inverse(coef, scale, mat, piv, rows, out):
    n = coef.size
    for comp in range(2):
        block = out[comp * n:(comp + 1) * n]
        lu_solve(mat, piv, rows[comp], block)
        _row_to_params(coef, scale, comp, block, out)


@njit(nogil=True, cache=True)
def nb_compose_inverse(ex, ey, coef, mult, q, dq, scale, out, mat, rows, piv):
    """IC-GN update: out = X, Y rows of L(q) L(dq)^-1 (W(q) o W(dq)^-1). Returns False (out untouched) when
    W(dq) is singular. out may be q or dq."""
    if not _factor_lift_transposed(ex, ey, coef, mult, dq, scale, mat, rows, piv):
        return False
    nb_map_rows(coef, q, scale, rows)
    _rows_times_inverse(coef, scale, mat, piv, rows, out)
    return True


@njit(nogil=True, cache=True)
def nb_invert(ex, ey, coef, mult, q, scale, out, mat, rows, piv):
    """out = X, Y rows of L(q)^-1 (left inverse: trunc_d(W(out) o W(q)) = identity). False when singular."""
    if not _factor_lift_transposed(ex, ey, coef, mult, q, scale, mat, rows, piv):
        return False
    for m in range(coef.size):
        rows[0, m] = 0.0
        rows[1, m] = 0.0
    rows[0, 1] = 1.0
    rows[1, 2] = 1.0
    _rows_times_inverse(coef, scale, mat, piv, rows, out)
    return True


@njit(nogil=True, cache=True)
def nb_normal_equations(ex, ey, coef, xi, eta, u, v, w, g, bu, bv, phi):
    """Lower triangle of g = sum w phi phi^T and bu = sum w phi u, bv = sum w phi v, in sample order."""
    n = coef.size
    for i in range(n):
        bu[i] = 0.0
        bv[i] = 0.0
        for j in range(n):
            g[i, j] = 0.0
    for k in range(xi.size):
        nb_shape_values(ex, ey, coef, xi[k], eta[k], phi)
        for i in range(n):
            wp = w[k] * phi[i]
            bu[i] += wp * u[k]
            bv[i] += wp * v[k]
            for j in range(i + 1):
                g[i, j] += wp * phi[j]


# ------------------------------------------------------------------ descriptors
def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class Basis:
    """Runtime descriptor of one shape-function family (complete polynomial of `degree` in u and in v)."""

    family: str
    degree: int
    mono_ex: np.ndarray        # int64 (n_mono,): power of xi
    mono_ey: np.ndarray        # int64 (n_mono,): power of eta
    mono_coef: np.ndarray      # float64 (n_mono,): Taylor factor 1/(a! b!)
    mult: np.ndarray           # int64 (n_mono, n_mono): index of the product monomial, -1 above the degree

    @property
    def n_mono(self) -> int:
        return int(self.mono_coef.size)

    @property
    def n_params(self) -> int:
        return 2 * self.n_mono

    @property
    def param_names(self) -> tuple[str, ...]:
        pairs = [(int(a), int(b)) for a, b in zip(self.mono_ex, self.mono_ey)]
        tails = ["" if a + b == 0 else "_" + "x" * a + "y" * b for a, b in pairs]
        return tuple(c + t for c in ("u", "v") for t in tails)

    @property
    def kernel_args(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(mono_ex, mono_ey, mono_coef, mult): the descriptor arguments of every nb_* kernel."""
        return self.mono_ex, self.mono_ey, self.mono_coef, self.mult

    @classmethod
    def from_settings(cls, shape_function) -> Basis:
        """The family of GPG row A8 (`AnalysisSettings.shape_function`)."""
        return get_basis(shape_function.family)

    # ---------------------------------------------------------------- conversions
    def _vector(self, x, name: str = "parameters") -> np.ndarray:
        a = np.array(x, dtype=np.float64)
        if a.shape != (self.n_params,):
            raise ValueError(f"{self.family} {name} must have shape ({self.n_params},), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{self.family} {name} must be finite")
        return a

    def _factors(self, scale) -> np.ndarray:
        s = float(scale)
        if not (math.isfinite(s) and s > 0):
            raise ValueError(f"the coordinate scale must be a positive number of px, got {scale!r}")
        out = []
        for a, b in zip(self.mono_ex, self.mono_ey):
            f = 1.0
            for _ in range(int(a + b)):
                f *= s
            out.append(f)
        return np.array(out * 2)

    def to_scaled(self, p, scale) -> np.ndarray:
        """q = p s^(a + b): true derivatives to scaled parameters (px)."""
        return self._vector(p) * self._factors(scale)

    def from_scaled(self, q, scale) -> np.ndarray:
        return self._vector(q) / self._factors(scale)

    # ---------------------------------------------------------------- evaluation and fit
    def shape_table(self, xi, eta) -> np.ndarray:
        """phi (N, n_mono) at the scaled coordinates (1-D, equal length)."""
        x, y = (np.ascontiguousarray(np.asarray(v, dtype=np.float64).ravel()) for v in (xi, eta))
        if x.shape != y.shape:
            raise ValueError("xi and eta must have the same length")
        out = np.empty((x.size, self.n_mono))
        nb_shape_table(self.mono_ex, self.mono_ey, self.mono_coef, x, y, out)
        return out

    def displacement(self, q, xi, eta) -> tuple[np.ndarray, np.ndarray]:
        """(u, v) in px of scaled parameters q at scaled coordinates (broadcast)."""
        q = self._vector(q)
        bx, by = np.broadcast_arrays(np.asarray(xi, dtype=np.float64), np.asarray(eta, dtype=np.float64))
        x, y = np.ascontiguousarray(bx.ravel()), np.ascontiguousarray(by.ravel())
        u, v = np.empty(x.size), np.empty(x.size)
        nb_displacement(self.mono_ex, self.mono_ey, self.mono_coef, q, x, y, u, v)
        return u.reshape(bx.shape), v.reshape(bx.shape)

    def fit(self, xi, eta, u, v, weights=None) -> np.ndarray:
        """Weighted least-squares scaled parameters of displacement samples (own Cholesky, no BLAS)."""
        arrays = [np.ascontiguousarray(np.asarray(a, dtype=np.float64).ravel()) for a in (xi, eta, u, v)]
        w = np.ones(arrays[0].size) if weights is None else np.ascontiguousarray(np.asarray(weights, float).ravel())
        if any(a.shape != arrays[0].shape for a in arrays + [w]) or not all(np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("fit samples must be finite 1-D arrays of one length")
        n = self.n_mono
        g, bu, bv, phi = np.empty((n, n)), np.empty(n), np.empty(n), np.empty(n)
        nb_normal_equations(self.mono_ex, self.mono_ey, self.mono_coef, *arrays, w, g, bu, bv, phi)
        if not cholesky_factor(g, g):
            raise ValueError(f"the samples do not determine the {self.family} parameters (singular normal matrix)")
        cholesky_solve(g, bu, bu)
        cholesky_solve(g, bv, bv)
        return np.concatenate([bu, bv])

    def increment_norm(self, dq) -> float:
        return float(nb_increment_norm(self._vector(dq, "increment")))

    # ---------------------------------------------------------------- composition (KR-020)
    def _scratch(self):
        n = self.n_mono
        return np.empty((n, n)), np.empty((2, n)), np.empty(n, np.int64), np.empty(self.n_params)

    def warp_matrix(self, q, scale) -> np.ndarray:
        mat, rows, _, _ = self._scratch()
        self._factors(scale)
        nb_warp_matrix(*self.kernel_args, self._vector(q), float(scale), mat, rows)
        return mat

    def params_from_matrix(self, mat, scale) -> np.ndarray:
        m = np.asarray(mat, dtype=np.float64)
        if m.shape != (self.n_mono, self.n_mono):
            raise ValueError(f"a {self.family} warp matrix is {self.n_mono} x {self.n_mono}, got {m.shape}")
        self._factors(scale)
        out = np.empty(self.n_params)
        for comp in range(2):
            _row_to_params(self.mono_coef, float(scale), comp, np.ascontiguousarray(m[1 + comp]), out)
        return out

    def compose(self, q1, q2, scale) -> np.ndarray:
        """trunc_d(W(q1) o W(q2))."""
        mat, rows, _, out = self._scratch()
        self._factors(scale)
        nb_compose(*self.kernel_args, self._vector(q1), self._vector(q2), float(scale), out, mat, rows)
        return out

    def compose_inverse(self, q, dq, scale) -> np.ndarray:
        """The IC-GN update W(q) o W(dq)^-1; ValueError when W(dq) is singular."""
        mat, rows, piv, out = self._scratch()
        self._factors(scale)
        if not nb_compose_inverse(*self.kernel_args, self._vector(q), self._vector(dq, "increment"),
                                  float(scale), out, mat, rows, piv):
            raise ValueError(f"singular {self.family} warp: the increment cannot be inverted")
        return out

    def invert(self, q, scale) -> np.ndarray:
        mat, rows, piv, out = self._scratch()
        self._factors(scale)
        if not nb_invert(*self.kernel_args, self._vector(q), float(scale), out, mat, rows, piv):
            raise ValueError(f"singular {self.family} warp: it cannot be inverted")
        return out


@functools.cache
def _build(family: str) -> Basis:
    degree = FAMILY_DEGREE[family]
    ex = [d - b for d in range(degree + 1) for b in range(d + 1)]
    ey = [b for d in range(degree + 1) for b in range(d + 1)]
    n = len(ex)
    coef = [1.0 / (math.factorial(a) * math.factorial(b)) for a, b in zip(ex, ey)]
    mult = np.full((n, n), -1, dtype=np.int64)
    for i in range(n):
        for j in range(n):
            a, b = ex[i] + ex[j], ey[i] + ey[j]
            if a + b <= degree:
                mult[i, j] = (a + b) * (a + b + 1) // 2 + b
    return Basis(family, degree, _readonly(np.array(ex, np.int64)), _readonly(np.array(ey, np.int64)),
                 _readonly(np.array(coef)), _readonly(mult))


def get_basis(family: str) -> Basis:
    """The cached descriptor of a family; cubic20 and quartic30 arrive in plan S11."""
    if family in _LATER:
        raise ValueError(f"shape function {family!r} is not available before plan step {_LATER[family]}")
    if family not in FAMILY_DEGREE:
        raise ValueError(f"shape function must be one of {tuple(FAMILY_DEGREE)}, got {family!r}")
    return _build(family)
