"""Own small dense linear algebra for 1-30 unknowns (ARCH 3 `core/linalg.py`; ARCH 6.3 rules 5-6; KR-044).

Provenance: written from the textbook algorithms (Golub and Van Loan, Matrix Computations, 4th ed., 2013:
Cholesky Alg. 4.2.1, LDL^T Alg. 4.1.2, Gaussian elimination with partial pivoting Alg. 3.4.1, Householder QR with
column pivoting Alg. 5.4.1 (the Anderson tail's least squares, unit S6.1-L), the symmetric Schur rotation and cyclic
Jacobi Algs. 8.5.1-8.5.3). No third-party code; no BLAS or LAPACK, so the result paths have one
fixed operation order on every machine and thread count.

Rules of every kernel here: serial, `nogil=True` (mutation 11), no allocation (the caller passes scratch, one set
per chunk, ARCH 6.3 rule 4), loops in index order, float64. Failures return False (or -1) instead of raising, so a
kernel can turn them into an exit reason (KR-024). Only the lower triangle of a symmetric input is read.
"""
from __future__ import annotations

import math

from numba import njit

_EPS = 2.220446049250313e-16          # float64 machine epsilon, 2^-52
_MAX_SWEEPS = 64


# ------------------------------------------------------------------ Cholesky (SPD)
@njit(nogil=True, cache=True)
def cholesky_factor(a, l):
    """A = L L^T for symmetric positive definite A (n, n). Writes the lower factor into l (zero above the diagonal).

    l may be a itself (in place). Returns False when a pivot is not positive or not finite.
    """
    n = a.shape[0]
    for j in range(n):
        s = a[j, j]
        for k in range(j):
            s -= l[j, k] * l[j, k]
        if not (s > 0.0) or not math.isfinite(s):
            return False
        d = math.sqrt(s)
        l[j, j] = d
        for i in range(j + 1, n):
            t = a[i, j]
            for k in range(j):
                t -= l[i, k] * l[j, k]
            l[i, j] = t / d
        for i in range(j + 1, n):
            l[j, i] = 0.0
    return True


@njit(nogil=True, cache=True)
def cholesky_solve(l, b, x):
    """Solve L L^T x = b with the factor of `cholesky_factor`. x may be b."""
    n = l.shape[0]
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= l[i, k] * x[k]
        x[i] = s / l[i, i]
    for i in range(n - 1, -1, -1):
        s = x[i]
        for k in range(i + 1, n):
            s -= l[k, i] * x[k]
        x[i] = s / l[i, i]


@njit(nogil=True, cache=True)
def cholesky_inverse(l, out, work):
    """A^-1 from the Cholesky factor of A: column j solves A x = e_j; symmetrised from the lower triangle."""
    n = l.shape[0]
    for j in range(n):
        for i in range(n):
            work[i] = 0.0
        work[j] = 1.0
        cholesky_solve(l, work, work)
        for i in range(n):
            out[i, j] = work[i]
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i]


# ------------------------------------------------------------------ LDL^T (symmetric, strongly regular)
@njit(nogil=True, cache=True)
def ldlt_factor(a, l, d):
    """A = L D L^T with unit lower L and diagonal d, without pivoting and without square roots.

    For SPD A every d > 0; the signs of d give the inertia of a strongly regular symmetric A. l may be a.
    Returns False on a zero or non-finite pivot.
    """
    n = a.shape[0]
    for j in range(n):
        s = a[j, j]
        for k in range(j):
            s -= l[j, k] * l[j, k] * d[k]
        if s == 0.0 or not math.isfinite(s):
            return False
        d[j] = s
        for i in range(j + 1, n):
            t = a[i, j]
            for k in range(j):
                t -= l[i, k] * l[j, k] * d[k]
            l[i, j] = t / s
        l[j, j] = 1.0
        for i in range(j + 1, n):
            l[j, i] = 0.0
    return True


@njit(nogil=True, cache=True)
def ldlt_solve(l, d, b, x):
    """Solve L D L^T x = b with the factors of `ldlt_factor`. x may be b."""
    n = l.shape[0]
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= l[i, k] * x[k]
        x[i] = s
    for i in range(n):
        x[i] = x[i] / d[i]
    for i in range(n - 1, -1, -1):
        s = x[i]
        for k in range(i + 1, n):
            s -= l[k, i] * x[k]
        x[i] = s


# ------------------------------------------------------------------ LU with partial pivoting (general)
@njit(nogil=True, cache=True)
def lu_factor(a, lu, perm):
    """P A = L U with partial pivoting (ties: the lowest row index). lu may be a; perm[i] = source row of row i.

    Returns False on non-finite input or an exactly zero pivot column (exact singularity). Near-singular systems
    are not refused here: screening judges conditioning (KR-012).
    """
    n = a.shape[0]
    for i in range(n):
        perm[i] = i
        for j in range(n):
            v = a[i, j]
            if not math.isfinite(v):
                return False
            lu[i, j] = v
    for k in range(n):
        p = k
        best = abs(lu[k, k])
        for i in range(k + 1, n):
            v = abs(lu[i, k])
            if v > best:
                best = v
                p = i
        if best == 0.0:
            return False
        if p != k:
            for j in range(n):
                t = lu[k, j]
                lu[k, j] = lu[p, j]
                lu[p, j] = t
            t2 = perm[k]
            perm[k] = perm[p]
            perm[p] = t2
        piv = lu[k, k]
        for i in range(k + 1, n):
            f = lu[i, k] / piv
            lu[i, k] = f
            for j in range(k + 1, n):
                lu[i, j] -= f * lu[k, j]
    return True


@njit(nogil=True, cache=True)
def lu_solve(lu, perm, b, x):
    """Solve A x = b with the factors of `lu_factor`. x must not be b (the permutation reads all of b first)."""
    n = lu.shape[0]
    for i in range(n):
        x[i] = b[perm[i]]
    for i in range(n):
        s = x[i]
        for k in range(i):
            s -= lu[i, k] * x[k]
        x[i] = s
    for i in range(n - 1, -1, -1):
        s = x[i]
        for k in range(i + 1, n):
            s -= lu[i, k] * x[k]
        x[i] = s / lu[i, i]


# ------------------------------------------------------------------ least squares (Householder QR, column pivoting)
@njit(nogil=True, cache=True)
def lstsq_qr(a, b, x, work, piv, rtol):
    """min ||a x - b|| for a (n, m), n >= m, by Householder QR with column pivoting (Golub and Van Loan Alg. 5.4.1;
    pivot: the largest remaining column norm, ties the lowest index; norms recomputed, not downdated). a and b are
    overwritten; x (m,) out; work (m,) and piv (m,) int scratch. Returns False on non-finite input or when the rank
    is below m (a diagonal entry of R at most rtol times the first), so the caller can fall back."""
    n, m = a.shape
    for j in range(m):
        piv[j] = j
        s = 0.0
        for i in range(n):
            if not math.isfinite(a[i, j]):
                return False
            s += a[i, j] * a[i, j]
        work[j] = s
    for i in range(n):
        if not math.isfinite(b[i]):
            return False
    for k in range(m):
        p = k
        for j in range(k + 1, m):
            if work[j] > work[p]:
                p = j
        if p != k:
            for i in range(n):
                t = a[i, k]
                a[i, k] = a[i, p]
                a[i, p] = t
            work[k], work[p] = work[p], work[k]
            piv[k], piv[p] = piv[p], piv[k]
        alpha = math.sqrt(work[k])
        if not (alpha > 0.0):
            return False
        if a[k, k] > 0.0:
            alpha = -alpha
        a[k, k] -= alpha                                  # v = column - alpha e_k, kept in a[k:, k]
        vv = 0.0
        for i in range(k, n):
            vv += a[i, k] * a[i, k]
        for j in range(k + 1, m):                         # H = I - 2 v v^T / v^T v on the later columns and b
            s = 0.0
            for i in range(k, n):
                s += a[i, k] * a[i, j]
            f = 2.0 * s / vv
            for i in range(k, n):
                a[i, j] -= f * a[i, k]
        s = 0.0
        for i in range(k, n):
            s += a[i, k] * b[i]
        f = 2.0 * s / vv
        for i in range(k, n):
            b[i] -= f * a[i, k]
        work[k] = alpha                                   # R[k, k]
        for j in range(k + 1, m):
            s = 0.0
            for i in range(k + 1, n):
                s += a[i, j] * a[i, j]
            work[j] = s
    for k in range(m):
        if not (abs(work[k]) > rtol * abs(work[0])):
            return False
    for k in range(m - 1, -1, -1):                        # R z = (Q^T b)[:m], R[k, j] = a[k, j] above the diagonal
        s = b[k]
        for j in range(k + 1, m):
            s -= a[k, j] * x[j]
        x[k] = s / work[k]
    for k in range(m):
        work[k] = x[k]
    for k in range(m):
        x[piv[k]] = work[k]
    return True


# ------------------------------------------------------------------ Anderson mixing (the IC-GN tail, core/icgn.py)
@njit(nogil=True, cache=True)
def anderson_push(hist, k, m, x, g):
    """History ring of depth m (hist (2 (m + 1), n)): f_k = g - x in row k mod (m + 1), g in the row m + 1 below."""
    slot = k % (m + 1)
    for i in range(g.size):
        hist[slot, i] = g[i] - x[i]
        hist[m + 1 + slot, i] = g[i]


@njit(nogil=True, cache=True)
def anderson_mix(hist, count, m, avec, amat, piv):
    """Type-II Anderson mixing (Walker and Ni 2011) over the last m + 1 of `count` (> m) ring entries, oldest first:
    gamma = argmin ||f_last - dF gamma|| (lstsq_qr, rank cut eps max(n, m): numpy.linalg.lstsq's default rcond),
    avec[1] = g_last - dG gamma. avec (5, n): row 1 the mix, rows 2-4 scratch; amat (n, m), piv (m,) scratch. False
    when the least squares is rank-deficient or the mix is not finite."""
    r = m + 1
    n = hist.shape[1]
    last = (count - 1) % r
    for c in range(m):
        j0 = (count - 1 - m + c) % r
        for i in range(n):
            amat[i, c] = hist[(j0 + 1) % r, i] - hist[j0, i]
    for i in range(n):
        avec[2, i] = hist[last, i]
    if not lstsq_qr(amat, avec[2], avec[3, :m], avec[4, :m], piv, _EPS * max(n, m)):
        return False
    for i in range(n):
        s = hist[r + last, i]
        for c in range(m):
            j0 = (count - 1 - m + c) % r
            s -= (hist[r + (j0 + 1) % r, i] - hist[r + j0, i]) * avec[3, c]
        if not math.isfinite(s):
            return False
        avec[1, i] = s
    return True


# ------------------------------------------------------------------ symmetric eigenvalues (cyclic Jacobi)
@njit(nogil=True, cache=True)
def _rotate(w, p, q):
    """One symmetric Schur rotation that zeroes w[p, q] (Golub and Van Loan Alg. 8.5.1), applied as J^T W J."""
    n = w.shape[0]
    apq = w[p, q]
    tau = (w[q, q] - w[p, p]) / (2.0 * apq)
    if tau >= 0.0:
        t = 1.0 / (tau + math.hypot(1.0, tau))
    else:
        t = -1.0 / (-tau + math.hypot(1.0, tau))
    c = 1.0 / math.hypot(1.0, t)
    s = t * c
    for k in range(n):
        wkp = w[k, p]
        wkq = w[k, q]
        w[k, p] = c * wkp - s * wkq
        w[k, q] = s * wkp + c * wkq
    for k in range(n):
        wpk = w[p, k]
        wqk = w[q, k]
        w[p, k] = c * wpk - s * wqk
        w[q, k] = s * wpk + c * wqk


@njit(nogil=True, cache=True)
def symmetric_eigenvalues(a, work, out):
    """Eigenvalues of symmetric A (lower triangle read) into out, ascending, by cyclic-by-row Jacobi sweeps.

    work is (n, n) scratch. Returns the number of sweeps (0 for a diagonal input), or -1 on non-finite input or
    when 64 sweeps do not reach off(A)^2 <= eps^2 ||A||_F^2.
    """
    n = a.shape[0]
    total = 0.0
    for i in range(n):
        for j in range(i + 1):
            v = a[i, j]
            if not math.isfinite(v):
                return -1
            work[i, j] = v
            work[j, i] = v
            total += v * v if i == j else 2.0 * v * v
    sweeps = 0
    while True:
        off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                off += work[p, q] * work[p, q]
        if off <= _EPS * _EPS * total:
            break
        if sweeps == _MAX_SWEEPS:
            return -1
        sweeps += 1
        for p in range(n):
            for q in range(p + 1, n):
                if work[p, q] != 0.0:
                    _rotate(work, p, q)
    for i in range(n):
        v = work[i, i]
        j = i - 1
        while j >= 0 and out[j] > v:
            out[j + 1] = out[j]
            j -= 1
        out[j + 1] = v
    return sweeps
