"""Python front end shared by the subset kernels IC-GN and FA-GN (ARCH 3 `core/icgn.py`, `core/fagn.py`; ARCH 6.3
rules 4 and 9; mutation 11): validated kernel inputs, the one-launch-at-a-time rule and the fastmath driver copies.

Provenance: moved unchanged from core/icgn.py (unit S6.1-L build round, lead ruling 53 1.5 (h) and ruling 58 brief
4.10 item SL-d0: icgn.py had reached KR-155's 400 lines), where the plan S6 track 2 builder wrote it; no third-party
code. core/icgn.py imports these names, so `kdic.core.icgn.launch` and the others stay where callers find them.
"""
from __future__ import annotations

import threading
import types

import numba
import numpy as np
from numba import njit

from kdic.core.screen import prescreen

_LAUNCH = threading.Lock()


def _py(f):
    return getattr(f, "py_func", f)          # the Python function of a dispatcher (itself under NUMBA_DISABLE_JIT)


def _fastmath_driver(driver, point_name, point, helpers=()):
    """A fastmath copy of a chunk driver whose global `point_name` is the fastmath build of the point solver, with
    the point's arithmetic `helpers` built fastmath in its copy too. Used only by the Execution profile "fast" and by
    teeth T12 (KDIC_MUTANT=T12); never cached, never the reference profile (ARCH 6.3; P2E: up to 4.6e-13 px)."""
    pt = _py(point)
    if helpers:
        pglb = dict(pt.__globals__)
        for name in helpers:
            pglb[name] = njit(nogil=True, fastmath=True)(_py(pt.__globals__[name]))
        pt = types.FunctionType(pt.__code__, pglb, pt.__name__, pt.__defaults__)
    src = _py(driver)
    glb = dict(src.__globals__)
    glb[point_name] = njit(nogil=True, fastmath=True)(pt)
    clone = types.FunctionType(src.__code__, glb, src.__name__ + "_fastmath", src.__defaults__)
    return njit(nogil=True, parallel=True, fastmath=True)(clone)


def launch(kernel, args, threads: int | None) -> None:
    """Run a parallel kernel; one launch at a time in this process (mutation 11), at `threads` when given."""
    with _LAUNCH:
        if threads is None or numba.config.DISABLE_JIT:
            kernel(*args)
            return
        previous = numba.get_num_threads()
        numba.set_num_threads(max(1, min(int(threads), numba.config.NUMBA_NUM_THREADS)))
        try:
            kernel(*args)
        finally:
            numba.set_num_threads(previous)


def prepare(pair, geometry, basis, xs, ys, q0, preset):
    """Validated kernel inputs shared by IC-GN and FA-GN: points, a private q, the status vector, phi tables."""
    if not np.all(geometry.weights == 1.0):
        raise ValueError("only uniform subset weights exist before plan step S10.6")
    xs = np.ascontiguousarray(np.asarray(xs, dtype=np.float64))
    ys = np.ascontiguousarray(np.asarray(ys, dtype=np.float64))
    q = np.array(q0, dtype=np.float64, order="C").reshape(xs.size, basis.n_params)
    status = (prescreen(geometry, xs, ys, pair, q) if preset is None
              else np.array(preset, dtype=np.int8, copy=True))
    if status.shape != xs.shape:
        raise ValueError("preset must hold one status per point")
    phi = np.ascontiguousarray(geometry.shape_table(basis))
    return xs, ys, q, status, phi


def reference_variance(pair, ref_var) -> np.ndarray:
    """The (H, W) reference noise variance the kernels read: ref_var, or zeros (no compensation)."""
    if ref_var is None:
        return np.zeros(pair.shape)
    v = np.ascontiguousarray(ref_var, dtype=np.float64)
    if v.shape != pair.shape or not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError(f"ref_var must be a finite, non-negative {pair.shape} image of grey-level variances")
    return v
