"""A run's cache of per-image products, keyed by content (TRAIN8 unit X6-PERF; results unchanged).

Provenance: written by the X6-PERF builder (11 Nov 2026) from the profile of the 11 Nov double-notch record (notes
X6-PERF); no third-party code.

Why. A run pairs each image several times: in a chained reference image k is the current image of pair (k - 1, k)
and of the recovery's pair (0, k), then the reference of pair (k, k + 1), and frame 0 is the reference of every
recovery pair. Each pair build computed the image's whole-frame products again: the B-spline prefilter, the
reference tables f, f_x, f_y, the filled copy of a clipped image, the single-image noise curve and the half-pixel
interpolation table (one FFT of the frame mirrored to twice its size). They are pure functions of the image's grey
levels and a few settings, so the second computation gives the first one's bytes.

What. Inside `scope()` (one run: `commands._analyse_run.run`, `core.field.solve_field`), `cached(kind, parts,
make)` returns the value `make()` gave for the same `parts` earlier in the run. The key is the sha256 of every
part: an array by its dtype, shape and bytes, anything else by its repr. A hit is therefore the value of the same
computation on the same input, never a value chosen by an object's identity or by a name, and the result of a run
cannot move (test_x6_frame_cache: every array of a run with the scope equals the run without it). Outside a scope
`cached` calls `make()` and keeps nothing, so every other caller behaves as before.

Bounds. Each kind keeps its `keep` most recently used values and drops the older ones, which are computed again
if asked for; the callers choose `keep` as the fewest images a chained frame needs at once (KEEP: the products of
the frame's current image only; the reference tables: frame 0's and the frame's reference; the noise curves, a
few numbers each: NOISE_CURVES). A cached array is made read-only, since several pairs share it. The scope ends
with the run and releases everything.

The scope also carries the run's thread budget (`threads()`), which `kdic.image.grid_eval` gives its parallel
kernel; None means numba's own setting, as for the solvers (`Execution.threads`).
"""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
from collections import OrderedDict

import numpy as np

KEEP = 1                       # values kept per kind [design]: the frame's current image
REFERENCES = 2                 # reference tables kept [design]: frame 0's (the recovery pairs) and the frame's reference
NOISE_CURVES = 8               # noise curves kept [design]: a few numbers each
_SCOPE: contextvars.ContextVar = contextvars.ContextVar("kdic_frame_cache", default=None)


class _Scope:
    def __init__(self, threads: int | None) -> None:
        self.threads = threads
        self.kinds: dict[str, OrderedDict] = {}
        self.hits: dict[str, int] = {}
        self.misses: dict[str, int] = {}


def _update(h, part) -> None:
    if part is None:
        h.update(b"|none")
    elif isinstance(part, np.ndarray):
        a = np.ascontiguousarray(part)
        h.update(f"|array:{a.dtype.str}:{a.shape}:".encode("ascii"))
        h.update(memoryview(a).cast("B") if a.size else b"")
    elif isinstance(part, (bool, int, float, str)):
        h.update(f"|{type(part).__name__}:{part!r}".encode("utf-8"))
    else:
        raise TypeError(f"a cache key part must be an array, None, a bool, an int, a float or a str, got "
                        f"{type(part).__name__}")


def digest(parts) -> str:
    """The sha256 key of `parts` (arrays by dtype, shape and bytes; None; bool, int, float and str by type and repr)."""
    h = hashlib.sha256()
    for part in parts:
        _update(h, part)
    return h.hexdigest()


def _frozen(value):
    """`value` with every array read-only (an array, a tuple of values, or a dataclass's array fields)."""
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    elif isinstance(value, tuple):
        for v in value:
            _frozen(v)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _frozen(getattr(value, f.name))
    return value


def cached(kind: str, parts, make, keep: int = KEEP):
    """`make()`, or inside a scope the value it gave earlier in the run for the same `parts` (module docstring);
    keep: how many values of this kind stay (the most recently used)."""
    scope = _SCOPE.get()
    if scope is None:
        return make()
    key = digest(parts)
    held = scope.kinds.setdefault(kind, OrderedDict())
    if key in held:
        held.move_to_end(key)
        scope.hits[kind] = scope.hits.get(kind, 0) + 1
        return held[key]
    value = _frozen(make())
    held[key] = value
    scope.misses[kind] = scope.misses.get(kind, 0) + 1
    while len(held) > max(1, int(keep)):
        held.popitem(last=False)
    return value


def active() -> bool:
    return _SCOPE.get() is not None


def threads() -> int | None:
    """The active scope's thread budget, or None (no scope, or a run without one: numba's own setting)."""
    scope = _SCOPE.get()
    return None if scope is None else scope.threads


def thread_count() -> int:
    """The number of threads a whole-frame step may use: the active scope's budget, else numba's current setting
    (the solvers' own, `core.drivers.launch`); never above numba's pool, never below 1."""
    import numba  # noqa: PLC0415  (this module stays import-light)
    budget = threads()
    limit = int(numba.config.NUMBA_NUM_THREADS)
    return max(1, min(int(budget), limit)) if budget is not None else max(1, int(numba.get_num_threads()))


def counts() -> dict:
    """{"hits": {kind: n}, "misses": {kind: n}, "held": {kind: n}} of the active scope ({} outside one)."""
    scope = _SCOPE.get()
    if scope is None:
        return {}
    return {"hits": dict(scope.hits), "misses": dict(scope.misses),
            "held": {kind: len(held) for kind, held in scope.kinds.items()}}


@contextlib.contextmanager
def scope(threads: int | None = None):
    """One run's cache. Inside an active scope this one is used as it is (a run inside a run shares its products)."""
    if _SCOPE.get() is not None:
        yield _SCOPE.get()
        return
    token = _SCOPE.set(_Scope(threads))
    try:
        yield _SCOPE.get()
    finally:
        _SCOPE.reset(token)


def scoped(fn):
    """`fn` run inside `scope()`, with the threads of its `execution` keyword (a `kdic.Execution`, or None)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        execution = kwargs.get("execution")
        with scope(getattr(execution, "threads", None)):
            return fn(*args, **kwargs)
    return wrapper
