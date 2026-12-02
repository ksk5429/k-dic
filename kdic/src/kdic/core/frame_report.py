"""Read-only reports of the frames a run finishes (TRAIN8 RQ7b; D-166, D-167; spec 002 FR-019).

Provenance: written for the Analyse window's "4 Run" step from the author's direction of 11 Nov 2026 ("the user
doesnt fully understand what's going on while running") and from core.field's own frame arrays (specification
level); no third-party code.

The public `progress` callable says where a run is (`FieldProgress`: frame, stage, units of the stage). It does not
say what a finished frame holds: how many points were kept, how many of those carry a flag, how many were lost and
why. `frame_reports(callback)` adds that as a report and nothing else:

    with kdic.frame_reports(callback):
        kdic.run_analysis(...)

Inside the block, each frame the run finishes in this thread is given to `callback` as a `FrameReport`, in the run's
order, once, when the frame's arrays are final (after any retry or recovery of the frame loop). Outside such a block
(the command line, every other caller) nothing is built and nothing is called.

A report is read-only: it holds counts and private copies marked read-only, never the run's own arrays, so a watcher
cannot change a result, and a run with a watcher gives the same result, bit for bit, as one without. A watcher that
raises is dropped with a warning and the run goes on: a display never stops an analysis. The rule does not depend on
the analysis profile (strict or robust): it counts what the frame holds under either.
"""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import warnings
from dataclasses import dataclass
from typing import Callable, Iterator, Mapping

import numpy as np

from kdic.status import Flag, Status

_WATCH: contextvars.ContextVar = contextvars.ContextVar("kdic_frame_watch", default=None)


def flag_names() -> dict[int, str]:
    """Every flag bit of this build: its value (1, 2, 4, ...) -> its name, in bit order."""
    return {int(f): str(f.name) for f in sorted(Flag, key=int)}


def _frozen(values, dtype) -> np.ndarray:
    out = np.array(values, dtype=dtype)                 # a private copy, never the run's array
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class FrameReport:
    """One finished frame. `frame`: 1 for the first analysed image after the reference, in the run's order. A point
    is `kept` when its status is CONVERGED (it carries a value), `flagged` when it is kept and carries at least one
    flag bit, `lost` otherwise (no value). kept + lost = n_points; flagged is a part of kept.
    `lost_by_status`: status code -> lost points; `kept_by_flag`: flag name -> kept points that carry it (a point
    with two flags counts under both). `u`, `v` [px], `status` and `flags` are the frame's arrays over the run's
    points, as read-only copies; u and v are NaN where the frame has none."""

    frame: int
    n_points: int
    kept: int
    flagged: int                                        # kept with any bit (both classes)
    lost: int
    lost_by_status: Mapping[int, int]
    kept_by_flag: Mapping[str, int]
    u: np.ndarray
    v: np.ndarray
    status: np.ndarray
    flags: np.ndarray
    marked: int = 0                                     # T8-FLAGS item 6: kept with a warning mark of the register
    kept_by_mark: Mapping[str, int] = dataclasses.field(default_factory=dict)   # warning mark -> kept points


def report(frame: int, arrays: Mapping[str, np.ndarray]) -> FrameReport:
    """The report of frame `frame` from its finished arrays (`core.field._frame_arrays`). `flagged` counts any bit;
    `marked` and `kept_by_mark` the register's warning marks only (`kdic.flag_words`; T8-FLAGS item 6)."""
    import kdic.flag_words as flag_words  # noqa: PLC0415  (by full name: kdic.__getattr__ would load kdic.api)
    status, flags = _frozen(arrays["status"], np.int8), _frozen(arrays["flags"], np.uint16)
    kept = status == int(Status.CONVERGED)
    codes, counts = np.unique(status[~kept], return_counts=True)
    by_flag = {name: int(np.count_nonzero(kept & ((flags & bit) != 0))) for bit, name in flag_names().items()}
    u = _frozen(np.where(kept, arrays["u"], np.nan), np.float64)
    v = _frozen(np.where(kept, arrays["v"], np.nan), np.float64)
    return FrameReport(frame=int(frame), n_points=int(status.size), kept=int(np.count_nonzero(kept)),
                       flagged=int(np.count_nonzero(kept & (flags != 0))), lost=int(np.count_nonzero(~kept)),
                       lost_by_status={int(c): int(n) for c, n in zip(codes, counts)},
                       kept_by_flag={name: n for name, n in by_flag.items() if n}, u=u, v=v, status=status,
                       flags=flags, marked=int(np.count_nonzero(flag_words.marked(flags, kept))),
                       kept_by_mark=flag_words.mark_counts(flags, kept)[0])


class _Watch:
    def __init__(self, callback: Callable[[FrameReport], object]) -> None:
        self.callback, self.frames = callback, 0


@contextlib.contextmanager
def frame_reports(callback: Callable[[FrameReport], object]) -> Iterator[None]:
    """Within the block, `callback(FrameReport)` after each frame a run finishes in this thread (module docstring)."""
    if not callable(callback):
        raise TypeError("frame_reports needs a callable that takes one FrameReport")
    token = _WATCH.set(_Watch(callback))
    try:
        yield
    finally:
        _WATCH.reset(token)


def seen(arrays: dict) -> dict:
    """`core.field._frame_arrays` passes each finished frame's arrays through here; they are returned as they are."""
    watch = _WATCH.get()
    if watch is None or watch.callback is None:
        return arrays
    watch.frames += 1
    try:
        watch.callback(report(watch.frames, arrays))
    except Exception as exc:  # noqa: BLE001 - a watcher never stops a run
        watch.callback = None
        warnings.warn(f"frame reports stopped at frame {watch.frames}: the watcher raised {type(exc).__name__}: "
                      f"{exc}. The run goes on; its result is not affected.", RuntimeWarning, stacklevel=2)
    return arrays
