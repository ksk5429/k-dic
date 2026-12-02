"""One progress line per photo of a robust run (TRAIN8 fix round, unit FIX-STATIC; ruling 240 D4: "A robust run
prints one progress line per photo (photo k of n, points kept, time so far)").

Provenance: written by the FIX-STATIC builder from ruling 240 D4 and RQ-REAL2's report of 12 Nov 2026 (weak point 1:
"A user in the lab would wait hours without a progress line"); no third-party code.

The line travels through the engine's existing progress event: a `PhotoProgress` IS a `FieldProgress` (stage
"dense", done = total = 1: photo k's dense points are done), so a caller that draws FieldProgress events (the
window's run board) takes it as one more of them, and a caller that wants the line (`k-dic analyse`) reads `line`.
It is sent only to a caller that gave a `progress` callable; it never changes a value of the run.

A robust run sends two kinds, both in photo order:
- "solved": after the engine's own solve of photo k (the run's first pass, while the series is being solved; the
  counts are the engine's own, read from `core.frame_report`'s per-frame report of that solve);
- "ladder": after the fallback ladder of photo k (the final counts of that photo), only for a photo the ladder
  climbed on (or whose reference update it reports), so a photo the ladder left as it was is not repeated.
A refused run-level attempt sends its lines too: the next attempt starts again at photo 1, and its lines say so.
"""
from __future__ import annotations

import contextlib
import dataclasses
import time
import warnings
from dataclasses import dataclass
from typing import Iterator

import numpy as np

import kdic.flag_words as flag_words  # by full name: `from kdic import` would load kdic.api (kdic.__getattr__)
from kdic.core import frame_report
from kdic.core.fieldtypes import FieldProgress
from kdic.status import Flag, Status

STEPS = {"solved": "solved", "ladder": "after the ladder"}


@dataclass(frozen=True)
class PhotoProgress(FieldProgress):
    """Photo `frame` of `n_frames` is done: `kept` points hold a value, `marked` of them carry a warning mark, `lost`
    hold none; `seconds` since the run started; `step` "solved" or "ladder" (module docstring); `attempt` the
    run-level attempt's name ("" for the chosen settings)."""

    kept: int = 0
    marked: int = 0
    lost: int = 0
    seconds: float = 0.0
    step: str = "solved"
    attempt: str = ""
    saturated: int = 0              # T8-FLAGS item 8: the kept points with SATURATED, named apart in the line
    note: str = ""                  # step "noise": why the stated noise is set aside (`noise_choice.Noise.set_aside`)

    @property
    def line(self) -> str:
        """The progress line `k-dic analyse` prints. A "solved" line is sent before the robust mark rules
        (HIGH_UNCERTAINTY, the neighbour marks) run, so its count says "marked so far" (T8-FLAGS item 8)."""
        if self.step == "noise":
            return (f"photo {self.frame} of {self.n_frames}: the stated noise is set aside, because {self.note}; "
                    "the series is solved again with the engine's own noise estimate")
        head = f"photo {self.frame} of {self.n_frames} {STEPS.get(self.step, self.step)}"
        if self.attempt:
            head += f" ({self.attempt})"
        so_far = " so far" if self.step == "solved" else ""
        line = (f"{head}: {self.kept} of {self.kept + self.lost} points kept, {self.marked} of them marked{so_far} "
                f"({self.saturated} saturated), {self.lost} lost; {self.seconds:.0f} s so far")
        if self.step == "solved" and self.kept == 0:         # wording only: the ladder's start does not move
            line += "; the fallback ladder will try this photo again"
        return line


def photo(frame: int, n_frames: int, status: np.ndarray, flags: np.ndarray, seconds: float, step: str,
          attempt: str = "") -> PhotoProgress:
    """The event of one photo from its status and flags arrays (P,): `marked` counts every warning mark of the
    register (`kdic.flag_words`), `saturated` the kept points with SATURATED (one of them)."""
    kept = np.asarray(status) == int(Status.CONVERGED)
    saturated = kept & ((np.asarray(flags).astype(np.int64) & int(Flag.SATURATED)) != 0)
    return PhotoProgress(frame, n_frames, "dense", 1, 1, kept=int(np.count_nonzero(kept)),
                         marked=int(np.count_nonzero(flag_words.marked(flags, kept))),
                         lost=int(np.count_nonzero(~kept)), seconds=float(seconds), step=step, attempt=attempt,
                         saturated=int(np.count_nonzero(saturated)))


def noise_aside(watch, why: str) -> None:
    """One line when the stated noise is set aside (T8-FLAGS item 8): sent to the progress callable that `solving`
    gave the watch, for the photo that tripped it (the last photo seen when a refusal set it aside)."""
    told = getattr(watch, "progress", None)
    if told is None:
        return
    progress, n_frames, t0 = told
    frame = watch.tripped[0] if watch.tripped is not None else max(watch.photos, 1)
    send(progress, PhotoProgress(frame, n_frames, "dense", 1, 1, seconds=float(time.perf_counter() - t0),
                                 step="noise", note=why))


def send(progress, event: PhotoProgress) -> None:
    """Give `event` to the caller's `progress` callable, if any. A display never stops an analysis: a callable that
    raises is the caller's own error, as for every other progress event, so it is not caught here."""
    if progress is not None:
        progress(event)


def _forward(outer, rep: frame_report.FrameReport) -> None:
    """Give `rep` to a watcher the caller installed, in its own numbering, as `core.frame_report.seen` does (a
    watcher that raises is dropped with a warning; the run goes on)."""
    if outer is None or outer.callback is None:
        return
    outer.frames += 1
    try:
        outer.callback(dataclasses.replace(rep, frame=outer.frames))
    except Exception as exc:  # noqa: BLE001 - a watcher never stops a run
        outer.callback = None
        warnings.warn(f"frame reports stopped at frame {outer.frames}: the watcher raised {type(exc).__name__}: "
                      f"{exc}. The run goes on; its result is not affected.", RuntimeWarning, stacklevel=2)


def watched(rep) -> tuple[int, int, int, int]:
    """(kept, points, rejected, refused) of one photo's `core.frame_report` report for `noise_choice.Watch.seen`: a
    point the crack test flagged counts as refused by it whether it was withheld (DISCONTINUITY) or kept with
    Flag.JUMP (T8-DISC under the robust profile; unit MERGE3A), so a stated noise under which the crack test flags
    most of a photo is set aside as before (FIX-SEED3) instead of leaving the photo's points out of strain."""
    jump = int(rep.kept_by_flag.get(Flag.JUMP.name, 0))
    return (rep.kept - jump, rep.n_points, rep.lost_by_status.get(int(Status.REJECTED_NOISE), 0),
            rep.lost_by_status.get(int(Status.DISCONTINUITY), 0) + jump)


@contextlib.contextmanager
def solving(progress, n_frames: int, t0: float, attempt: str = "", watch=None) -> Iterator[None]:
    """Within the block (one run-level solve of the series), after each photo the engine finishes: a "solved" event
    to `progress` and the photo's counts and its status and flags arrays to `watch.seen` (`noise_choice.Watch`; the
    arrays for the stopped solve's record, unit T9-REAL), both from `core.frame_report`'s per-frame report. Nothing
    is installed when neither is given. A watcher the caller installed (`kdic.frame_reports`, the window) still gets
    every report, in its own numbering."""
    if watch is not None and progress is not None and n_frames is not None:
        watch.progress = (progress, n_frames, t0)        # T8-FLAGS item 8: for the set-aside line (`noise_aside`)
    if progress is None and watch is None:
        yield
        return
    outer, done = frame_report._WATCH.get(), [0]

    def seen(rep: frame_report.FrameReport) -> None:
        _forward(outer, rep)
        done[0] += 1
        if watch is not None:                           # FIX-SEED2, FIX-SEED3; T8-DISC's kept points (MERGE3A);
            watch.seen(*watched(rep), status=rep.status, flags=rep.flags)   # T9-REAL: the points (ruling 264 (c))
        if progress is not None and n_frames is not None and done[0] <= n_frames:
            send(progress, photo(done[0], n_frames, rep.status, rep.flags, time.perf_counter() - t0, "solved",
                                 attempt))

    with frame_report.frame_reports(seen):
        yield


@contextlib.contextmanager
def outside(outer) -> Iterator[None]:
    """Within the block (the robust ladder of a photo while the engine solves the series: `robust.run._Photos`, unit
    T9-REAL-F), the frames a run finishes in this thread are reported to `outer`, the watcher the caller installed
    before the solve (None: none), and not to `solving`'s: the ladder's own solves are not photos of the series, as
    when the ladder ran after the solve."""
    token = frame_report._WATCH.set(outer)
    try:
        yield
    finally:
        frame_report._WATCH.reset(token)
