"""The hold average of a static hold (KR-052 (b) `:637`; D-34 EQ2; plan S7b section 1, `kdic.hold_average`).

Provenance: written by the S7b track R2 builder from plans/S7B_TRACKS.md sections 1 and 3 (Track R2, R2-4) and
KDIC_REQUIREMENTS.md KR-052 (specification level); no third-party code.

A hold is N_def frames of one deformation state, each correlated against the run's reference (of N_ref averaged
frames, `Reference.average_n`). Their per-point mean has, since the reference noise is common to every frame of the
hold, the noise of a single pair times sqrt((1/N_ref + 1/N_def)/2), not 1/sqrt(N_def) [theory]. `hold_average`
averages u and v per point in frame order, in float64, over the points CONVERGED in every frame of the hold (NaN
elsewhere), and states that factor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kdic.status import Status

if TYPE_CHECKING:
    from kdic.result import DisplacementResult

RULE = "hold average (KR-052 (b))"


@dataclass(frozen=True, eq=False)
class HoldAverage:
    """u, v (P,) f8: the per-point mean over the hold's frames, NaN at a point not CONVERGED in every one; n_ref,
    n_def: the reference's averaged frames and the hold's frames; factor: sqrt((1/n_ref + 1/n_def)/2), the noise of
    the hold average over a single pair's [theory]; points: the points averaged."""

    u: np.ndarray
    v: np.ndarray
    n_ref: int
    n_def: int
    factor: float
    points: int


def hold_average(result: DisplacementResult, frames) -> HoldAverage:
    """The hold average of `frames` (frame numbers 1..F of `result`, the result's frame k being row k - 1), each
    correlated against reference image 0. Raises ValueError, with rule, cause and fix, for no frame, a frame outside
    1..F, a frame given twice, or a frame correlated against another image (a chained reference: its frames do not
    share the reference noise)."""
    fr = [int(f) for f in frames]
    n_f = result.n_frames
    if not fr:
        raise ValueError(f"{RULE}: no frame given; fix: give at least one frame number of the hold (1..{n_f})")
    bad = [f for f in fr if not 1 <= f <= n_f]
    if bad:
        raise ValueError(f"{RULE}: frame {bad[0]} is not a frame of the result (frames 1..{n_f}; frame 0 is the "
                         "reference); fix: give frame numbers of the hold")
    if len(set(fr)) != len(fr):
        raise ValueError(f"{RULE}: a frame is given twice ({fr}); fix: give each frame of the hold once")
    rows = [f - 1 for f in fr]
    refs = sorted({int(result.pair_ref_index[r]) for r in rows})
    if refs != [0]:
        raise ValueError(f"{RULE}: the hold's frames are correlated against images {refs}, not all against "
                         "reference image 0, so they do not share the reference noise; fix: run the hold with a "
                         "single (or averaged) reference")
    ok = np.all(np.asarray(result.status)[rows] == Status.CONVERGED, axis=0)
    u, v = np.zeros(result.n_points), np.zeros(result.n_points)
    for r in rows:
        u, v = u + np.asarray(result.u[r], dtype=np.float64), v + np.asarray(result.v[r], dtype=np.float64)
    u, v = np.where(ok, u / len(rows), np.nan), np.where(ok, v / len(rows), np.nan)
    u.setflags(write=False)
    v.setflags(write=False)
    n_ref = int(result.blocks.get("reference", {}).get("average_n", 1) or 1)
    return HoldAverage(u, v, n_ref, len(rows), math.sqrt((1 / n_ref + 1 / len(rows)) / 2),
                       int(np.count_nonzero(ok)))
