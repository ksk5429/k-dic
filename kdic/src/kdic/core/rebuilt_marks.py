"""Flag REBUILT_CHANNELS: the points whose subset holds a superpixel rebuilt from fewer photosites (unit X1-CHAN of
TRAIN8; D-166b, D-167a: a doubtful value is kept with a mark).

Provenance: written by the X1-CHAN builder from the author's direction (53 DECISIONS.md D-166 to D-167) and RQ2's
`core.pixel_mask.pixel_share` (specification level); no third-party code.

`kdic.image.channel_grey` rebuilds the grey of an a7 II superpixel with 1 to 3 clipped photosites, per image, when
the settings hold the "channel_rebuild" op; `core.pairsolve.build_pair` puts the two images' maps of such superpixels
on the solver (`PairSolver.rebuilt`: per image None, or its map and record). A point is marked when a pixel of its
subset lies on the
reference image's map (reference footprint) or its floor pixel under the final warp lies on the current image's map
(as RQ2's saturation share, no margin). The mark never changes a status or a value: the value stands, built on a
grey that is noisier at those pixels (1.14x from three photosites, 1.44-1.58x from R + B, 2.5-2.9x from R alone,
measured) and whose level and contrast depend on the colour there (unit notes), so the point's stated sigma, which
comes from the noise model of the four-photosite grey, is too small: 2 to 5 times at the points with more than 60 %
of their cells rebuilt (measured against a known answer on the 11 Nov photos; `kdic.image.channel_grey`). A reader of
a result must take REBUILT_CHANNELS as "this sigma is a lower bound", not as "these pixels are as good as the rest".
A solver without maps (the option off, or no image rebuilt) is left alone: no array is touched.

Unit MERGE3B (the merge with RQ5 and RQ-MERGE2): a point that RQ5's ladder of subset sizes solved with a larger subset
is judged on that subset (`AdaptivePairSolver.sizes_of`), as RQ-MERGE2's `core.adaptive_recover.judge` judges the
saturation flag, so rebuilt cells that only its larger footprint holds mark it too.
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import adaptive_subset, pixel_mask
from kdic.status import Flag, Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import DenseSolution, SolvedBatch
    from kdic.core.pairsolve import PairSolver

SIDES = ("reference", "current")


def _parts(solver) -> tuple[tuple, tuple]:
    """((reference map, current map), (reference record, current record)) of the solver's pair; None per image that
    was not rebuilt (`PairSolver.rebuilt`; S7's fake solvers carry none)."""
    parts = tuple(getattr(solver, "rebuilt", (None, None)))
    return tuple(None if p is None else p[0] for p in parts), tuple(None if p is None else p[1] for p in parts)


def bits(solver: PairSolver, b: SolvedBatch) -> np.ndarray:
    """uint16 (n,): Flag.REBUILT_CHANNELS at the attempted points of `b` whose subset holds a rebuilt superpixel of
    the solver's pair, 0 elsewhere (all 0 when no image of the pair was rebuilt)."""
    maps, _ = _parts(solver)
    out = np.zeros(b.n, np.uint16)
    if all(m is None for m in maps):
        return out
    share = _share(solver, b, maps)
    out[(share > 0.0) & (b.exit_reason != Status.NOT_REACHED)] = np.uint16(Flag.REBUILT_CHANNELS)
    return out


def _share(solver, b, maps) -> np.ndarray:
    """(n,) the share of each point's subset on the rebuilt maps, on the subset that solved it (MERGE3B): the
    solver's own geometry, a larger size's for a point an `AdaptivePairSolver` reports at that size."""
    solver = adaptive_subset.unwrap(solver)                    # a view of the pair's solver (MERGE3A)
    share = pixel_mask.pixel_share(b.xs, b.ys, solver.geometry, *maps, warp=(b.params, solver.basis))
    if not isinstance(solver, adaptive_subset.AdaptivePairSolver):
        return share
    size = solver.sizes_of(b)
    share = np.array(share, dtype=np.float64, copy=True)
    for rung in solver._rungs:
        at = np.flatnonzero(size == rung.geometry.size)
        if at.size:
            share[at] = pixel_mask.pixel_share(b.xs[at], b.ys[at], rung.geometry, *maps,
                                               warp=(b.params[at], solver.basis))
    return share


def mark(sol: DenseSolution, masks: dict, solver: PairSolver, b: SolvedBatch) -> tuple[DenseSolution, dict]:
    """(solution, the frame's masks item) for `core.frame_hooks.after_dense`: the objects themselves when no image
    of the solver's pair was rebuilt; else the solution with flag REBUILT_CHANNELS at the points of `bits` and the
    item with "channel_rebuild": each image's record (None: not rebuilt) and the number of marked points."""
    maps, records = _parts(solver)
    if all(m is None for m in maps):
        return sol, masks
    hit = bits(solver, b)
    item = {**dict(zip(SIDES, records)), "flagged_points": int(np.count_nonzero(hit))}
    return (dataclasses.replace(sol, flags=(np.asarray(sol.flags) | hit).astype(np.uint16)),
            {**masks, "channel_rebuild": item})
