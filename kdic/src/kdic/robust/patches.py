"""When the ladder of one photo climbs and when it may stop: a share below `min_kept_share`, a connected patch of lost
points, or a few lost points of a photo that keeps enough (TRAIN8 fix round, unit FIX-STATIC; ruling 240 D4).

Provenance: written by the FIX-STATIC builder from ruling 240 D4 ("A lost point no longer stays lost only because its
photo keeps more than 90 % of its points: the ladder also climbs for a connected lost patch [prop size]"; "its two
small losses (glare spots L3, 30 % strain steps) are fixed in the ladder"), RQ-REAL2's weak point 7 (a glare patch
on the plates grew from 15 to about 150 lost points over the pull and was never retried) and RQ-BENCHRUN's report
of 12 Nov 2026 (glare_spots_L3: one patch of 9, then 11 lost points; nov11_strain_steps_30: one lost point); no
third-party code.

Before (RQ8) a photo climbed only when it kept fewer than `RobustOptions.min_kept_share` (0.90) of its points. Now:
- a photo that keeps fewer than `min_kept_share`, or whose lost points that a rung may retry (`RETRIED`) hold a
  connected patch of at least `RobustOptions.min_lost_patch` points, climbs the whole ladder, and stops only when it
  keeps the share AND holds no such patch. Two lost points are connected when they lie within `CONNECT` lattice steps
  (the eight neighbours of a lattice point: a diagonal is 1.41 steps);
- any other photo with lost points that the run's own subset may retry (`LIGHT`: no convergence, not reached, or a
  poor match) gets the light climb: the "neighbours" and "relaxed acceptance" rungs at the run's own subset only, which
  cost no spatial resolution and no whole-image search, and it stops when no such point is left.
A rung keeps a point exactly as before (its flags, marks and stated sigma); only when the ladder is tried changes, so
a photo with no lost point is never touched, and the strict profile never comes here.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from kdic.status import Status

CONNECT = 1.5                       # lattice steps: the eight neighbours of a lattice point are connected
RETRIED = (Status.MAX_ITER, Status.DIVERGED, Status.NOT_REACHED, Status.REJECTED_NOISE, Status.FLAT,
           Status.SINGULAR, Status.DEGENERATE, Status.MASKED)          # the statuses some rung retries (ladder)
LIGHT = (Status.MAX_ITER, Status.DIVERGED, Status.NOT_REACHED, Status.REJECTED_NOISE)    # at the run's own subset


def lost(status: np.ndarray, which=RETRIED) -> np.ndarray:
    """The indices of the lost points of a photo whose status is one of `which`."""
    return np.flatnonzero(np.isin(status, [int(s) for s in which]))


def largest_patch(status: np.ndarray, xs: np.ndarray, ys: np.ndarray, step: float) -> int:
    """The number of points in the largest connected patch of lost points that a rung may retry (0: none)."""
    idx = lost(status)
    if idx.size <= 1:
        return int(idx.size)
    pairs = cKDTree(np.c_[xs[idx], ys[idx]]).query_pairs(CONNECT * step, output_type="ndarray")
    if pairs.size == 0:
        return 1
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(idx.size, idx.size))
    return int(np.bincount(connected_components(graph, directed=False)[1]).max())


class Goal:
    """The goal of the ladder of one photo (module docstring). `light`: the photo keeps the share and holds no
    patch, so only the light climb applies; `idle()`: nothing to try; `reached()`: the ladder may stop; `sizes`:
    the subset sizes its "neighbours" and "relaxed acceptance" rungs try."""

    def __init__(self, fr, c):
        self.fr, self.c = fr, c
        self.light = self._enough()
        self.sizes = c.sizes[:1] if self.light else c.sizes

    def _enough(self) -> bool:
        return (self.fr.kept_share() >= self.c.options.min_kept_share
                and largest_patch(self.fr.status, self.c.xs, self.c.ys, self.c.step) < self.c.options.min_lost_patch)

    def idle(self) -> bool:
        return self.light and lost(self.fr.status, LIGHT).size == 0

    def reached(self) -> bool:
        return lost(self.fr.status, LIGHT).size == 0 if self.light else self._enough()
