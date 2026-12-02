"""After an ambiguous seed search at a frame after frame 1, the run goes on (TRAIN8 unit T8-NS item (a); D-166,
D-166b; KR-216; lead ruling 11 stays for frame 1).

Provenance: written by the TRAIN8 T8-NS builder from plans/train8/TRAIN8_PLAN.md section 2.2 (specification level)
and R8-CODE's finding S1 (an `AmbiguousSeed` at any frame stopped the run and left its folder half written); no
third-party code.

Before T8-NS, `core.field._seeds` re-raised `core.seed.AmbiguousSeed` at every frame, so one frame whose whole-image
seed search could not tell two places apart ended the series. Under the strict profile it still does, exactly so
(`tracked` gives None; `core.run_record.goes_on` is the unit's one switch, D-167a). Under the robust profile frame 1
is still refused (ruling 11: nothing has been measured yet that could tell the places apart), and at a later frame
`after_ambiguous` gives the frame's seeds and its run warning instead:

- Chained references (incremental, partitioned, leapfrog): the frame is solved from the tracked points, with no new
  seed search. The track itself tells the places apart: a guide node is where the last frame left it. Per ROI
  component the candidates are `find_seeds`' own (`candidates`: the given positions, else the texture tier and the
  spread tier), and each is refined by the pair's solver from the first guesses of `first_guesses`, then from the
  zero warp ("no motion since the reference"); the first accepted one seeds the component. Such a seed has method
  "track", `ambiguous` True (it rests on continuity, not on a unique match: a step of more than half a period of a
  repeated pattern would still be off by one period) and the uniqueness of the refused search. The guide and the
  dense points then follow as in any frame, and every point keeps the acceptance of ARCH 6.1.
- A single reference: the frame is refused. Every seed is a refused one, so the guide starts nothing and every point
  of the frame is NOT_REACHED with NaN (the path a frame without an accepted seed already takes, KR-042); the other
  frames are solved as before. A chained frame whose track gives no accepted seed is refused the same way.

Either way the frame gets one sentence in labels.warnings and one item in labels.frame_events
(`core.run_record.frame_note`), so nothing about it is silent.

`first_guesses(last, k, r)`: `last` is the frame loop's record of the frame before, (image index, reference index,
guide). When that frame had the same reference r, its guide's warps are r -> k - 1 at the same nodes: the first guess
of r -> k ("hold the last warp"). When both pairs are consecutive images (incremental), its warps are the last
increment: the first guess of the next one (constant velocity). Otherwise there is no first guess but the zero warp.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import run_record, seed
from kdic.core import seed_search as ss
from kdic.core.fieldtypes import Seed, raise_if_cancelled
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import GuideNodes
    from kdic.settings import AnalysisSettings

METHOD = "track"                                   # `fieldtypes.SEED_METHODS`: a seed refined from the track
RULE = "KR-216"


@dataclass(frozen=True, eq=False)
class Track:
    """What the frame loop gives `core.field._seeds` under the robust profile: the pair's `first_guesses`."""

    guesses: np.ndarray | None


def tracked(context, last, k: int, r: int) -> Track | None:
    """The `Track` of the pair (r, k) under the robust profile, None under the strict one (`run_record.goes_on`, the
    unit's one switch): with None, `core.field._seeds` raises an `AmbiguousSeed` at any frame, as before T8-NS."""
    return Track(first_guesses(last, k, r)) if run_record.goes_on(context) else None


def first_guesses(last, k: int, r: int) -> np.ndarray | None:
    """(nodes, 6) first-guess warps of the pair (r, k) from the frame before, NaN at nodes it did not accept; None
    when the frame before says nothing about this pair (module docstring). last: None or (k_last, r_last, guide)."""
    if last is None:
        return None
    k_last, r_last, g = last
    held = r_last == r                                         # r -> k - 1 is the first guess of r -> k
    steady = k_last - r_last == 1 and k - r == 1 and r == k_last     # the last increment, once more
    if not (held or steady):
        return None
    return np.where((np.asarray(g.status) == Status.CONVERGED)[:, None], np.asarray(g.q, dtype=np.float64), np.nan)


def candidates(solver, nodes: GuideNodes, seeding) -> list[list[int]]:
    """Per ROI component (component order) the candidate nodes in `find_seeds`' own order: the given positions
    snapped to the lattice, else the texture tier, then the spread tier."""
    valid = np.flatnonzero(nodes.valid & (nodes.component >= 0))
    n_comp = int(nodes.component.max()) + 1 if nodes.n and nodes.component.max() >= 0 else 0
    if n_comp == 0:
        return []
    snapped = seed._snap(nodes, valid, seeding.positions)
    scores = ss.texture_scores(solver.pair.tables.fx, solver.pair.tables.fy, solver.geometry, nodes.xs[valid],
                               nodes.ys[valid]) if valid.size else np.zeros(0)
    out = []
    for comp in range(n_comp):
        mine = nodes.component[valid] == comp
        given = [int(k) for k in snapped if nodes.component[k] == comp]
        out.append(given or [int(k) for tier in seed._tiers(nodes, valid[mine], scores[mine]) for k in tier])
    return out


def _refused(comp: int, uniqueness: float) -> Seed:
    nan = math.nan
    return Seed(-1, np.full(6, nan), nan, uniqueness, nan, "fft_zncc", comp, True, True)


def _track_seed(solver, nodes: GuideNodes, comp: int, mine: list[int], guesses, uniqueness: float, cancel) -> Seed:
    """The first candidate of `mine` the solver accepts from a tracked first guess or the zero warp, as a "track"
    seed; else the component's first failed attempt, refused (as `find_seeds` records a failed component)."""
    scale, first = solver.geometry.scale, None
    for node in mine:
        x, y = np.array([float(nodes.xs[node])]), np.array([float(nodes.ys[node])])
        tracked = [] if guesses is None or not np.all(np.isfinite(guesses[node])) else [guesses[node]]
        for q0 in (*tracked, np.zeros(6)):
            raise_if_cancelled(cancel)
            batch = solver.solve(x, y, np.asarray(q0, dtype=np.float64)[None, :], guide=True)
            q = np.asarray(batch.q[0], dtype=np.float64)
            angle = ss.warp_angle_deg(q, scale)
            made = Seed(int(node), q, float(batch.zncc[0]), uniqueness, 0.0 if math.isnan(angle) else angle, METHOD,
                        comp, True, not bool(batch.accepted[0]))
            if not made.refused:
                return made
            first = made if first is None else first
    return _refused(comp, uniqueness) if first is None else first


def after_ambiguous(exc: seed.AmbiguousSeed, solver, nodes: GuideNodes, settings: AnalysisSettings, *,
                    guesses=None, cancel=None) -> tuple[tuple[Seed, ...], run_record.FrameNote]:
    """The seeds and the run warning of frame `exc.frame` (> 1), whose seed search raised `exc` (module docstring).
    solver: the pair's solver (or `seed.Attempts` of it); guesses: `first_guesses` of the pair, or None."""
    frame, chained = int(exc.frame), settings.reference.mode != "single"
    n_comp = int(nodes.component.max()) + 1 if nodes.n and nodes.component.max() >= 0 else 0
    uniq = [exc.uniqueness if comp == exc.component else math.nan for comp in range(n_comp)]
    seeds: tuple[Seed, ...] = tuple(_refused(comp, uniq[comp]) for comp in range(n_comp))
    why = f"the seed search of this frame was ambiguous ({RULE}): {exc.cause}"
    if chained:
        per_comp = candidates(solver, nodes, settings.seeding)
        seeds = tuple(_track_seed(solver, nodes, comp, per_comp[comp], guesses, uniq[comp], cancel)
                      if per_comp[comp] else _refused(comp, uniq[comp]) for comp in range(n_comp))
        used = [s for s in seeds if not s.refused]
        if used:
            where = ", ".join(f"component {s.component} at node {s.node}" for s in used)
            text = (f"frame {frame} solved from the tracked points with no new seed ({where}): {why}. The points "
                    "of this frame rest on continuity with the frame before, not on a unique match; fix: place a "
                    "seed on a feature that occurs once (Seeding.positions) to remove the doubt")
            return seeds, run_record.frame_note(frame, "solved_from_track", RULE, "ambiguous seed", text)
        why += "; the tracked points gave no accepted seed either"
    text = (f"frame {frame} {run_record.FRAME_REFUSED}: {why}. Every point of this frame is NOT_REACHED and holds "
            "no value; the run went on with the other frames"
            + ("; in this chained reference the later frames have lost these points too (KR-051)" if chained else "")
            + "; fix: place a seed on a feature that occurs once (Seeding.positions), or leave this image out")
    return seeds, run_record.frame_note(frame, "refused", RULE, "ambiguous seed", text)
