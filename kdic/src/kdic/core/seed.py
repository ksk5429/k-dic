"""Seeding: one seed per ROI component by FFT-ZNCC with trial rotations, ORB/AKAZE fallback (plan S7; KR-042, KR-043,
KR-216; ARCH 6 row 12, 6.1-6.2).

Provenance: written by the S7 interface builder (step I0) from plans/S7_LAB_TRACKS.md sections 1-2 (specification
level), body by the S7 track A builder (internal modules core/seed_search.py and core/seed_features.py), the spread
tier by lane S7-SEED from lead ruling 64 (a); no third-party code. A signature change is the lead's, announced by
notes file. The given positions on the guide lattice (`_snap`, L3's rings `_neighbours`, `neighbour_note`) live in
core/seed_lattice.py and are imported back here (KR-155's 400-line limit; moved unchanged).

Rules (S7_LAB_TRACKS 2):
- Candidates per component (`GuideNodes.component`, valid nodes only): the nodes nearest to `Seeding.positions` that
  fall in the component (each position snaps to the nearest valid node, Chebyshev distance, ties by index; in the
  order given), else the automatic candidates in two tiers. The texture tier: descending min(sum f_x^2, sum f_y^2)
  over the subset, ties by node index, at most MAX_CANDIDATES [prop]. The spread tier (lead ruling 64 (a)), tried only
  when the texture tier and its feature retry give no accepted unique seed: the component's valid nodes binned into a
  SPREAD_CELLS x SPREAD_CELLS grid [prop] over their bounding box, each cell's best-textured node that is not a
  texture candidate, in the same order (`seed_search.spread_order`). Both tiers go through the same search, the same
  acceptance and the same uniqueness and second-match rules, so a structured change that defeats the most textured
  nodes (monitor moire on real a7 II frames, run wf_2a3cdc78-a0f) no longer empties a frame whose other nodes pass;
  no bar moves. Cost: at most MAX_CANDIDATES + SPREAD_CELLS^2 candidates per component, twice with a feature
  fallback. Given positions get no spread tier.
- Each candidate: FFT-ZNCC over the whole current image at the trial angles (core/seed_search.py), the integer peak
  and its rotation as the affine6 initial warp, refined and accepted by `solver.solve(..., guide=True)` (IC-GN or
  FA-GN, the ARCH 6.1 noise-referenced rule). The uniqueness ratio is always reported (KR-216). `ambiguous` = the
  ratio is below max(AMBIGUITY_RATIO, `Seeding.uniqueness_ratio`) (AMBIGUITY_RATIO 1.1 [prop] when the setting is
  None), or, for an accepted seed above it, a second match (S7 check 3, CW-3): the runner-up window of the winning
  trial (`seed_search.Match.second`), refined the same way, also passes the acceptance more than S // 2 px from the
  seed (Chebyshev distance of the refined translations: the footprint of the runner-up search itself). The integer
  peaks alone miss a repeat of the texture that sits nearer the integer grid than the true match, which then loses by
  its sub-pixel loss (14-15 % on the 3.3 px speckle of VD-SY-TR binned 2 x 2, check 3). A seed with a second match
  is refused at a ratio of AMBIGUITY_RATIO or more (the default) and is the flagged last resort below it or with
  None; its reported uniqueness stays the integer ratio. Cost: one more guide solve per accepted seed above the flag.
  An ambiguous seed never wins over a unique one (S7 review r1, CW-2): the remaining candidates, then the
  feature fallback, then the spread tier, are tried first, and the first accepted unique seed wins. When none exists
  (lead ruling 11 of plans/S7_LAB_TRACKS.md, KR-216 "refused as a possible false match"): the first accepted seed
  that is not refused (None: every accepted seed) is used, flagged ambiguous (`core.field` reports it at run level);
  else, when the solver accepted a seed that was refused as ambiguous, `AmbiguousSeed` is raised, a structured refusal
  (rule, cause, fix, next step) that `kdic.check_analysis` and `kdic.analyse` report. The default ratio is
  AMBIGUITY_RATIO, so by default an ambiguous seed refuses the run. Measured in the track A tests: a 4 x 4 repeated
  tile 1.0001; ordinary coarse speckle at S = 21 1.40; VD-SY-LOWC at S = 39 1.78-2.00.
- When no candidate of a tier gives an accepted unique seed and `Seeding.feature_fallback` is not "none", the
  feature estimate (core/seed_features.py, computed once per call with the seed `kdic.seeds.derive(job_key,
  "seed_features")`) gives the rotation, and the tier's candidates are searched again at that one angle (method "orb"
  or "akaze").
- Guide-neighbour fallback (D-92a item C, lead ruling 35 (c), L3): when that search finds no accepted unique seed,
  each given node the solver never accepted (in the order given) is followed by its eight guide-lattice neighbours
  (the frame-0 lattice of `GuideNodes.neighbours`, diagonals included with either propagation neighbourhood), valid
  in this pair and in the same component, in Chebyshev order from the position that snapped to it, ties by node
  index, without repeats; they are searched the same way (the trial angles, then the feature angle). It is the last
  stage, so a seed found today is found unchanged, and automatic candidates get no neighbours. `Seed.node` (the
  guide block's "node") names the node used, and `neighbour_note` the run's sentence (labels["warnings"]) naming the
  fallback and the given position (lead ruling 72 (f)); a diagonal is read directly from the lattice. For KR-042 (d)
  on VD-SY-LOWC at S = 39, where a seed's own node can stop at MAX_ITER and a neighbour converges (the D-92a judge's
  probe JL4; plans/logs/LOWC_C.md).
- A component whose candidates all fail the acceptance gets its first failed attempt, marked refused; a component
  without a valid node gets a refused seed with node -1 and NaN values. When every seed of a frame is refused, the
  field driver states it with `NoAcceptedSeed` (rule, cause with the exit reasons counted by `Attempts`, fix, next
  step; S7 seed test A9, lead ruling 6).
- `Seed.q` is the refined warp (NaN where the solver evaluated nothing), `zncc` the refined ZNCC, `angle_deg` the
  polar rotation of the refined warp (the trial angle when the warp is not finite). `cancel` is checked before every
  FFT trial and every refinement (SC-007).
- Route A (D-150a; lead rulings 173 (b), 190 (c)(2); T7-03): the FFT-ZNCC search, its uniqueness ratio and its
  runner-up use the seed window W = max(S, 21) px (`settings_solve.seed_window`), whatever the measurement subset S;
  the refinement, the acceptance and the second-match distance (more than S // 2 px) stay the run's own solver's at S,
  so the seed is a measurement at S. A node nearer the image border than W // 2 is searched from the window moved
  inside the image, its integer match carried back to the node by the trial rotation (`_start`). At S >= 21, W = S
  and nothing changes. The KR-216 refusal and the run's reports name W; the KR-042 refusal names W where W > S
  (S < 21) and keeps its pre-route-A words at S >= 21 (lead ruling 196).
- Rescue (unit T8-SEED; off unless `Seeding.rescue`): after all of the above, `core.seed_stretch`, `core.seed_doubt`.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import seed_doubt, seed_stretch, seed_features as sf, seed_search as ss
from kdic.core.fieldtypes import Seed, raise_if_cancelled
from kdic.core.seed_lattice import (  # noqa: F401 (moved, I10; _start: MERGE3A, KR-155)
    _cells, _neighbours, _origins, _snap, _start, neighbour_note,
)
from kdic.seeds import derive
from kdic.settings_solve import AMBIGUITY_RATIO, SEED_WINDOW_MIN, seed_window
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import GuideNodes
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import Seeding

neighbour_note = seed_doubt.with_note(neighbour_note)   # the frame's note also names a rescued seed (T8-SEED)
MAX_CANDIDATES = 8          # automatic candidates tried per component [prop]
SPREAD_CELLS = 4            # the spread tier: one node per cell of a 4 x 4 grid over the component [prop] (ruling 64)
FEATURE_ROUTINE = "seed_features"


class AmbiguousSeed(ValueError):
    """The structured refusal of lead ruling 11 (KR-216): every seed of ROI `component` that the solver accepted,
    after its other candidates and the feature fallback, was refused as ambiguous: its uniqueness is below `ratio`,
    or a second match passes the acceptance `rival` px away (S7 check 3, CW-3; the first such distance, None when every
    refusal was by the ratio; `by_ratio`: with a rival, some were refused by the ratio, and the cause names both).
    `uniqueness` is the best of them. So the field could be off by one period of a repeated pattern with every point
    converged. `frame` (1-based) is set by the field driver (`at`). `window`: the seed search window in px (route A,
    D-150a), named in the cause; None leaves it out. Fields: rule, cause, fix, next_step; str() is the one-line
    refusal."""

    rule = "KR-216"

    def __init__(self, component: int, uniqueness: float, ratio: float, frame: int | None = None, *,
                 rival: float | None = None, by_ratio: bool = False, window: int | None = None):
        self.component, self.uniqueness, self.ratio, self.frame = int(component), float(uniqueness), ratio, frame
        self.rival, self.by_ratio = None if rival is None else float(rival), bool(by_ratio)
        self.window = None if window is None else int(window)
        where = f"ROI component {self.component}" if frame is None else f"frame {frame}, ROI component {self.component}"
        why = (f", below uniqueness_ratio {ratio:g}" if self.rival is None else
               f", and a second place {self.rival:.3g} px away also passes the acceptance" if not self.by_ratio else
               f"; some below uniqueness_ratio {ratio:g}, the others with a second place that also passes the "
               f"acceptance, the first {self.rival:.3g} px away")
        searched = "" if self.window is None else f" in the {self.window} px seed search window"
        self.cause = (f"{where}: every seed the solver accepted is ambiguous{searched} (best uniqueness "
                      f"{self.uniqueness:.6g}{why}), so on a repeated pattern the field could be off by one period "
                      "with every point converged")
        lower = f"below {AMBIGUITY_RATIO}" if ratio >= AMBIGUITY_RATIO else "None"    # under a ratio below 1.1: None
        self.fix = (f"place the seed on a unique feature, or set uniqueness_ratio {lower} to accept an ambiguous "
                    "seed, flagged")
        self.next_step = ("add a seed position on unique texture (Seeding.positions) and check the analysis again; to "
                          "use this seed anyway, flagged, set uniqueness_ratio None and check the field for a "
                          "one-period offset")
        super().__init__(f"ambiguous seed ({self.rule}, lead ruling 11): {self.cause}; fix: {self.fix}; "
                         f"next step: {self.next_step}")

    def at(self, frame: int) -> AmbiguousSeed:
        """The same refusal, naming the frame."""
        return AmbiguousSeed(self.component, self.uniqueness, self.ratio, frame, rival=self.rival,
                             by_ratio=self.by_ratio, window=self.window)


class NoAcceptedSeed(ValueError):
    """No ROI component of frame `frame` has an accepted seed (KR-042; S7 seed test A9, lead ruling 6): every candidate
    failed the solver or the acceptance, so the frame can accept no point. `statuses` counts the final status (Status
    names) of the seed solves (`Attempts`); `whole_run`: the run can then accept nothing at all (frame 1 of a run with
    one frame, or of an incremental run). `series`: the run's reference mode; a later frame of an updated-reference
    series with no attempt at all has lost every guide track earlier, which no subset or pattern change helps
    (lead ruling 79 (c), CF-4). Fields rule, cause, fix, next_step; str() is the one-line refusal, which
    `kdic.check_analysis` returns and `kdic.analyse` raises before the run folder exists (whole_run); otherwise the
    field driver reports it as a run warning and in the FR-020 error."""

    rule = "KR-042"

    def __init__(self, frame: int, statuses, n_components: int, max_iter: int, *, whole_run: bool,
                 series: str = "single", window: int | None = None, subset: int | None = None, recovers=False):
        """window, subset: the seed search window and the subset of the attempts in px (route A, D-150a; lead ruling
        196 (c) GW-1). When the window is wider than the subset (S < 21) the cause names both and the fix says the
        window sets the seed's uniqueness; at W = S (S >= 21, or none given) the words are as before route A.
        recovers: D-166e's words (the robust profile brings lost points back; FIX-GATE), else KR-051 (b)'s."""
        self.frame, self.whole_run = int(frame), bool(whole_run)
        counts = dict(sorted((str(k), int(v)) for k, v in dict(statuses).items()))
        reasons = ", ".join(f"{k} {v}" for k, v in counts.items()) or "none"
        limit = f" (MAX_ITER: the iteration limit, max_iter {max_iter})" if "MAX_ITER" in counts else ""
        if series != "single" and self.frame > 1 and not counts:
            gone = (" and none was re-acquired against frame 0 (D-166e)" if recovers else      # FIX-GATE (D1)
                    ", and an updated-reference series never re-seeds a lost track (KR-051)")
            self.cause = (f"no seed was accepted ({self.rule}): every guide track was lost at an earlier frame{gone}, "
                          "so no point of this frame can be accepted")
            self.fix = ("remove the image that lost the tracks from the series, or analyse with a single reference; "
                        "a change of subset or pattern cannot help here")
            self.next_step = "find the first frame without valid points in the run's status, then analyse again"
            super().__init__(f"seeding: frame {self.frame}: {self.cause}; fix: {self.fix}; next step: {self.next_step}")
            return
        scope = "run" if whole_run else "frame" if recovers or series != "incremental" else "frame or any later frame"
        wider = window is not None and window > subset                 # below 21 px only; at S >= 21 W = S
        searched = (f" (searched with the {window} px seed search window and refined at the {subset} px subset)"
                    if wider else "")
        self.cause = (f"no seed was accepted ({self.rule}): {sum(counts.values())} attempt(s) in {n_components} ROI "
                      f"component(s), exit reasons {reasons}{limit}, so no point of this {scope} can be accepted"
                      f"{searched}")
        larger = (f"a subset larger than the {window} px seed search window raises the seed's uniqueness (up to "
                  f"{window} px the window sets it; D-150a), and a larger subset lowers its sigma" if wider else
                  "a larger subset raises the seed's uniqueness and lowers its sigma")
        self.fix = ("use a speckle pattern of higher contrast, or place the seed (Seeding.positions) on stronger "
                    f"texture; {larger}, but does not change convergence")
        if "MAX_ITER" in counts:
            self.fix += (f"; a max_iter above {max_iter} lets more low-contrast subsets converge but makes wrong "
                         "matches possible (lead ruling 6)")
        self.next_step = "check the speckle contrast and the subset size (k-dic advise), then check the analysis again"
        super().__init__(f"seeding: frame {self.frame}: {self.cause}; fix: {self.fix}; next step: {self.next_step}")


class Attempts:
    """A solver as `find_seeds` sees it: every solve is passed on unchanged and the final status of each solved point
    is counted (`statuses`, Status name -> n), so that a frame without an accepted seed names its exit reasons."""

    def __init__(self, solver) -> None:
        self._solver = solver
        self.statuses: Counter = Counter()
        self.accepted: set[tuple[int, int]] = set()          # centres (x, y) of the solves the solver accepted

    def __getattr__(self, name):
        return getattr(self._solver, name)

    def solve(self, xs, ys, q0, *, guide=False, uncertainty=False):
        batch = self._solver.solve(xs, ys, q0, guide=guide, uncertainty=uncertainty)
        self.statuses.update(Status(int(s)).name for s in np.asarray(batch.status).ravel().tolist())
        self.accepted.update((int(x), int(y)) for x, y, a in zip(xs, ys, np.asarray(batch.accepted).ravel()) if a)
        return batch


class _Pair:
    """What one find_seeds call shares across components: the prepared current image and the feature estimate.
    window: the search window, None for route A's max(S, 21) (compat's seed-records tries pass S; ruling 196 (b) Q4)."""

    def __init__(self, solver, seeding: Seeding, job_key: str, window: int | None = None):
        self.solver, self.seeding, self.job_key = solver, seeding, job_key
        self.size = int(solver.geometry.size)                   # S: the refinement's and the measurement's subset
        self.window = seed_window(self.size) if window is None else int(window)    # W (route A, D-150a)
        shape = np.shape(solver.pair.current)
        if self.window > self.size and min(shape) < self.window:      # at W = S: SearchImage.build's own refusal
            raise ValueError(f"the current image {shape} is smaller than the {self.window} x {self.window} seed "
                             f"search window (at least {SEED_WINDOW_MIN} px whatever the subset; D-150a)")
        self.image = ss.SearchImage.build(solver.pair.current, self.window)
        self.angles = ss.trial_angles(seeding.rotation_range_deg, seeding.rotation_step_deg)
        ratio = seeding.uniqueness_ratio
        self.flag = AMBIGUITY_RATIO if ratio is None else max(AMBIGUITY_RATIO, ratio)    # below it: ambiguous
        self.refuse = ratio                                                              # below it: refused
        self._feature = None
        self._feature_done = False

    def feature_angle(self) -> float | None:
        if not self._feature_done:
            pair = self.solver.pair
            self._feature = sf.estimate_rotation(pair.reference, pair.current, pair.full_scale,
                                                 method=self.seeding.feature_fallback,
                                                 rng_seed=derive(self.job_key, FEATURE_ROUTINE),
                                                 mask=self.solver.roi_mask)
            self._feature_done = True
        return None if self._feature is None else self._feature.angle_deg


def find_seeds(solver: PairSolver, nodes: GuideNodes, seeding: Seeding, *, job_key: str,
               cancel=None) -> tuple[Seed, ...]:
    """One `Seed` per ROI component of `nodes` (component order), for the pair `solver` holds.

    job_key: the run's job key (`kdic.seeds.local_job_key`), the root of the fallback's RNG seed (ARCH 9.4 D10).
    A component whose candidates all fail gets a seed with refused=True. Raises `AmbiguousSeed` when a component's
    only accepted seeds are below `seeding.uniqueness_ratio` (lead ruling 11), `Cancelled` when cancel is set.
    """
    _check(solver, seeding)
    raise_if_cancelled(cancel)
    valid = np.flatnonzero(nodes.valid & (nodes.component >= 0))
    n_comp = int(nodes.component.max()) + 1 if nodes.n and nodes.component.max() >= 0 else 0
    if n_comp == 0:
        return ()
    ctx = _Pair(solver, seeding, job_key)
    snapped = _snap(nodes, valid, seeding.positions)
    origin = _origins(nodes, valid, seeding.positions)
    scores = ss.texture_scores(solver.pair.tables.fx, solver.pair.tables.fy, solver.geometry,
                               nodes.xs[valid], nodes.ys[valid]) if valid.size else np.zeros(0)
    out = []
    for comp in range(n_comp):
        mine = nodes.component[valid] == comp
        given = [k for k in snapped if nodes.component[k] == comp]
        fallback = {k: origin[k] for k in given}
        out.append(_seed_component(ctx, nodes, comp, (given,) if given else _tiers(nodes, valid[mine], scores[mine]),
                                   fallback, cancel))
    return tuple(out)


def _tiers(nodes: GuideNodes, mine: np.ndarray, scores: np.ndarray) -> tuple[list[int], list[int]]:
    """The automatic candidates of one component (valid nodes `mine`, texture `scores`): the texture tier and the
    spread tier (lead ruling 64 (a))."""
    first = ss.candidate_order(scores, mine, MAX_CANDIDATES)
    spread = ss.spread_order(scores, mine, nodes.xs[mine], nodes.ys[mine], SPREAD_CELLS, exclude=first)
    return first.tolist(), spread.tolist()


def _check(solver, seeding: Seeding) -> None:
    if solver.guide_basis.family != "affine6":
        raise ValueError(f"seeds are affine6 warps; the guide family is {solver.guide_basis.family}")
    if seeding.feature_fallback != "none":
        sf.require(seeding.feature_fallback)                  # refused before any search (FR-018)


def _seed_component(ctx: _Pair, nodes: GuideNodes, comp: int, tiers: tuple[list[int], ...], fallback: dict,
                    cancel) -> Seed:
    if not tiers[0]:
        nan = math.nan
        return Seed(-1, np.full(6, nan), nan, nan, nan, "fft_zncc", comp, False, True)
    failed, last_resort, rival = [], None, None
    below, by_ratio = [], False                 # uniqueness of the accepted seeds refused as ambiguous; any by ratio
    for seed, accepted, second in seed_stretch.with_rescue(_with_neighbours(ctx, nodes, comp, tiers, fallback, cancel),
                                                           ctx, nodes, comp, tiers, cancel):
        if accepted and not seed.ambiguous:
            return seed_stretch.after(seed, below)      # the first accepted unique seed (rescued: marked, MERGE3A)
        if accepted and not seed.refused:
            if last_resort is None:
                last_resort = seed              # ambiguous, not refused: flagged (review r1, CW-2)
        elif accepted:
            below.append(seed.uniqueness)
            rival = second if rival is None else rival
            by_ratio = by_ratio or second is None
        else:
            failed.append(seed)
    if last_resort is not None:
        return last_resort
    if below:
        raise AmbiguousSeed(comp, max(below), ctx.refuse, rival=rival, by_ratio=by_ratio,    # lead ruling 11
                            window=ctx.window)
    return seed_doubt.doubtful(ctx, nodes, failed, cancel) or (failed[0] if failed else None)   # T8-SEED (c)


def _with_neighbours(ctx: _Pair, nodes: GuideNodes, comp: int, tiers: tuple[list[int], ...], fallback: dict,
                     cancel):
    """`_attempts` of each tier's candidates in order, then (L3) of the guide neighbours of each given node in
    `fallback` (node -> its position) that the solver accepted at none of its attempts, in the order given, without
    repeats. Given nodes form the one tier, so the neighbours follow them; automatic tiers have no fallback."""
    taken = set()
    candidates = [k for tier in tiers for k in tier]
    for item in (a for tier in tiers if tier for a in _attempts(ctx, nodes, comp, tier, cancel)):
        if item[1]:
            taken.add(item[0].node)
        yield item
    ring: list[int] = []
    for k in candidates:
        if k in fallback and k not in taken:
            ring += [n for n in _neighbours(nodes, k, fallback[k]) if n not in candidates and n not in ring]
    if ring:
        yield from _attempts(ctx, nodes, comp, ring, cancel)


def _attempts(ctx: _Pair, nodes: GuideNodes, comp: int, candidates: list[int], cancel):
    """(seed, accepted by the solver, second-match distance or None) of each attempt of one tier in order: every
    candidate at the trial angles, then, with a feature fallback, every candidate again at the feature angle
    (estimated on first use, once per call)."""
    for node in candidates:
        yield _attempt(ctx, nodes, node, comp, ctx.angles, "fft_zncc", cancel)
    method = ctx.seeding.feature_fallback
    if method == "none":
        return
    raise_if_cancelled(cancel)
    angle = ctx.feature_angle()
    if angle is not None:
        for node in candidates:
            yield _attempt(ctx, nodes, node, comp, (angle,), method, cancel)


def _attempt(ctx: _Pair, nodes: GuideNodes, node: int, comp: int, angles, method: str,
             cancel) -> tuple[Seed, bool, float | None]:
    solver = ctx.solver
    x, y = int(nodes.xs[node]), int(nodes.ys[node])
    cx, cy = _centre(ctx, x, y)
    match = ss.search(ctx.image, solver.pair.reference, cx, cy, ctx.window, angles, degree=solver.pair.degree,
                      cancel=cancel)
    scale = solver.geometry.scale
    q0 = _start(match.x, match.y, cx, cy, x, y, match.angle_deg, scale)
    raise_if_cancelled(cancel)
    batch = solver.solve(np.array([float(x)]), np.array([float(y)]), q0[None, :], guide=True)
    q = np.asarray(batch.q[0], dtype=np.float64)
    angle = ss.warp_angle_deg(q, scale)
    accepted = bool(batch.accepted[0])
    ambiguous = match.uniqueness < ctx.flag
    rival = _second_match(ctx, x, y, (cx, cy), q, match, cancel) if accepted and not ambiguous else None
    refused = not accepted or (ctx.refuse is not None and (match.uniqueness < ctx.refuse or
                                                           (rival is not None and ctx.refuse >= AMBIGUITY_RATIO)))
    return Seed(node, q, float(batch.zncc[0]), match.uniqueness, match.angle_deg if math.isnan(angle) else angle,
                method, comp, bool(ambiguous or rival is not None), bool(refused)), accepted, rival


def _centre(ctx: _Pair, x: int, y: int) -> tuple[int, int]:
    """The centre of node (x, y)'s seed search window: the node, moved inside the image when its W x W window would
    leave it (route A; never at W = S, where every guide node has full subset support)."""
    half = ctx.window // 2
    h, w = np.shape(ctx.solver.pair.current)
    return min(max(x, half), w - 1 - half), min(max(y, half), h - 1 - half)


def _second_match(ctx: _Pair, x: int, y: int, centre: tuple[int, int], q: np.ndarray, match,
                  cancel) -> float | None:
    """The runner-up window of the winning trial (of the window centred at `centre`), refined like the seed at node
    (x, y): the Chebyshev distance (px) of the refined translations when it also passes the acceptance outside the
    S x S footprint of the seed, else None (CW-3)."""
    if match.second is None:
        return None
    raise_if_cancelled(cancel)
    q0 = _start(match.second[0], match.second[1], centre[0], centre[1], x, y, match.angle_deg,
                ctx.solver.geometry.scale)
    batch = ctx.solver.solve(np.array([float(x)]), np.array([float(y)]), q0[None, :], guide=True)
    if not bool(batch.accepted[0]):
        return None
    other = np.asarray(batch.q[0], dtype=np.float64)
    distance = max(abs(float(other[0] - q[0])), abs(float(other[3] - q[3])))
    return distance if distance > ctx.size // 2 else None
