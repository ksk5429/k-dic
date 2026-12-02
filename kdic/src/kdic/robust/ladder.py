"""The fallback ladder of one frame of a robust run (TRAIN8 unit RQ8 (b); D-166e, D-167).

Provenance: written by the RQ8 builder from D-166e ("i want robust and reliable results generation instead of
accuracy with poor result"), RQ3's `core.recover` (whose helpers and rule it uses: a point is re-acquired against
frame 0 from its kept neighbours' measured warp, and its chain restarts there) and the RQ5R review of 11 Nov 2026
(BLOCK B1: a kept low-quality point needs more than sqrt(znssd_ratio) on its sigma, and must not enter strain
unmarked); no third-party code.

A frame that keeps fewer than `RobustOptions.min_kept_share` of the run's points, or holds a connected patch of lost
points (`patches`, unit FIX-STATIC), climbs the rungs in this order, each trying only the points still lost, and stops
as soon as the share is reached and no such patch is left (a few lost points alone: rungs 1 and 5 at the run's
subset, `patches.Goal`):
1. "neighbours": at the run's own subset and acceptance, a lost point starts again from the measured warp of a kept
   point at most `reach_steps` lattice steps away (wave by wave, so the solved region grows and never jumps a gap),
   or from its own value in the frame before; a trusted start first (`neighbours.trusted_first`), and a point kept
   from a doubtful one states at least that start's floor or sigma (`ambiguity.carry`, unit SIGMA);
2. "larger subset": the same at each larger subset (`subset_factors`), which a flat, degenerate or more-than-half
   clipped subset needs; such a point carries Flag.ADAPTED_SUBSET;
3. "coarse search": when the frame still holds fewer than `coarse_below`, the whole-image seed search, the guide and
   the dense solve of the pair (frame 0, this frame) on its own (`robust.run.run_fresh`, KR-043), at the run's subset
   and the first larger one;
4. "reference update": RQ3's rule (2) inside the engine's chained loop (a frame below its share is solved again
   against the last good frame, then frame 0); this ladder reports it from the run's recovery record;
5. "relaxed acceptance": a point the solver converged but the noise-referenced rule rejected is kept when its ZNCC is
   at least `relaxed_zncc_min` and its displacement lies within `agree_px` of the median prediction of its kept
   neighbours (each predicts with its own measured gradient; the neighbours that passed the run's own rule alone,
   where there is one). It carries Flag.KEPT_LOW_QUALITY, its stated sigma is the predicted one scaled by
   sqrt(znssd_ratio) plus, in quadrature, its distance from that prediction, and it enters no strict strain window
   (`status.STRAIN_EXCLUDED_FLAGS`);
6. "coarse search, relaxed acceptance": rung 3 with the fixed ZNCC acceptance, when the frame is still nearly empty.
Every point a rung solves carries Flag.RETRY_USED, the rung's number in the `rung` array and its subset size in the
`subset` array. Never tried: OUT_OF_BOUNDS and NAN_INPUT (nothing to measure) and DISCONTINUITY (a jump is T8-DISC's
and is never healed by a retry, D-81a). At the end the relaxed points are checked once more against their final
neighbours, and one that no longer agrees, or has no kept neighbour left, is given back as REJECTED_NOISE.
A re-solved point keeps X1-CHAN's information bit REBUILT_CHANNELS when its subset holds a rebuilt superpixel (the
option on; `core.rebuilt_marks`), as the engine's own solve marks it (unit MERGE3B). Rungs 3 and 6 (`adopt`) also keep
the whole-image solve's OCCLUDED ("something in front", `core.foreign_pixels`; unit T9-SIGMA-F2, ruling 283 (b)).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from kdic.core import accept as acc
from kdic.core import rebuilt_marks, recover, seed_doubt
from kdic.core.reference import Track
from kdic.core.subset import SubsetGeometry
from kdic.robust import ambiguity, neighbours, patches
from kdic.robust.neighbours import predictions  # noqa: F401  (moved there unchanged, KR-155)
from kdic.status import CHAIN_FLAGS, Flag, Status

RUNGS = ("the run's own solve", "neighbours", "larger subset", "coarse search", "reference update",
         "relaxed acceptance", "coarse search, relaxed acceptance")
OWN, NEIGHBOURS, LARGER, COARSE, UPDATE, RELAXED, COARSE_RELAXED = range(7)
_NEW_GUESS = (Status.MAX_ITER, Status.DIVERGED, Status.NOT_REACHED)          # a new first guess can change these
_NEW_SUBSET = _NEW_GUESS + (Status.REJECTED_NOISE, Status.FLAT, Status.SINGULAR, Status.DEGENERATE, Status.MASKED)
_TERMS = ("u", "u_x", "u_y", "v", "v_x", "v_y")


@dataclass
class Frame:
    """The working arrays of one frame, (P,) each: what the result reports, and `rung`, `subset` (px), `agree`
    (px: a relaxed point's distance from its neighbours' prediction, NaN elsewhere) and `reason` (the status of
    a lost point's last failed attempt on the ladder, at the run's own subset when one was made; -1: none)."""

    status: np.ndarray
    flags: np.ndarray
    u: np.ndarray
    v: np.ndarray
    F: np.ndarray
    zncc: np.ndarray
    ratio: np.ndarray
    sigma_u: np.ndarray
    sigma_v: np.ndarray
    cov_uv: np.ndarray
    iterations: np.ndarray
    exit_reason: np.ndarray
    masked: np.ndarray
    share: np.ndarray
    rung: np.ndarray
    subset: np.ndarray
    agree: np.ndarray
    reason: np.ndarray
    params: np.ndarray | None = None
    gradient_cov: np.ndarray | None = None
    floor: np.ndarray | None = None     # FIX-SEED2: px, the doubt a value carries from an ambiguous photo (`ambiguity`)
    from_mark: np.ndarray | None = None  # SIGMA: bool, started from a start with a warning mark (`ambiguity.carry`)

    @property
    def alive(self) -> np.ndarray:
        return self.status == Status.CONVERGED

    def kept_share(self) -> float:
        return float(np.count_nonzero(self.alive) / self.status.size)

    def track(self) -> Track:
        """The frame as a `core.reference.Track` (kept points alive), for `core.recover`'s helpers."""
        return Track(u=self.u, v=self.v, F=self.F, var_u=self.sigma_u ** 2, var_v=self.sigma_v ** 2,
                     cov_uv=self.cov_uv, alive=self.alive, lost_at=np.where(self.alive, -1, 0),
                     marks=np.where(self.alive, self.flags & np.uint16(CHAIN_FLAGS), 0).astype(np.uint16))


def frame_of(result, f: int, size: int) -> Frame:
    """Frame f (0-based) of a solved result as working arrays; `size`: the run's subset."""
    copy = lambda a: np.array(a[f], copy=True)  # noqa: E731
    status = copy(result.status)
    big_f = np.stack([np.stack([1.0 + result.sf_dudx[f], result.sf_dudy[f]], -1),
                      np.stack([result.sf_dvdx[f], 1.0 + result.sf_dvdy[f]], -1)], 1)
    diag = result.blocks["diagnostics"]
    alive = status == Status.CONVERGED
    recovered = alive & ((result.flags[f] & np.uint16(Flag.RECOVERED)) != 0)
    return Frame(status, copy(result.flags), copy(result.u), copy(result.v), big_f, copy(result.zncc),
                 copy(result.znssd_ratio), copy(result.sigma_u), copy(result.sigma_v), copy(result.cov_uv),
                 copy(result.iterations), copy(diag["exit_reason"]), copy(diag["masks"]["saturated"]),
                 copy(diag["masks"]["saturated_share"]),
                 np.where(recovered, UPDATE, np.where(alive, OWN, -1)).astype(np.int8),
                 np.where(alive, size, 0).astype(np.int16), np.full(status.size, np.nan),
                 np.full(status.size, -1, dtype=np.int8),
                 None if result.params is None else copy(result.params),
                 None if result.gradient_cov is None else copy(result.gradient_cov))


@dataclass
class Climb:
    """What the ladder of one frame needs: the points, the lattice step, the run's subset, the options, the
    settings, `solver(size)` (the pair (frame 0, this frame) at a subset size, built once per size) and
    `fresh(size, relaxed)` (the pair's own whole-image solve, a 1-frame result, or the reason it failed)."""

    xs: np.ndarray
    ys: np.ndarray
    step: float
    size: int
    sizes: tuple[int, ...]
    options: object
    settings: object
    solver: object
    fresh: object


def strict_gate(settings, n_pixels: int) -> float | None:
    """The strictest threshold on znssd_ratio that the run's own noise-referenced rule applies (None: its rule is a
    fixed ZNCC): a point at or below it would pass that rule whatever its noise share."""
    rule = acc.resolve_rule(settings.acceptance, provisional=acc.uses_provisional_k_acc(settings),
                            noise_available=True, n_pixels=n_pixels)
    values = [k for k in (rule.k_acc, rule.k_acc_ungated) if k is not None]
    return min(values) if rule.rule == "noise_referenced" and values else None


# ------------------------------------------------------------------ agreement with the neighbours
def recheck(fr: Frame, c: Climb) -> int:
    """Give back every relaxed point that has no kept neighbour to agree with, or no longer lies within `agree_px`
    of its final neighbours' prediction (pass after pass, until none is left); returns how many. A relaxed point taken from a
    whole-image solve (`adopt`, agree 0) gets its distance from that prediction here, in `agree` and, in quadrature,
    in its stated sigma."""
    doubt, dropped = np.uint16(Flag.KEPT_LOW_QUALITY), 0
    for _ in range(fr.status.size):               # each pass but the last gives a point back, so it ends
        at = np.flatnonzero(fr.alive & ((fr.flags & doubt) != 0))
        pu, pv, n, su, sv = predictions(fr, c.xs, c.ys, at, c.options.neighbour_steps * c.step)
        far = np.hypot(fr.u[at] - pu, fr.v[at] - pv)
        bad = at[(n == 0) | (far > c.options.agree_px)]
        if bad.size == 0:
            new = fr.agree[at] == 0.0               # SIGMA: its sigma takes the widest of the three predictors
            wu, wv, _, wsu, wsv = neighbours.widest(fr, c.xs, c.ys, at[new], c.options.neighbour_steps * c.step,
                                                    fr.u[at[new]], fr.v[at[new]])
            fr.sigma_u[at[new]] = np.sqrt(fr.sigma_u[at[new]] ** 2 + np.nan_to_num(wu) ** 2 + wsu ** 2)
            fr.sigma_v[at[new]] = np.sqrt(fr.sigma_v[at[new]] ** 2 + np.nan_to_num(wv) ** 2 + wsv ** 2)
            fr.agree[at[new]] = np.maximum(far[new], np.finfo(float).tiny)
            break
        _lose(fr, bad, Status.REJECTED_NOISE)
        dropped += int(bad.size)
    return dropped


def _lose(fr: Frame, idx: np.ndarray, status: Status) -> None:
    fr.status[idx], fr.rung[idx], fr.subset[idx] = status, -1, 0
    fr.flags[idx] &= np.uint16(Flag.SATURATED)
    for a in (fr.u, fr.v, fr.zncc, fr.ratio, fr.sigma_u, fr.sigma_v, fr.cov_uv, fr.agree, fr.F):
        a[idx] = np.nan
    for a in (fr.params, fr.gradient_cov, fr.floor):
        if a is not None:
            a[idx] = np.nan


# ------------------------------------------------------------------ keeping a solved point
def _keep(fr: Frame, idx, b, basis, rung: int, size: int, base: int, flagged, share, doubt=None) -> None:
    """Write the batch rows b (already selected) at the points idx. doubt: None (the point passed the run's own
    rule), or (du, dv, su, sv): a relaxed point's distance from its neighbours' prediction and that prediction's
    spread, which both enter its stated sigma in quadrature; its cov_uv and its WG block take the variance factor
    max(1, znssd_ratio) that its sigma takes (the whole covariance of the solve, unit SIGMA4)."""
    col = lambda name: b.params[:, basis.param_names.index(name)]  # noqa: E731
    fr.u[idx], fr.v[idx] = col("u"), col("v")
    fr.F[idx] = np.stack([np.stack([1.0 + col("u_x"), col("u_y")], -1), np.stack([col("v_x"), 1.0 + col("v_y")], -1)], 1)
    su, sv, cuv = b.sigma_u, b.sigma_v, b.cov_uv
    flags = np.full(idx.size, int(Flag.RETRY_USED), dtype=np.uint16)
    flags[np.asarray(flagged, dtype=bool)] |= np.uint16(Flag.SATURATED)
    if size > base:
        flags |= np.uint16(Flag.ADAPTED_SUBSET)
    if doubt is not None:
        scale = np.where(np.isfinite(b.znssd_ratio), np.maximum(b.znssd_ratio, 1.0), 1.0)
        su = np.sqrt(np.where(np.isfinite(su), su ** 2 * scale, 0.0) + doubt[0] ** 2 + doubt[2] ** 2)
        sv = np.sqrt(np.where(np.isfinite(sv), sv ** 2 * scale, 0.0) + doubt[1] ** 2 + doubt[3] ** 2)
        cuv = cuv * scale
        flags |= np.uint16(Flag.KEPT_LOW_QUALITY)
        fr.agree[idx] = np.hypot(doubt[0], doubt[1])
    fr.sigma_u[idx], fr.sigma_v[idx], fr.cov_uv[idx] = su, sv, cuv
    fr.zncc[idx], fr.ratio[idx], fr.iterations[idx] = b.zncc, b.znssd_ratio, b.iterations
    fr.status[idx], fr.exit_reason[idx], fr.flags[idx] = Status.CONVERGED, b.exit_reason, flags
    fr.masked[idx], fr.share[idx], fr.rung[idx], fr.subset[idx] = False, share, rung, size
    if fr.params is not None:
        fr.params[idx] = b.params if b.params.shape[1] == fr.params.shape[1] else np.nan
    if fr.gradient_cov is not None:
        fr.gradient_cov[idx] = b.gradient_cov if b.gradient_cov.shape[1:] == (6, 6) else np.nan
        if doubt is not None:
            fr.gradient_cov[idx] = fr.gradient_cov[idx] * scale[:, None, None]


def _judge(fr: Frame, c: Climb, solver, child, b, relaxed: bool, rung: int, size: int, parent_pred=None) -> np.ndarray:
    """Keep what the batch b solved at the points `child`; returns bool (n,): kept. relaxed: also keep the points
    of rung 5 (module docstring); parent_pred: (pu, pv) the first guess's displacement, the prediction of a point
    without a kept neighbour in reach of the agreement radius."""
    masked, flagged, share = (np.asarray(a) for a in recover._judged(solver, b))
    rebuilt = rebuilt_marks.bits(solver, b)                   # X1-CHAN's information bit (MERGE3B; 0 when off)
    ok = np.asarray(b.accepted, dtype=bool) & ~masked.astype(bool)
    seen = child[(size == c.size) | (fr.reason[child] < 0)]          # the reason of a failed attempt
    fr.reason[seen] = np.where(masked.astype(bool), Status.MASKED, b.status)[np.isin(child, seen)]
    if ok.any():
        _keep(fr, child[ok], recover._take(b, ok), solver.basis, rung, size, c.size, flagged[ok], share[ok])
        fr.flags[child[ok]] |= rebuilt[ok]
    if not relaxed:
        return ok
    cand = (~ok & ~masked.astype(bool) & (np.asarray(b.exit_reason) == Status.CONVERGED)
            & (np.asarray(b.status) == Status.REJECTED_NOISE) & (b.zncc >= c.options.relaxed_zncc_min)
            & np.isfinite(b.params).all(axis=1))
    if not cand.any():
        return ok
    at = child[cand]
    pu, pv, n, su, sv = predictions(fr, c.xs, c.ys, at, c.options.neighbour_steps * c.step)
    if parent_pred is not None:
        pu, pv = np.where(n > 0, pu, parent_pred[0][cand]), np.where(n > 0, pv, parent_pred[1][cand])
    names = solver.basis.param_names
    du, dv = b.params[cand, names.index("u")] - pu, b.params[cand, names.index("v")] - pv
    agree = np.hypot(du, dv) <= c.options.agree_px                # NaN (no prediction at all): not kept
    if agree.any():
        sel = np.flatnonzero(cand)[agree]
        keep = np.zeros(cand.size, dtype=bool)
        keep[sel] = True
        cu, cv = b.params[cand, names.index("u")], b.params[cand, names.index("v")]
        wu, wv, _, wsu, wsv = neighbours.widest(fr, c.xs, c.ys, at, c.options.neighbour_steps * c.step, cu, cv)
        near = np.hypot(du, dv)                          # SIGMA: its sigma takes the widest disagreement; `agree`
        wide = np.isfinite(wu) & (np.hypot(wu, wv) > near)            # stays the distance that vouched for it
        du, dv, su, sv = np.where(wide, wu, du), np.where(wide, wv, dv), np.maximum(su, wsu), np.maximum(sv, wsv)
        _keep(fr, child[keep], recover._take(b, keep), solver.basis, rung, size, c.size, flagged[keep], share[keep],
              doubt=(du[agree], dv[agree], su[agree], sv[agree]))
        fr.agree[child[keep]] = near[agree]
        fr.flags[child[keep]] |= rebuilt[keep]
        ok = ok | keep
    return ok


# ------------------------------------------------------------------ rungs 1, 2 and 5: from kept neighbours
def grow(fr: Frame, prev: Frame | None, c: Climb, size: int, relaxed: bool, rung: int) -> int:
    """Solve the lost points of the rung's statuses at subset `size`, wave by wave from kept points in reach, then
    from their own value in the frame before (`prev`); returns how many were kept."""
    solver = seed_doubt.clip_judged(c.solver(size))          # G22c: the acceptance beside clipped pixels
    wanted = _NEW_SUBSET if size > c.size else (_NEW_GUESS + ((Status.REJECTED_NOISE,) if relaxed else ()))
    eligible = np.isin(fr.status, [int(s) for s in wanted])
    scale, guide = solver.geometry.scale, solver.guide_basis
    xy = np.c_[c.xs, c.ys]
    reach, ladder = c.options.reach_steps * c.step, 1 + c.settings.propagation.retry_ladder
    names = solver.basis.param_names
    gained, fresh, tried_prev = 0, fr.alive.copy(), False
    for _ in range(c.options.max_waves):
        todo = np.flatnonzero(eligible & ~fr.alive)
        if todo.size == 0:
            break
        track, new = fr.track(), []
        src = np.flatnonzero(fresh & fr.alive & np.isfinite(fr.u) & np.isfinite(fr.F).all(axis=(1, 2)))
        if src.size:
            k = min(ladder, src.size)
            dist, near = cKDTree(xy[src]).query(xy[todo], k=k, distance_upper_bound=reach)
            dist, near = neighbours.trusted_first(fr, src, dist.reshape(todo.size, k), near.reshape(todo.size, k))
            done = np.zeros(todo.size, dtype=bool)
            for r in range(k):
                sel = np.flatnonzero(~done & np.isfinite(dist[:, r]))
                if sel.size == 0:
                    continue
                parent, child = src[near[sel, r]], todo[sel]
                q0 = solver.transport(recover._guide_q(track, parent, guide, scale), c.xs[child] - c.xs[parent],
                                      c.ys[child] - c.ys[parent], into="run")
                first = (q0[:, names.index("u")], q0[:, names.index("v")])
                done[sel] = _judge(fr, c, solver, child, solver.solve(c.xs[child], c.ys[child], q0, uncertainty=True),
                                   relaxed, rung, size, parent_pred=first)
                ambiguity.carry(fr, fr, parent, child, done[sel])           # FIX-SEED2: the parent's doubt
            new = list(todo[done])
        if not tried_prev and prev is not None:                  # once: the point's own value in the frame before
            tried_prev = True
            child = np.flatnonzero(eligible & ~fr.alive & prev.alive & np.isfinite(prev.u))
            if child.size:
                q0 = solver.transport(recover._guide_q(prev.track(), child, guide, scale), np.zeros(child.size),
                                      np.zeros(child.size), into="run")
                kept = _judge(fr, c, solver, child, solver.solve(c.xs[child], c.ys[child], q0, uncertainty=True),
                              relaxed, rung, size)
                new += list(ambiguity.carry(fr, prev, child, child, kept))    # FIX-SEED2: the frame before's doubt
        if not new:
            break
        gained += len(new)
        fresh = np.zeros(fr.status.size, dtype=bool)
        fresh[np.asarray(new, dtype=np.int64)] = True
    return gained


# ------------------------------------------------------------------ rungs 3 and 6: the pair's own whole-image solve
def adopt(fr: Frame, c: Climb, res, size: int, relaxed: bool, rung: int) -> int:
    """Take the lost points that the 1-frame result `res` of the pair (frame 0, this frame) solved. relaxed: `res`
    was accepted by the fixed ZNCC; a point above the run's own strictest threshold is kept as a relaxed point."""
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(c.xs, c.ys))}
    to = np.array([index.get((int(x), int(y)), -1) for x, y in zip(res.x, res.y)], dtype=np.int64)
    ok = (to >= 0) & (res.status[0] == Status.CONVERGED)
    ok[ok] = ~fr.alive[to[ok]] & np.isin(fr.status[to[ok]], [int(s) for s in _NEW_SUBSET])
    j, idx = np.flatnonzero(ok), to[ok]
    if j.size == 0:
        return 0
    pixels = int(SubsetGeometry.from_settings(dataclasses.replace(c.settings.subset, size=size)).dx.size)
    gate = strict_gate(c.settings, pixels) if relaxed else None
    ratio = res.znssd_ratio[0][j]
    doubt = np.zeros(j.size, dtype=bool) if not relaxed else ~(np.isfinite(ratio) & (ratio <= (gate or -np.inf)))
    fr.u[idx], fr.v[idx], fr.zncc[idx], fr.ratio[idx] = res.u[0][j], res.v[0][j], res.zncc[0][j], ratio
    fr.F[idx] = np.stack([np.stack([1.0 + res.sf_dudx[0][j], res.sf_dudy[0][j]], -1),
                          np.stack([res.sf_dvdx[0][j], 1.0 + res.sf_dvdy[0][j]], -1)], 1)
    scale = np.where(doubt & np.isfinite(ratio), np.maximum(ratio, 1.0), 1.0)
    fr.sigma_u[idx] = res.sigma_u[0][j] * np.sqrt(scale)
    fr.sigma_v[idx] = res.sigma_v[0][j] * np.sqrt(scale)
    fr.cov_uv[idx], fr.iterations[idx] = res.cov_uv[0][j] * scale, res.iterations[0][j]
    flags = (res.flags[0][j] & np.uint16(Flag.SATURATED | Flag.GUIDE_FAR | Flag.REBUILT_CHANNELS | Flag.OCCLUDED)
             | np.uint16(Flag.RETRY_USED))           # REBUILT_CHANNELS: MERGE3B; OCCLUDED: T9-SIGMA-F2 (ruling 283 (b))
    flags |= np.uint16(Flag.ADAPTED_SUBSET if size > c.size else 0)
    flags[doubt] |= np.uint16(Flag.KEPT_LOW_QUALITY)
    fr.status[idx], fr.exit_reason[idx], fr.flags[idx] = Status.CONVERGED, Status.CONVERGED, flags
    fr.masked[idx], fr.rung[idx], fr.subset[idx] = False, rung, size
    fr.share[idx] = res.blocks["diagnostics"]["masks"]["saturated_share"][0][j]
    fr.agree[idx] = np.where(doubt, 0.0, np.nan)
    if fr.params is not None:
        p = None if res.params is None else res.params[0][j]
        fr.params[idx] = p if p is not None and p.shape[1] == fr.params.shape[1] else np.nan
    if fr.gradient_cov is not None:
        fr.gradient_cov[idx] = np.nan if res.gradient_cov is None else res.gradient_cov[0][j] * scale[:, None, None]
    return int(j.size)


# ------------------------------------------------------------------ the ladder of one frame
def climb(fr: Frame, prev: Frame | None, c: Climb) -> list[dict]:
    """Climb the ladder (module docstring) until its goal is reached (`patches.Goal`); returns one record per rung
    tried: {"rung", "name", "subset", "gained"} and "refused" when a whole-image solve could not start."""
    tried, goal = [], patches.Goal(fr, c)            # FIX-STATIC: the share, a lost patch, or the light climb

    def note(rung, size, gained, refused=None):
        tried.append({"rung": rung, "name": RUNGS[rung], "subset": int(size), "gained": int(gained),
                      **({"refused": refused} if refused else {})})
        return goal.reached()

    def neighbours(relaxed):
        for size in goal.sizes:
            rung = RELAXED if relaxed else (LARGER if size > c.size else NEIGHBOURS)
            if note(rung, size, grow(fr, prev, c, size, relaxed, rung)):
                return True
        return False

    def coarse(relaxed):
        rung = COARSE_RELAXED if relaxed else COARSE
        for size in c.sizes[:2]:                  # the run's subset and the first larger one
            res, why = c.fresh(size, relaxed)
            gained = 0 if res is None else adopt(fr, c, res, size, relaxed, rung)
            if gained:
                recheck(fr, c)
            if note(rung, size, gained, why) or fr.kept_share() >= c.options.coarse_below:
                break
        return goal.reached()

    if goal.idle():
        return tried
    done = neighbours(False)
    if not done and fr.kept_share() < c.options.coarse_below:
        done = coarse(False) or neighbours(False)
    if not done:
        done = neighbours(True)
    if not done and fr.kept_share() < c.options.coarse_below:
        done = coarse(True) or neighbours(True)
    dropped = recheck(fr, c)
    tried_lost = ~fr.alive & (fr.status == Status.NOT_REACHED) & (fr.reason > 0)
    fr.status[tried_lost] = fr.reason[tried_lost]             # tried and failed: its own reason, not "not reached"
    if dropped:
        tried.append({"rung": RELAXED, "name": "relaxed points given back (they left their neighbours)",
                      "subset": 0, "gained": -dropped})
    return tried
