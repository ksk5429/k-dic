"""The relaxed rung's ZNCC floor for a point whose own subset straddles a measured light step (TRAIN9 unit
T9-SHADOW-F; lead ruling 294 (b) 2; D-173 "moving shadows", D-178b).

Provenance: written by the T9-SHADOW-F builder from lead ruling 294 (b) 2 ("the relaxed rung's floor is lowered only
for a point whose OWN subset straddles a measured light step: floor = relaxed_zncc_min x mean(L) / sqrt(mean(L^2)), L
the measured light-ratio samples over that point's subset ... never from the photo's percentiles, never below the
planner's bound, and never for a subset T9-OCCL's detection marks as covered"), the planner's and the critic's notes
(the unit's planning notes) and the unit's first print on K-DIC's own moving-shadow fixture
(kdic/tests/_t9_shadow_support.py). The identity is the zero-normalised
criterion's own algebra; numpy and scipy.spatial only, no third-party code.

Why. A shadow multiplies the light. A zero-mean texture f under a light field L correlates with L f at
mean(L) / sqrt(mean(L^2)) (`factor`; f and L independent over the subset): 1 under any uniform light, whatever its
level, (1 + rho) / sqrt(2 (1 + rho^2)) when half the subset lies in a shadow of light ratio rho, and so for every edge
position and edge shape. So the best possible match of a subset cut by a deep shadow's edge cannot reach the relaxed
rung's fixed floor (`RobustOptions.relaxed_zncc_min`, 0.90, a number about noise), and the rung refuses a correct
match. On the fixture's severe band (depth 0.85, the gate's 31 px and 11 px) 98 of the 99 values left lost after the
ladder were such refusals, every one on a subset that straddles the band's edge, 97 of them within 0.5 px of the
truth; none was a value given back by the rung's recheck.

The rule (`climb`, called by `robust.matching.light_step` from the ladder of one photo, after `ladder.climb`). Only on
a photo whose light changed (`robust.light_change`), and only when its ladder reached the relaxed rung at the run's own
subset: the points still lost that the rung may try are solved once more by that rung (`ladder.grow`) on a COPY of the
photo's frame with the floor at the lowest value the rule allows, `LOWEST` times the profile's floor. A point comes
back into the photo's frame only when all of this holds:
- the rung kept it on the copy as a relaxed point: converged, refused by the noise rule alone (so it carries
  KEPT_LOW_QUALITY and RETRY_USED and the rung's stated sigma, and enters no strict strain window);
- the measured light changes across its OWN subset by at least the light check's own threshold (`straddles`: the mean
  light of the subset's two halves, left and right or top and bottom, differs by `LightChange.threshold` of the
  subset's mean; the samples are `light_change.light_over`'s, read at the point's own solved displacement);
- its ZNCC is at least its own floor (`floor`): max(`LOWEST`, `factor` of those samples) times the profile's floor;
- T9-OCCL's detection finds nothing in front of its subset (`covered`): an occluder is not a light change;
- it lies within `agree_px` of the prediction of its neighbours in the photo's own frame (`_agreeing`: the values
  the photo already holds vouch first, then values that came back before it, and at the end each is checked once
  more against its final neighbours, as `ladder.recheck` checks a relaxed value).
Every other point of the copy is dropped with the copy: a point under uniform light, however dark, keeps the profile's
floor exactly, and so does a point under an object. A value that comes back states, beside the rung's sigma, its
distance from its final neighbours' prediction and that prediction's spread, in quadrature (`neighbours.widest`, as
`ladder.recheck` states them for a value taken from another solve). No value the photo's frame already holds is read
for writing: the run's own values and every value another rung kept are bit for bit what they were, so the count and
the bytes of the unmarked values of a run do not change. The rung's line in the photo's record is `NAME`.
No new free number: the profile's floor and agreement radius, the light check's threshold, T9-OCCL's own rule, and
`LOWEST`, the identity's value for half a subset in full darkness (rho 0), below which the planner's proposal never
went.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
from scipy.spatial import cKDTree

from kdic.core import foreign_detect, pixel_mask, recover
from kdic.robust import ladder, light_change, neighbours, patches
from kdic.status import Flag

LOWEST = 1.0 / math.sqrt(2.0)   # the identity at half a subset in full darkness: the lowest share of the floor
NAME = "relaxed acceptance at the floor of the light step"


def factor(light) -> float:
    """mean(L) / sqrt(mean(L^2)) over the finite samples of `light`: the ZNCC of a zero-mean texture with itself
    under the light field L (module docstring). 1.0 without a finite sample or with no light at all."""
    light = np.asarray(light, dtype=np.float64)
    light = light[np.isfinite(light)]
    square = float(np.mean(light ** 2)) if light.size else 0.0
    return float(np.mean(light)) / math.sqrt(square) if square > 0.0 else 1.0


def straddles(light, ox, oy, threshold: float) -> bool:
    """Whether the light samples `light` (N,) at the subset offsets (ox, oy) change across the subset by at least
    `threshold`: the mean light of its two halves, left and right or top and bottom (the middle line in neither),
    differs by that share of the subset's mean. False when under `pixel_mask.MIN_USABLE_SHARE` of the samples, or no
    sample of a half, are measured."""
    light = np.asarray(light, dtype=np.float64)
    seen = np.isfinite(light)
    if seen.mean() < pixel_mask.MIN_USABLE_SHARE:
        return False
    mean = float(light[seen].mean())
    for o in (np.asarray(ox), np.asarray(oy)):
        low, high = seen & (o < 0), seen & (o > 0)
        if low.any() and high.any() and mean > 0.0 \
                and abs(float(light[high].mean()) - float(light[low].mean())) >= threshold * mean:
            return True
    return False


def floor(light, ox, oy, threshold: float, base: float) -> float:
    """The relaxed rung's ZNCC floor of one subset with the light samples `light` at its offsets (ox, oy): `base`
    (the profile's, exactly) unless the light straddles a step there (`straddles`), then max(LOWEST, `factor`) x
    base."""
    return max(LOWEST, factor(light)) * base if straddles(light, ox, oy, threshold) else base


def covered(solver, images, xs, ys, q) -> np.ndarray:
    """bool (n,): T9-OCCL's detection (`core.foreign_detect`) finds something in front of the subset centred at
    (xs, ys) under the scaled guide-family warp q (`_predicted`), each subset on its own: a foreign region by its own
    map rule (`foreign_map`), or at least `pixel_mask.MIN_USABLE_SHARE` of the subset's pixels foreign (a subset
    mostly covered, which the map rule leaves undrawn). images: the grey images (reference, photo) as read
    (`LightChange.images`), which the detection reads with the pair's own left-out maps, since the ladder's pair of a
    changed photo is high-passed and an object's flat grey is gone from it; every subset counts as covered when they
    do not fit the pair (nothing can be checked)."""
    out = np.zeros(len(xs), dtype=bool)
    if images is None or any(np.shape(im) != tuple(solver.pair.shape) for im in images):
        return ~out
    pair = dataclasses.replace(solver.pair, reference=np.nan_to_num(images[0]), current=np.nan_to_num(images[1]))
    args = (pair, solver.geometry, solver.guide_basis)
    for i in range(len(xs)):
        one = (np.asarray(xs[i:i + 1]), np.asarray(ys[i:i + 1]), q[i:i + 1])
        share = float(foreign_detect.foreign_in_subsets(*args, *one)[0].mean())
        out[i] = share >= pixel_mask.MIN_USABLE_SHARE or bool(foreign_detect.foreign_map(*args, *one).any())
    return out


def _predicted(fr, c, solver, idx: np.ndarray) -> np.ndarray:
    """(n, 6) the scaled guide-family warps at the points idx that the nearest kept point of the frame `fr` predicts
    (its measured warp carried to the point, `PairSolver.transport`): the warp T9-OCCL's detection is made at
    (`core.foreign_pixels`, step 2), which an object in the subset has not bent as it may bend the point's own."""
    src = np.flatnonzero(fr.alive & np.isfinite(fr.u) & np.isfinite(fr.F).all(axis=(1, 2)))
    near = src[cKDTree(np.c_[c.xs[src], c.ys[src]]).query(np.c_[c.xs[idx], c.ys[idx]])[1]]
    q = recover._guide_q(fr.track(), near, solver.guide_basis, solver.geometry.scale)
    return solver.transport(q, c.xs[idx] - c.xs[near], c.ys[idx] - c.ys[near], into="guide")


def _floors(change, geometry, xs, ys, u, v, base: float) -> np.ndarray:
    """(n,) the floor of each point (x, y) displaced by (u, v), from the light measured over its own subset."""
    ox, oy = np.rint(geometry.dx).astype(np.int64), np.rint(geometry.dy).astype(np.int64)
    return np.array([floor(light_change.light_over(change, int(x), int(y), ox, oy, float(du), float(dv)), ox, oy,
                           change.threshold, base) for x, y, du, dv in zip(xs, ys, u, v)], dtype=np.float64)


def _write(fr, work, idx: np.ndarray) -> None:
    """Every array of the frame `work` at the points idx into the frame `fr`."""
    for f in dataclasses.fields(ladder.Frame):
        mine, theirs = getattr(fr, f.name), getattr(work, f.name)
        if theirs is None:
            continue
        if mine is None:                      # an array the rung made on the copy (`ambiguity.carry`'s from_mark)
            mine = np.zeros_like(theirs)
            setattr(fr, f.name, mine)
        mine[idx] = theirs[idx]


def _agreeing(fr, work, c, cand: np.ndarray) -> np.ndarray:
    """The points of `cand` (values in `work`) that lie within `agree_px` of their neighbours' prediction in the
    photo's own frame `fr` (`neighbours.predictions`): wave by wave, the values `fr` holds vouch first and the accepted
    ones vouch for the next wave; then, as `ladder.recheck` does, each accepted value is checked against its final
    neighbours until none leaves. `fr` is not changed (a copy is)."""
    radius, agree, out, left = c.options.neighbour_steps * c.step, c.options.agree_px, copy.deepcopy(fr), cand
    while left.size:
        pu, pv, n, _, _ = neighbours.predictions(out, c.xs, c.ys, left, radius)
        ok = (n > 0) & (np.hypot(work.u[left] - pu, work.v[left] - pv) <= agree)
        if not ok.any():
            break
        _write(out, work, left[ok])
        left = left[~ok]
    mine = np.setdiff1d(cand, left)
    while mine.size:
        pu, pv, n, _, _ = neighbours.predictions(out, c.xs, c.ys, mine, radius)
        bad = ~((n > 0) & (np.hypot(out.u[mine] - pu, out.v[mine] - pv) <= agree))
        if not bad.any():
            break
        out.status[mine[bad]] = fr.status[mine[bad]]        # lost again: it predicts for no one
        mine = mine[~bad]
    return mine


def climb(fr, c, change, tried: list, marks: list) -> int:
    """The rule of the module docstring on the frame `fr` of one photo after its ladder (`ladder.climb` with the
    `Climb` c, whose records are `tried`): the values that come back are written into `fr`, the rung's line into
    `tried` and its sentence into `marks`; returns how many came back. Nothing is read or happens on a photo whose
    light did not change (`change`), whose ladder did not reach the relaxed rung at the run's own subset, or that
    has no lost point the rung may try."""
    if change is None or not change.changed or change.means is None \
            or not any(t["rung"] == ladder.RELAXED and t["subset"] == c.size for t in tried) \
            or not patches.lost(fr.status, patches.LIGHT).size:
        return 0
    base = float(c.options.relaxed_zncc_min)
    work = copy.deepcopy(fr)
    low = dataclasses.replace(c, options=dataclasses.replace(c.options, relaxed_zncc_min=LOWEST * base))
    ladder.grow(work, None, low, c.size, True, ladder.RELAXED)
    new = np.flatnonzero(work.alive & ~fr.alive & ((work.flags & np.uint16(Flag.KEPT_LOW_QUALITY)) != 0))
    if new.size == 0:
        return 0
    solver = c.solver(c.size)
    floors = _floors(change, solver.geometry, c.xs[new], c.ys[new], work.u[new], work.v[new], base)
    at = (floors < base) & (work.zncc[new] >= floors)
    new, floors = new[at], floors[at]
    clear = ~covered(solver, change.images, c.xs[new], c.ys[new], _predicted(fr, c, solver, new))
    kept = _agreeing(fr, work, c, new[clear])
    if kept.size == 0:
        return 0
    _write(fr, work, kept)
    radius = c.options.neighbour_steps * c.step
    pu, pv, _, _, _ = neighbours.predictions(fr, c.xs, c.ys, kept, radius)
    wu, wv, _, wsu, wsv = neighbours.widest(fr, c.xs, c.ys, kept, radius, fr.u[kept], fr.v[kept])
    fr.sigma_u[kept] = np.sqrt(fr.sigma_u[kept] ** 2 + np.nan_to_num(wu) ** 2 + wsu ** 2)
    fr.sigma_v[kept] = np.sqrt(fr.sigma_v[kept] ** 2 + np.nan_to_num(wv) ** 2 + wsv ** 2)
    fr.agree[kept] = np.maximum(np.hypot(fr.u[kept] - pu, fr.v[kept] - pv), np.finfo(float).tiny)
    tried.append({"rung": ladder.RELAXED, "name": NAME, "subset": int(c.size), "gained": int(kept.size)})
    marks.append(sentence(int(kept.size), float(floors[clear][np.isin(new[clear], kept)].min()), base))
    return int(kept.size)


def sentence(kept: int, lowest: float, base: float) -> str:
    """The plain sentence of a photo with `kept` value(s) kept at the floor of the light step."""
    return (f"{kept} point(s) whose subset lies across the edge of the light change were kept with a warning mark at "
            f"a ZNCC under the usual {base:.2f} (each at or above its own floor, from {lowest:.2f}: the best match "
            "such a subset can reach under the light measured across it); their stated uncertainty is the relaxed "
            "rung's with their distance from their neighbours, and they enter no strict strain window")
