"""Per-pixel exclusion of foreign content in a subset, robust profile only (TRAIN9 unit T9-OCCL; gaps G3, G4; D-166b,
D-166e, D-167e).

Provenance: written by the T9-OCCL builder from TRAIN9_PLAN.md section 2 row G3 ("pixels whose residual against the
warped reference far exceeds the noise leave the correlation with weight 0, reusing D-166e's per-pixel machinery and
its MIN_USABLE_SHARE 0.5 rule ... so a subset half covered keeps its value with a mark") and the unit's diagnosis on
K-DIC's own fixtures (the unit's design note); the intensity fit and the robust spread are the
textbook forms (least squares on the kept pixels; a quantile of |r| with its Gaussian consistency factor); no
third-party code.

Something passing in front of the specimen (a hand, a tool, a cable) makes every point whose subset it partly covers
fail: the covered pixels match nothing in the reference, so the solver diverges or the noise-referenced acceptance
rejects the point (REJECTED_NOISE), although most of the subset still shows the specimen. `resolve`, called by
`core.frame_hooks.after_dense` under the robust profile before the masks step, solves such points again on the pixels
that still show the specimen, through D-166e's machinery for clipped pixels:
1. candidates: the attempted points the pair lost for a reason a foreign object causes (status REJECTED_NOISE; exit
   MAX_ITER, DIVERGED, SINGULAR) whose subset touches no pixel of the run's saturation maps (those are D-166e's: a
   series mask flags and never removes, `_on_saturation`); a kept point is never touched, so its values stay bit for
   bit;
2. a start: the warps of the nearest kept points of the pair (up to `NEIGHBOURS`, `PairSolver.transport`), the
   nearest one's as the first guess and the median of their predictions for the agreement check;
3. the foreign pixels of each candidate (`foreign_in_subsets`): at the warp, the residual of the current photo's own
   pixels under the subset (no interpolation of the current photo) against the reference spline sampled where the
   warp carries them back from (DETECT_ORDER), after a grey-level fit g = a f + b, started at
   a = 1, b = median(g - f), refined on the pixels kept so far; a pixel leaves when |r| > Z_FOREIGN times the
   subset's robust spread (the SPREAD_QUANTILE quantile of |r| over the kept pixels divided by its Gaussian value, so
   up to three quarters of foreign pixels cannot inflate it; on two photos of whole numbers never below
   `foreign_detect.spread_floor`, since a quarter of repeated greys would read as a spread of 0, unit T9-OCCL-G);
   the candidates are worked through in blocks (`foreign_detect.BLOCK_PIXELS`), so a photo's memory does not grow
   with its lost points; pixels already left out (D-166e's clip maps), outside
   the image, or carried back off the ROI's kept region of a truncated subset (`ImagePair.ref_out`, never usable:
   T9-EDGE Q2, lead ruling 283 (b)) are not counted as foreign; a subset whose kept pixels do not correlate with
   the reference (CORR_MIN: a flat object can win the fit) says nothing;
4. one map of the current photo (`foreign_map`): the union, over the candidates found foreign on less than
   `pixel_mask.MIN_USABLE_SHARE` of their pixels (of those off `ImagePair.ref_out`; a subset mostly covered cannot
   say which side is the specimen's, and is not kept anyway), of their foreign pixels, without regions under
   MIN_REGION_PX pixels (noise, not an object), closed by CLOSE_PX (a covered pixel whose grey equals the speckle
   it hides is still covered); filled before the prefilter (`pixel_mask.fill_clipped`) and widened by the tap reach
   exactly as D-166e's clip maps (`core.pair_prep`), joined to the pair's own `cur_clip`;
5. the candidates solved again from their start on that pair, PASSES times (each later pass finds the foreign pixels
   at the warp the pass before solved); a point is kept when the run's own acceptance passes, at least
   `pixel_mask.MIN_USABLE_SHARE` of its pixels remain (`pixel_mask.judge` with the joined map; the pixels on
   `ImagePair.ref_out` count as left out here, though not for the mark or the share, T9-EDGE Q2) and its displacement
   lies within the robust profile's agree_px (`robust.profile.OPTIONS`) of its neighbours' median prediction, and
   its solved subset still touches no pixel of the run's saturation maps (`_on_saturation` at the solved warp);
6. a kept point whose subset holds a left-out pixel carries its own warning mark Flag.OCCLUDED ("something in front";
   unit T9-OCCL-F, lead ruling 282 (b); never SATURATED, which says glare), one of `status.CHAIN_FLAGS`, so a total
   composed from it later in a chained reference stays marked; every kept point carries RETRY_USED, its share of
   left-out pixels, and the stated sigma of its kept pixels (`metrology.uncertainty` sums over the kept pixels);
   under adaptive subsets (RQ5) each point is solved again at the size its reported attempt used, so the run's size
   record and ADAPTED_SUBSET stay true (`_by_size`; T9-OCCL-F, after the three RQ5 record tests the phase-1 rule
   broke by solving at the run's size). `Outcome.merged` puts the shares into the
   masks step's arrays and takes the kept points out of its MASKED and SATURATED sets, and the frame hook leaves
   these points out of the level-1 tests, whose residual is the whole subset's, foreign pixels included.
Nothing happens without a candidate or without a kept neighbour, and with the compatibility switch
`Compat.float32_coefficients` (its pair rebuild reads the unfilled images).
The detection (steps 3 and 4: `foreign_in_subsets`, `foreign_map`, their helpers and constants) lives in
`core.foreign_detect` (moved there unchanged by unit T9-INT3, KR-155) and is imported back here.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from kdic.core import adaptive_subset, pixel_mask, screen
from kdic.core.foreign_detect import (  # noqa: F401  (moved there by T9-INT3, KR-155; read here as before)
    _GAUSS_Q, CLOSE_PX, CORR_MIN, DETECT_ORDER, FIT_ROUNDS, INVERSE_STEPS, MIN_REGION_PX, SPREAD_QUANTILE, Z_FOREIGN,
    _back, _cut, _detect, _off_kept, _warped, foreign_in_subsets, foreign_map)
from kdic.core.pairsolve import PairSolver
from kdic.robust import profile as robust_profile
from kdic.status import Flag, Status

NEIGHBOURS = 3            # kept points that predict a candidate's warp
PASSES = 2                # [prop] detection-solve rounds
_LOST_STATUS = (int(Status.REJECTED_NOISE),)
_LOST_EXIT = (int(Status.MAX_ITER), int(Status.DIVERGED), int(Status.SINGULAR))
MARK = Flag.OCCLUDED      # the register's warning bit "something in front" (T9-OCCL-F, lead ruling 282 (b))


@dataclass(frozen=True)
class Outcome:
    """What `resolve` did in one pair: resolved (P,) bool, the points it kept; flagged (P,) bool, those whose subset
    holds a left-out pixel; share (P,) float64, their share of left-out pixels (NaN elsewhere); record, the frame's
    counts (candidates, foreign_pixels in the map, kept)."""

    resolved: np.ndarray
    flagged: np.ndarray
    share: np.ndarray
    record: dict

    def merged(self, hit, flagged, share, masks: dict):
        """The masks step's (hit, flagged, share, masks) with this outcome: a kept point is neither MASKED nor
        flagged SATURATED (its mark is OCCLUDED, set by `resolve`; its solved subset touches no saturated pixel),
        carries its own share, and the masks items' counts follow."""
        r = self.resolved
        hit = np.asarray(hit, dtype=bool) & ~r
        flagged = np.asarray(flagged, dtype=bool) & ~r
        share = None if share is None else np.where(r, self.share, share)
        masks = {**masks, "masked_points": int(np.count_nonzero(hit))}
        if "flagged_points" in masks:
            masks["flagged_points"] = int(np.count_nonzero(flagged & ~hit))
        return hit, flagged, share, masks


def candidates(b) -> np.ndarray:
    """bool (n,): the attempted points of the batch the pair lost for a reason a foreign object causes."""
    return (np.isin(b.status, _LOST_STATUS) | np.isin(b.exit_reason, _LOST_EXIT)) & (b.exit_reason != Status.NOT_REACHED)


def _pair_with(pair, fmap: np.ndarray):
    """The pair with the foreign pixels left out as D-166e leaves out clipped pixels: the current photo's
    coefficients rebuilt with them (and the pair's own left-out pixels) filled, `cur_clip` joined with them widened by
    the tap reach."""
    own = None if pair.cur_clip is None else np.asarray(pair.cur_clip) != 0
    fill = fmap if own is None else (fmap | own)
    filled = pixel_mask.fill_clipped(np.asarray(pair.current, dtype=np.float64), fill)
    rebuilt = screen.ImagePair.build(pair.reference, filled, degree=pair.degree,
                                     tap_rule="compat" if pair.compat else "correct", full_scale=pair.full_scale)
    clip = np.asarray(pixel_mask._dilated(fmap, screen.tap_reach(pair.degree)))
    if own is not None:
        clip = np.maximum(clip, np.asarray(pair.cur_clip, dtype=np.uint8))
    clip = np.ascontiguousarray(clip, dtype=np.uint8)
    clip.setflags(write=False)
    return dataclasses.replace(pair, coeffs=rebuilt.coeffs, cur_clip=clip)


def _plain(solver) -> PairSolver:
    """The pair's solver at the run's own subset size: a plain `PairSolver` of the same fields (an adaptive
    solver's base fields are its size-S0 solver's)."""
    base = adaptive_subset.unwrap(solver)
    if type(base) is PairSolver:
        return base
    return PairSolver(**{f.name: getattr(base, f.name) for f in dataclasses.fields(PairSolver)})


def _guide_q(b, idx, basis, guide_basis) -> np.ndarray:
    """The kept points' scaled warps in the guide family's layout (affine terms), for `PairSolver.transport`."""
    out = np.zeros((idx.size, guide_basis.n_params))
    for name in guide_basis.param_names:
        out[:, guide_basis.param_names.index(name)] = b.q[idx, basis.param_names.index(name)]
    return out


def _starts(solver: PairSolver, b, todo: np.ndarray, parents: np.ndarray):
    """(q0 (n, n_p) the nearest kept point's transported warp, pred (n, 2) the median predicted (u, v))."""
    k = min(NEIGHBOURS, parents.size)
    tree = cKDTree(np.c_[b.xs[parents], b.ys[parents]])
    near = np.asarray(tree.query(np.c_[b.xs[todo], b.ys[todo]], k=k)[1]).reshape(todo.size, k)
    basis = solver.basis
    iu, iv = basis.param_names.index("u"), basis.param_names.index("v")
    preds, q0 = [], None
    for j in range(k):
        par = parents[near[:, j]]
        qp = _guide_q(b, par, basis, solver.guide_basis)
        q = solver.transport(qp, b.xs[todo] - b.xs[par], b.ys[todo] - b.ys[par], into="run")
        q0 = q if q0 is None else q0
        preds.append(np.c_[q[:, iu], q[:, iv]])
    return q0, np.median(np.stack(preds), axis=0)


def _on_saturation(solver: PairSolver, xs, ys, q) -> np.ndarray:
    """bool (n,): the subsets at (xs, ys) whose footprint at the scaled warps q, plus the interpolation's tap reach
    (`screen.tap_reach`: a saturated pixel that far away still enters the samples), touches a pixel of the run's
    saturation maps (`PairSolver.saturation`: the image's full scale, a raw file's map, the series' masks), whose
    pixels D-166e rules (`pixel_mask.judge`); the rule leaves them to it."""
    sat = tuple(None if m is None else np.asarray(m) != 0 for m in solver.saturation)
    if sat[0] is None and sat[1] is None:
        return np.zeros(np.size(xs), dtype=bool)
    basis, geometry = solver.basis, solver.geometry
    order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
    params = np.asarray(q, dtype=np.float64) / geometry.scale ** order
    return np.asarray(pixel_mask.saturated_points(xs.astype(np.int64), ys.astype(np.int64), geometry, *sat,
                                                  screen.tap_reach(solver.pair.degree), warp=(params, basis)),
                      dtype=bool)


def _merge(sol, idx: np.ndarray, b2, flagged: np.ndarray):
    """The pair's solution with the kept points idx reported from their solve b2: RETRY_USED, MARK where the subset
    holds a left-out pixel; ADAPTED_SUBSET stays as RQ5 set it (each point is solved at its recorded size,
    `_by_size`); a block b2 does not carry is NaN."""
    batch = sol.batch
    changes = {}
    for f in dataclasses.fields(batch):
        a, c = getattr(batch, f.name), getattr(b2, f.name)
        if f.name in ("xs", "ys"):
            continue
        new = np.array(a, copy=True)
        new[idx] = c if c.shape[1:] == a.shape[1:] else np.nan
        changes[f.name] = new
    flags = np.array(sol.flags, copy=True)
    flags[idx] |= np.uint16(Flag.RETRY_USED)
    flags[idx[flagged]] |= np.uint16(MARK)
    return dataclasses.replace(sol, batch=dataclasses.replace(batch, **changes), flags=flags)


def resolve(settings, solver, guide, sol):
    """(sol, outcome) for one pair (module docstring): the dense solution over all P points with the lost points
    the rule kept solved again, and the `Outcome` (None when nothing was tried). guide: the pair's guide (unused:
    the kept dense points predict, they are nearer than the guide nodes)."""
    del guide
    b = sol.batch
    pair = getattr(adaptive_subset.unwrap(solver), "pair", None)
    if pair is None or settings.compat.float32_coefficients:
        return sol, None
    lost = candidates(b)
    kept = (b.status == Status.CONVERGED) & np.all(np.isfinite(b.q), axis=1)
    todo, parents = np.flatnonzero(lost), np.flatnonzero(kept)
    if todo.size == 0 or parents.size == 0:
        return sol, None
    out, tried = sol, False
    resolved, fl, sh = np.zeros(b.n, bool), np.zeros(b.n, bool), np.full(b.n, np.nan)
    record = {"candidates": 0, "foreign_pixels": 0, "kept": 0}      # foreign_pixels: summed over the size groups
    for size_solver, group in _by_size(solver, b, todo):
        got = _resolve_group(size_solver, pair, b, group, parents)
        if got is None:
            continue
        tried = True
        idx, take, flagged, share, n_cand, n_px = got
        record = {"candidates": record["candidates"] + n_cand, "foreign_pixels": record["foreign_pixels"] + n_px,
                  "kept": record["kept"] + int(idx.size)}
        resolved[idx], fl[idx], sh[idx] = True, flagged, share
        if idx.size:
            out = _merge(out, idx, take, flagged)
    return (out, Outcome(resolved, fl, sh, record)) if tried else (sol, None)


def _by_size(solver, b, todo: np.ndarray) -> list[tuple[PairSolver, np.ndarray]]:
    """(plain solver, points of todo) per subset size. Under adaptive subsets (RQ5) each lost point is solved again
    at the size its reported attempt used (`AdaptivePairSolver.sizes_of`), so the run's size record and flag
    ADAPTED_SUBSET stay true of the value reported (a point at a size the ladder does not hold is left as it was);
    else every point at the run's own size."""
    plain = _plain(solver)
    base = adaptive_subset.unwrap(solver)
    if not isinstance(base, adaptive_subset.AdaptivePairSolver):
        return [(plain, todo)]
    solvers = {int(plain.geometry.size): plain, **{int(r.geometry.size): r for r in base._rungs}}
    sizes = np.asarray(base.sizes_of(b), dtype=np.int64)[todo]
    return [(solvers[int(s)], todo[sizes == s]) for s in np.unique(sizes) if int(s) in solvers]


def _resolve_group(base: PairSolver, pair, b, todo: np.ndarray, parents: np.ndarray):
    """Steps 2 to 5 of the module docstring for the lost points todo at the subset of `base`: None when none is left
    to try (all beside saturated pixels), else (idx, take, flagged, share, candidates, map pixels): the points kept,
    their rows of the solve, whether their subset holds a left-out pixel, their share of left-out pixels."""
    q0, pred = _starts(base, b, todo, parents)
    near = _on_saturation(base, b.xs[todo], b.ys[todo], q0)
    if near.any():                                  # saturated pixels are D-166e's (a series mask flags, never removes)
        todo, q0, pred = todo[~near], q0[~near], pred[~near]
        if todo.size == 0:
            return None
    xs, ys = b.xs[todo], b.ys[todo]
    start, b2, fmap, solver2 = q0, None, None, base
    for _ in range(PASSES):
        fmap = foreign_map(pair, base.geometry, base.basis, xs, ys, start)
        if not fmap.any():
            return np.zeros(0, np.int64), None, np.zeros(0, bool), np.zeros(0), int(todo.size), 0
        solver2 = dataclasses.replace(base, pair=_pair_with(pair, fmap))
        b2 = solver2.solve(xs, ys, start, uncertainty=True)
        conv = (b2.exit_reason == Status.CONVERGED) & np.all(np.isfinite(b2.q), axis=1)
        start = np.where(conv[:, None], b2.q, q0)
    clips = (solver2.pair.ref_clip, solver2.pair.cur_clip)
    masked, flagged, share = pixel_mask.judge(xs, ys, base.geometry, base.saturation, clips, (b2.params, base.basis))
    if solver2.pair.ref_out is not None:            # T9-EDGE Q2: pixels off the ROI's kept region are not usable
        left = (solver2.pair.clip_args()[0], solver2.pair.cur_clip)          # ref_clip with ref_out, as the kernels
        masked = np.asarray(masked, dtype=bool) | (1.0 - pixel_mask.pixel_share(
            xs, ys, base.geometry, *left, warp=(b2.params, base.basis)) < pixel_mask.MIN_USABLE_SHARE)
    iu, iv = base.basis.param_names.index("u"), base.basis.param_names.index("v")
    with np.errstate(invalid="ignore"):
        agree = np.hypot(b2.params[:, iu] - pred[:, 0], b2.params[:, iv] - pred[:, 1]) <= \
            robust_profile.OPTIONS.agree_px
    ok = (b2.status == Status.CONVERGED) & ~np.asarray(masked, dtype=bool) & agree
    if ok.any():                                    # still clear of saturated pixels where it solved (D-166e's)
        ok[ok] = ~_on_saturation(base, xs[ok], ys[ok], b2.q[ok])
    sel = np.flatnonzero(ok)
    take = type(b2)(**{f.name: getattr(b2, f.name)[sel] for f in dataclasses.fields(b2)})
    return (todo[sel], take, np.asarray(flagged, dtype=bool)[sel], np.asarray(share, dtype=np.float64)[sel],
            int(todo.size), int(np.count_nonzero(fmap)))
