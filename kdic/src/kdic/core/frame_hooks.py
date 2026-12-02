"""The per-frame hook of the frame loop: saturation exclusion, then discontinuity detection (plan S7b section 1,
"Order inside after_dense", "Chained modes", "Status precedence"; section 2, I0 item 4; STAGE_B_SEAMS F4).

Provenance: written by the S7b I0 agent from plans/S7B_TRACKS.md sections 1-2 (rules 1, 2, 7; W-13, W-R3-6)
(specification level); no third-party code. Written complete at I0; no track edits it (the integrator's); a
signature change is the lead's.

`after_dense` runs between `field._scatter` and `reference.compose` for every frame and dispatches, in this order:
(1) track M, loosened by D-166e under the robust profile only (unit FIX-GATE, ruling 240 D1; under the strict profile
`_masks_strict`, 998e21cb's rule: an attempted point whose reference or final warped footprint plus the exclusion
margin touches a saturated pixel is MASKED with flag SATURATED, and so is a guide node it hits): of every point the
dense solver attempted in this pair (exit reason other than NOT_REACHED: a point lost at an earlier frame, or
without an accepted guide node, has no subset in this pair), one
with fewer than `pixel_mask.MIN_USABLE_SHARE` of its subset's pixels off the left-out pixels (clipped pixels and
their interpolation reach, `ImagePair.ref_clip` and `cur_clip`, which the solvers gave weight 0; reference
footprint or final warped footprint) gets MASKED with flag SATURATED, whatever its solver status; one whose subset
holds a saturated or left-out pixel but keeps enough pixels keeps its status and values with flag SATURATED; every
attempted point gets its share of such pixels ("saturated_share", `pixel_mask.judge`); no margin around
saturated pixels; (2) M marks MASKED the guide nodes with too few usable pixels, so they never predict; (3) track D:
the residual of every point, then the level-1 tests, whose flags count only at points whose solver exit reason is
converged (status CONVERGED or REJECTED_NOISE) and that M did not mask; a firing test sets DISCONTINUITY and the
status before it is kept. MASKED therefore stands over DISCONTINUITY and a MASKED point is never DISCONTINUITY; a
kept point with flag SATURATED is judged like any other and may be DISCONTINUITY with its flag (D-166e). The
returned solution is built with `dataclasses.replace`, so other lanes' optional fields survive, and every per-point
float array of its batch is NaN at a withheld point (DISCONTINUITY, or MASKED with SATURATED), so `compose` loses it
and it never becomes the next frame's centre or prior (KR-051 (b)). Every threshold is a function of the settings
and the frame-0 ROI only (rule 1): the frame loop passes `roi_pixels`.

TRAIN8 unit T8-DISC (D-166b, D-167c), off in the strict profile, which is the paragraph above to the bit: under
`Discontinuity.budget` test (a)'s bound is multiplied by the factor the guide nodes around the point show
(`core.discontinuity_budget.apply`), a function of the settings, the ROI and the pair's guide only; under
`Discontinuity.keep` a point a test fires at is not withheld: it keeps its values with status CONVERGED, Flag.JUMP
and a sigma grown by the jump's reach (`core.discontinuity_budget.mark`), stays out of strain
(`status.STRAIN_EXCLUDED_FLAGS`) and, in the chained modes, stays alive with its mark
(`core.reference.chain_marks`); MASKED still stands over it.
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import (adaptive_recover, discontinuity, discontinuity_budget, field, foreign_pixels, frame_context,
                       pixel_mask, rebuilt_marks, residual)
from kdic.status import Flag, Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import DenseSolution, Guide, SolvedBatch
    from kdic.core.frame_context import FrameContext
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import AnalysisSettings

_JUDGED = (int(Status.CONVERGED), int(Status.REJECTED_NOISE))   # the statuses D judges (status precedence)


def nan_at(batch: SolvedBatch, withheld: np.ndarray, status: np.ndarray) -> SolvedBatch:
    """The batch with `status` and NaN in every per-point float array (first axis n) at the withheld points; the
    subset centres xs, ys keep their values."""
    changes = {"status": status}
    n = batch.n
    for f in dataclasses.fields(batch):
        a = getattr(batch, f.name)
        if f.name in ("xs", "ys") or not isinstance(a, np.ndarray) or a.dtype.kind != "f" or a.shape[:1] != (n,):
            continue
        b = np.array(a, copy=True)
        b[withheld] = np.nan
        changes[f.name] = b
    return dataclasses.replace(batch, **changes)


def _masks(settings: AnalysisSettings, solver: PairSolver, guide: Guide, b: SolvedBatch):
    """Track M's part (D-166e): the masked points, the flagged points (MASKED or kept), each point's share of
    saturated pixels (NaN where not attempted), the guide whose masked nodes are MASKED, and the frame's mask
    items."""
    maps = tuple(getattr(solver, "saturation", (None, None)))    # S7's fake solvers carry no maps
    pair = getattr(solver, "pair", None)
    clips = (getattr(pair, "ref_clip", None), getattr(pair, "cur_clip", None))
    w = pixel_mask.load_w_max()
    margin = int(pixel_mask.exclusion_margin(settings.interpolant.degree, w.w_max))
    attempted = b.exit_reason != Status.NOT_REACHED
    hit, flagged, node_hit = np.zeros(b.n, bool), np.zeros(b.n, bool), np.zeros(guide.nodes.n, bool)
    share = np.where(attempted, 0.0, np.nan)
    if any(m is not None for m in maps + clips):
        hit, flagged, sh = adaptive_recover.judge(solver, b, maps, clips)     # each point on the subset that solved it
        hit, flagged, share = hit & attempted, flagged & attempted, np.where(attempted, sh, np.nan)
        gb = field._guide_batch(guide, solver.guide_basis, solver.geometry.scale)
        node_hit = pixel_mask.judge(gb.xs, gb.ys, solver.geometry, maps, clips, (gb.params, solver.guide_basis))[0]
    usable = guide if not node_hit.any() else dataclasses.replace(
        guide, status=np.where(node_hit, Status.MASKED, guide.status).astype(np.int8))
    sources = tuple(getattr(solver, "saturation_sources", ((), ())))
    items = {"state": w.state, "basis": w.basis, "w_max": w.w_max, "exclusion_margin_px": margin,
             "min_usable_share": pixel_mask.MIN_USABLE_SHARE,
             "saturated_pixels": {side: None if m is None else int(np.count_nonzero(m))
                                  for side, m in zip(("reference", "current"), maps)},
             "excluded_pixels": {side: None if m is None else int(np.count_nonzero(m))   # clipped + reach
                                 for side, m in zip(("reference", "current"), clips)},
             "sources": {"reference": list(sources[0]), "current": list(sources[1])},
             "masked_points": int(np.count_nonzero(hit)), "flagged_points": int(np.count_nonzero(flagged & ~hit)),
             "masked_guide_nodes": int(np.count_nonzero(node_hit))}
    return hit, flagged, share, usable, items


def _masks_strict(settings: AnalysisSettings, solver: PairSolver, guide: Guide, b: SolvedBatch):
    """Track M's part under the strict profile, lane/aud2-engine 998e21cb's rule (D-75c, rule 7; FIX-GATE, ruling
    240 D1): every attempted point whose reference footprint, or final warped footprint, plus the exclusion margin
    touches a saturated pixel is MASKED, and so is every guide node the rule hits; (hit, hit, None, guide, items), in
    `_masks`'s order (no per-point share; the items are 998e21cb's)."""
    maps = tuple(getattr(solver, "saturation", (None, None)))    # S7's fake solvers carry no maps
    w = pixel_mask.load_w_max()
    margin = int(pixel_mask.exclusion_margin(settings.interpolant.degree, w.w_max))
    hit, node_hit = np.zeros(b.n, bool), np.zeros(guide.nodes.n, bool)
    if maps[0] is not None or maps[1] is not None:
        attempted = b.exit_reason != Status.NOT_REACHED
        hit = np.asarray(pixel_mask.saturated_points(b.xs, b.ys, solver.geometry, *maps, margin,
                                                     warp=(b.params, solver.basis)), dtype=bool) & attempted
        gb = field._guide_batch(guide, solver.guide_basis, solver.geometry.scale)
        node_hit = np.asarray(pixel_mask.saturated_points(gb.xs, gb.ys, solver.geometry, *maps, margin,
                                                          warp=(gb.params, solver.guide_basis)), dtype=bool)
    usable = guide if not node_hit.any() else dataclasses.replace(
        guide, status=np.where(node_hit, Status.MASKED, guide.status).astype(np.int8))
    sources = tuple(getattr(solver, "saturation_sources", ((), ())))
    items = {"state": w.state, "basis": w.basis, "w_max": w.w_max, "exclusion_margin_px": margin,
             "saturated_pixels": {side: None if m is None else int(np.count_nonzero(m))
                                  for side, m in zip(("reference", "current"), maps)},
             "sources": {"reference": list(sources[0]), "current": list(sources[1])},
             "masked_points": int(np.count_nonzero(hit)), "masked_guide_nodes": int(np.count_nonzero(node_hit))}
    return hit, hit, None, usable, items


def after_dense(settings: AnalysisSettings, frame: int, solver: PairSolver, guide: Guide, sol: DenseSolution,
                context: FrameContext, *, roi_pixels: int | None = None) -> tuple[DenseSolution, dict]:
    """(solution, items) of frame `frame` (1-based). sol: the frame's dense solution over all P points (after
    `field._scatter`); roi_pixels: N_px of the run's frame-0 ROI (None: the solver's ROI, else the whole image).
    items: "residual_norm" float64 (P,), "tests" uint8 (P,) (bits of `discontinuity.TEST_BITS`), "prior_status" int8
    (P,), "saturated" bool (P,) (MASKED by saturation), "saturated_share" float64 (P,) (each attempted point's share
    of saturated pixels, NaN elsewhere; D-166e), "residual_field" (H, W) or None (`context.residual_field`), and the
    block items "discontinuity" (with "budget" under `Discontinuity.budget` and "kept", the points kept with
    Flag.JUMP, under `Discontinuity.keep`; T8-DISC) and "masks" of the frame."""
    if roi_pixels is None:
        roi = getattr(solver, "roi_mask", None)
        roi_pixels = int(np.count_nonzero(roi)) if roi is not None else int(np.prod(solver.shape))
    foreign = None
    if frame_context.loosened(context):           # T9-OCCL (G3, G4): foreign pixels leave lost subsets; robust only
        sol, foreign = foreign_pixels.resolve(settings, solver, guide, sol)
    b = sol.batch
    masks_of = _masks if frame_context.loosened(context) else _masks_strict     # D-166e: robust only (FIX-GATE)
    hit, flagged, share, usable, masks = masks_of(settings, solver, guide, b)
    if foreign is not None:
        hit, flagged, share, masks = foreign.merged(hit, flagged, share, masks)
    norm = np.asarray(residual.residual_norm(solver, b), dtype=np.float64)
    rule = discontinuity.load_rule(settings)
    alpha_test, z = discontinuity.test_level(rule, roi_pixels, discontinuity.N_TESTS)
    bound = discontinuity.field_bound(rule, roi_pixels, b.n)
    ran = dict(discontinuity.tests_run(rule, solver))
    pred = discontinuity.guide_predictors(usable, solver)
    factor, robust, nodes = discontinuity_budget.apply(settings, usable, solver, b, ran["a"] == "run")   # T8-DISC
    if factor is not None:
        pred = dataclasses.replace(pred, budget=factor)
    flag, tests, prior = discontinuity.point_tests(sol, norm, pred, rule, z)
    judged = (b.exit_reason == Status.CONVERGED) & np.isin(b.status, _JUDGED) & ~hit
    if foreign is not None:                       # their residual is the whole subset's, foreign pixels included
        judged &= ~foreign.resolved
    flag = np.asarray(flag, dtype=bool) & judged
    tests = np.where(judged, np.asarray(tests, dtype=np.uint8), np.uint8(0)).astype(np.uint8)
    prior = np.where(flag, np.asarray(prior, dtype=np.int8), b.status).astype(np.int8)
    # lead ruling 123 (a): where the own-node rule spared an accepted point because the guide never spread near it
    spread = discontinuity.sides_mod.guide_not_spread(pred, b, judged & (b.status == Status.CONVERGED))
    if spread:
        ran = {t: f"{state} {spread}." if t in ("a", "b") else state for t, state in ran.items()}
    out = sol
    kept = flag & bool(settings.discontinuity.keep)      # T8-DISC (D-167c): the value stays, marked Flag.JUMP
    withheld = hit | (flag & ~kept)
    if flagged.any():
        out = dataclasses.replace(out, flags=np.where(flagged, sol.flags | np.uint16(Flag.SATURATED),
                                                      sol.flags).astype(np.uint16))
    out, masks = rebuilt_marks.mark(out, masks, solver, b)     # unit X1-CHAN: both unchanged when nothing rebuilt
    if withheld.any():
        status = np.where(hit, Status.MASKED, np.where(flag & ~kept, Status.DISCONTINUITY, b.status)).astype(np.int8)
        out = dataclasses.replace(out, batch=nan_at(b, withheld, status))
    if kept.any():
        out = discontinuity_budget.mark(out, kept, discontinuity_budget.reach_predictors(pred, usable, solver, nodes),
                                        solver.geometry.size)
    if settings.discontinuity.keep:
        robust = {**robust, "kept": int(np.count_nonzero(kept))}
    disc = {"level": settings.discontinuity.level, "state": rule.state, "basis": rule.basis, "source": rule.source,
            "alpha_field": rule.alpha_field, "alpha_test": alpha_test, "z": z, "n_tests": discontinuity.N_TESTS,
            "roi_pixels": int(roi_pixels), "n_requested": int(b.n), "field_bound": bound, "tests_run": ran,
            "flagged": int(np.count_nonzero(flag)), **robust}
    items = {"residual_norm": norm, "tests": tests, "prior_status": prior, "saturated": hit,
             **({} if share is None else {"saturated_share": share}),
             "residual_field": residual.residual_field(solver, b, solver.shape) if context.residual_field else None,
             "discontinuity": disc, "masks": masks}
    if foreign is not None:
        items["foreign_pixels"] = foreign.record   # the frame's counts (T9-OCCL; not in the run folder's schema)
    return out, items
