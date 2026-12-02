"""The frame loop of the field engine: the general r(k) loop of every reference schedule (plan S7b rules 4 and 5,
section 2 I0 item 4; KR-050, KR-051, KR-052; ARCH 4.5, 6.2).

Provenance: I0's two-mode loop was moved by the S7b I0 agent from S7's `core/field.py` behind the
`core.frame_context.FrameContext` seam; the S7b track R2 builder replaced it with this general loop, from
plans/S7B_TRACKS.md sections 1-3 (rules 1, 4, 5 and 8, Track R2) and KDIC_REQUIREMENTS.md KR-050 to KR-052
(specification level); no third-party code. Owner: track R2 alone; a signature change is the lead's. Lines other
lanes land here follow rule 8's table (STAGE_B_SEAMS F2: S8's A-H1 has no line here, its block rides in the solved
batch, the dense solution and the frame arrays, so this loop keeps calling `field._scatter`, `field._frame_arrays`,
`reference.compose` and `field._result`).

The loop. Frame k is correlated against r(k) from `core.reference_schedule` (single, incremental, periodic, leapfrog
and the automatic update, which moves the reference to k - 1 when its trigger fires and solves frame k once more; a
second firing is recorded, never looped). With r(k) = 0 the pair uses the frame-0 guide nodes, ROI and points; with
r(k) != 0 the subset centres and the moved guide nodes come from track_r(k), the composed track of frame r(k)
(`reference.centres`, `reference.moved_nodes`), and frame k's track is `reference.compose(track_r(k), ...)`. Lost
points come back (D-166e, `core.recover`, replacing KR-051 (b)'s "never solved again"): a pair tries every point alive
at its reference; a frame keeping too few is solved again against the last good frame, then frame 0, and is never a
reference; points still lost are re-acquired against frame 0; a point alive again is flagged RECOVERED. The single
reference reports each pair's own warp (S7's rule); every chained mode reports the composed track, its sigma the
quadrature of the increments actually composed, labelled an upper bound (lead ruling 10). The loop keeps the image,
the track and the guide-chain key of frame 0, the last good frame and every frame a later frame may reference, and
drops the others. With `Reference.average_n` = N > 1 the reference is the average of the first N images
(`kdic.image.average`, rule 5): it replaces image 0, the result frames are images[N:], the result's `images[0]` is
reference_average.tif (its sha256 that file's), and pairs against it get the source noise model with
var_ref / N. `average_n = 1` runs exactly the single-image path.

As in S7's `core.field`, every track function is called through its module attribute (`grid.requested_points`,
`seed.find_seeds` through `field._seeds`, `guide.build_guide`, `dense.solve_dense`, `pairsolve.PairSolver.build`,
`reference_schedule.guide_stats`), so a test that replaces one reaches this loop. `field`'s helpers are called
through the `field` module, imported at load; `field`'s delegating functions import this module inside their bodies,
so there is no import cycle. The seams: a pair solver comes from `pairsolve.PairSolver.build` when the context caches
nothing and holds no saturation mask of the pair's images, else from `pairsolve.build_pair(..., parts=, saturation=)`;
a guide comes through `context.parts.get("guide", ...)`; the key of K-DIC's seeded routines from `context.job_key`,
else `kdic.seeds.seeding_key` (inputs and seeding settings, free of execution and step; lead rulings 27 (a), 44 (f));
the schedule from `context.schedule`, else `core.reference_schedule.schedule`; the averaged reference from
`context.averaged`, else from the settings; `frame_hooks.after_dense` runs between `field._scatter` and
`reference.compose`, and its items reach the result through `field._result(extra=)` (outside `field.REPORTED` and the
result digest).

A robust-profile seam (TRAIN9 unit T9-REAL-F, gap G10; lead ruling 282 (b); the strict profile never calls it): a
context with an `after_frame` callable (the robust driver's, `kdic.robust.run`) gets a `FrameDone` after each
finished frame, whose result of the frames so far `_assemble` builds as it builds the run's, so the driver's ladder
climbs photo f before the loop solves photo f + 1; the loop keeps nothing the seam returns.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import (adaptive_recover, adaptive_subset, dense, field, frame_hooks, grid, guide, pair_prep,
                       pairsolve, pixel_mask, recover, reference, reference_schedule, seed_positions, seed_track)
from kdic.core.fieldtypes import FieldProgress, raise_if_cancelled
from kdic.core.frame_context import NO_CACHE, loosened
from kdic.core.frame_extra import FULL_DENSITY, _extra, _trigger_block  # noqa: F401  (moved: KR-155)
from kdic.core.subset import SubsetGeometry
from kdic.execution import Execution
from kdic.image import average, match_prefilter
from kdic.seeds import seeding_key

if TYPE_CHECKING:
    from kdic.core.fieldtypes import Guide
    from kdic.core.frame_context import FrameContext
    from kdic.result import DisplacementResult
    from kdic.settings import AnalysisSettings


@dataclass(frozen=True, eq=False)
class FrameExtras:
    """What a run computes beside its result: per frame its residual field (H, W), or None when not asked."""

    residual_fields: tuple[np.ndarray | None, ...] = ()


# ------------------------------------------------------------------ the run's reference and its images
def _averaged(src: field.Inputs) -> average.AveragedReference | None:
    """The averaged reference a prepared run carries (`_reference_inputs`), or None."""
    return getattr(src, "averaged", None)


@dataclass(frozen=True)
class _RunInputs(field.Inputs):
    """`field.Inputs` of the run's frames: item 0 is the averaged reference (rule 5), items 1.. images[N:]; raw: the
    input images as given, whose series masks `FrameContext.saturation` indexes."""

    averaged: average.AveragedReference | None = None
    raw: field.Inputs | None = None


def _reference_inputs(raw: field.Inputs, settings: AnalysisSettings, context: FrameContext,
                      full_scale) -> field.Inputs:
    """`raw` itself, or with average_n = N > 1 the averaged reference in place of images[0:N] (rule 5): its name
    reference_average.tif, its sha256 that file's (the results file's image_sha256[0]); the pair solver gets it as a
    LoadedImage whose sha256 hashes N and the N sources, so the guide key does (rule 5)."""
    n = settings.reference.average_n
    if n == 1:
        return raw
    avg = context.averaged
    if avg is None:
        masks = tuple(context.saturation_of(i) for i in range(n))
        avg = average.average_reference(raw.items[:n], n, full_scale=full_scale, saturation=masks)
    return _RunInputs((avg.loaded(),) + raw.items[n:], (average.NAME,) + raw.names[n:],
                      (avg.file_sha256,) + raw.sha256[n:], (None,) + raw.paths[n:], avg, raw)


def _mask(context: FrameContext, src: field.Inputs, index: int):
    """The series' saturation mask of run image `index` (the averaged reference: the union `average_reference`
    made of its sources' masks and pixels at the full scale)."""
    avg = _averaged(src)
    if avg is None:
        return context.saturation_of(index)
    return avg.saturation if index == 0 else context.saturation_of(index + avg.n - 1)


def _pair_solver(context: FrameContext, src, ref_img, cur_img, indices: tuple[int, int], settings, *, noise,
                 **kw) -> pairsolve.PairSolver:
    """The pair's solver; indices: the (reference, current) run image indices. A pair against the averaged
    reference gets the source noise model with var_ref / N (rule 5)."""
    sat = (_mask(context, src, indices[0]), _mask(context, src, indices[1]))
    avg = _averaged(src)
    if avg is not None and indices[0] == 0 and (noise is not None or not pairsolve.smoothed_ops(settings)):
        noise = average.pair_noise(noise, avg, cur_img)        # smoothed, no model: no estimate (ruling 176 (g) R-2)
    wrap = adaptive_subset.wrap                        # unit RQ5: the solver itself unless Subset.adaptive is set
    kw = {**kw, "profile": context.profile}            # D-166e's clip maps: the robust profile only (FIX-GATE)
    if context.parts is NO_CACHE and sat[0] is None and sat[1] is None:
        built = wrap(pairsolve.PairSolver.build(ref_img, cur_img, settings, noise=noise, **kw), settings)
    else:
        built = wrap(pairsolve.build_pair(ref_img, cur_img, settings, noise=noise, parts=context.parts,
                                          saturation=sat, **kw), settings)
    return pair_prep.truncated(built, context.profile)  # T9-EDGE (ruling 283 (b)): robust only, else `built`


def _guide(context: FrameContext, solver, nodes, seeds, settings, key: str, progress, cancel) -> Guide:
    """The frame's guide through the context's parts: S7's guide key plus the arguments the key does not cover (the
    nodes and seeds), and w_max and the saturation maps, which mark guide nodes in `after_dense` (rule 6), and the
    pair's clip maps (D-166e's, the robust profile's only: the guide is solved on the pair they filled; unit
    FIX-GATE2, so a parts cache shared by a robust and a strict run never serves one the other's guide)."""
    pair = getattr(solver, "pair", None)                            # S7's fake solvers carry no pair
    inputs = {"key": key, "nodes": nodes, "seeds": seeds, "w_max": pixel_mask.load_w_max().w_max,
              "saturation": getattr(solver, "saturation", (None, None)),
              "clipping": (getattr(pair, "ref_clip", None), getattr(pair, "cur_clip", None))}
    return context.parts.get("guide", inputs, lambda: guide.build_guide(solver, nodes, seeds, settings, key=key,
                                                                        progress=progress, cancel=cancel))


def prepare(images, settings: AnalysisSettings, *, roi_mask_image=None, noise=None, execution=None, progress=None,
            cancel=None, full_scale=None, context: FrameContext) -> field.Prepared:
    """`core.field.prepare` (its arguments, refusals and result) with the context's seams and the averaged
    reference (rule 5)."""
    refusals = reference.scope_refusals(settings)
    if refusals:
        raise ValueError("; ".join(refusals))
    raw = field.inputs(images)
    sched = (context.schedule if context.schedule is not None
             else reference_schedule.schedule(settings, len(raw.items)))       # refuses fewer than two images
    src = _reference_inputs(raw, settings, context, full_scale)
    plan = sched.pairs
    execution = Execution() if execution is None else execution
    geometry = SubsetGeometry.from_settings(settings.subset)
    first = field._load(src.items[0])
    shape = field._shape(first)
    roi0 = grid.roi_mask_for(settings, shape, roi_mask_image)
    band = pair_prep.support_band(settings, context.profile)     # T9-EDGE (ruling 283 (b)): None under strict
    pts = (grid.requested_points(settings.points, shape, roi0, geometry) if band is None
           else grid.truncated_points(settings.points, shape, roi0, geometry, band))
    nodes0 = grid.guide_nodes(shape, roi0, geometry, settings.guide_step, settings.propagation.neighbourhood)
    job_key = context.job_key if context.job_key is not None else seeding_key(list(src.sha256), settings)
    raise_if_cancelled(cancel)
    current = field._load(src.items[plan[0][0]])                # frame 1 pairs image 1 with image 0 in every mode
    solver = _pair_solver(context, src, first, current, (0, plan[0][0]), settings, roi_mask=roi0, noise=noise,
                          execution=execution, full_scale=full_scale)
    whole_run = len(plan) == 1 or settings.reference.mode == "incremental"
    seeds, note = field._seeds(solver, nodes0, settings, job_key, 1, len(plan), progress, cancel, whole_run=whole_run)
    return field.Prepared(src, plan, execution, geometry, first, shape, roi0, pts, nodes0, job_key, current, solver,
                          seeds, note)


# ------------------------------------------------------------------ the loop
@dataclass
class _State:
    """The loop's bookkeeping: per kept frame its image, point track, guide-node track and guide-chain key; the
    cumulative validity (alive, lost_at) over every frame solved so far."""

    loaded: dict
    tracks: dict
    tracks_g: dict
    keys: dict
    alive: np.ndarray
    lost_at: np.ndarray
    motion: guide.Motion       # T8-SEED (b): the predicted first warp, read from the run's own pairs and guides
    last: tuple | None = None       # the frame before: (image, reference, guide), for `seed_track` (T8-NS (a))


@dataclass(frozen=True)
class _Attempt:
    """One solve of frame k against reference r up to its guide: the solver, nodes, guide, seeds' note, the dense
    centres and offsets, and the guide-node offsets."""

    r: int
    solver: object
    nodes: object
    g: object
    note: str | None
    cx: np.ndarray
    cy: np.ndarray
    ox: np.ndarray
    oy: np.ndarray
    gox: np.ndarray
    goy: np.ndarray
    key: str


def _dense(pre: field.Prepared, settings, context, st: _State, att: _Attempt, f: int, chained: bool, roi_pixels: int,
           report, cancel):
    """(sol, items, track, track_g, gated): frame f against att.r; under the robust profile every point alive at r is
    tried (`core.recover`), under the strict profile only the points alive at every frame so far (KR-051 (b))."""
    solver, g = att.solver, att.g
    base = (recover.base(st.tracks[att.r], st.alive, st.lost_at, context) if chained else st.tracks[0])
    idx = np.flatnonzero(base.alive)
    sol = dense.solve_dense(solver, g, att.cx[idx], att.cy[idx], settings, progress=report("dense"), cancel=cancel,
                            block=field.dense_block(pre.execution))
    gated = solver.gated_count(sol.batch)
    sol, adapted = adaptive_recover.finish(solver, sol, idx, pre.points[0].size)    # unit RQ5 (`sol`, None when off)
    sol = field._scatter(sol, idx, pre.points[0], pre.points[1], solver.basis.n_params)
    sol, items = frame_hooks.after_dense(settings, f, solver, g, sol, context, roi_pixels=roi_pixels)
    items = {**items, adaptive_recover.ITEM: adapted}       # with the attempt, so a retried frame keeps its own
    if not chained:
        return sol, items, None, None, gated
    return (sol, items, reference.compose(base, sol.batch, att.ox, att.oy, solver.basis, f), reference.compose(
        st.tracks_g[att.r], field._guide_batch(g, solver.guide_basis, pre.geometry.scale), att.gox, att.goy,
        solver.guide_basis, f), gated)


def _attempt(pre: field.Prepared, settings, context, st: _State, f: int, k: int, r: int, current, *, first_solve,
             again=False, noise, execution, full_scale, progress, cancel, report) -> _Attempt:
    """Frame k against reference r: the pair solver (frame 1's from `prepare` when `first_solve`), the nodes and
    centres (frame 0's when r = 0, else from track_r), the seeds and the guide. again: the automatic update's second
    solve of the frame, after a cancel check."""
    big_x, big_y = pre.points[0], pre.points[1]
    nodes0, geometry, shape = pre.nodes0, pre.geometry, pre.shape
    if again:
        raise_if_cancelled(cancel)
    if first_solve:
        solver = pre.solver
    else:
        solver = st.motion.predicting(_pair_solver(context, pre.src, st.loaded[r], current, (r, k), settings,
                                                   roi_mask=pre.roi0 if r == 0 else None, noise=noise,
                                                   execution=execution, full_scale=full_scale), r, k, settings)
    p, n_g = big_x.size, nodes0.n
    if r != 0:
        nodes = reference.moved_nodes(nodes0, st.tracks_g[r], shape, geometry)
        cx, cy, ox, oy = reference.centres(big_x, big_y, st.tracks[r])
        _, _, gox, goy = reference.centres(nodes0.xs, nodes0.ys, st.tracks_g[r])
    else:
        zeros_p, zeros_g = np.zeros(p), np.zeros(n_g)
        nodes, cx, cy, ox, oy, gox, goy = nodes0, big_x, big_y, zeros_p, zeros_p, zeros_g, zeros_g
    seeds, note = (pre.seeds, pre.seed_note) if first_solve else field._seeds(
        solver, nodes, settings, pre.job_key, f, len(pre.plan), progress, cancel, recovers=loosened(context),
        track=seed_track.tracked(context, st.last, k, r))      # T8-NS (a): None under the strict profile
    key = guide.guide_key(solver, settings, chain=st.keys[r] if r != 0 else "")
    g = _guide(context, solver, nodes, seeds, settings, key, report("guide"), cancel)
    return _Attempt(r, solver, nodes, g, note, cx, cy, ox, oy, gox, goy, key)


def _record(f: int, r: int, stats, why, trig) -> dict:
    return {"frame": f, "reference": r, **stats.to_dict(), "below_m_min": stats.accepted < trig.m_min, "fired": why,
            "moved_to": None, "second": None}


def run(pre: field.Prepared, settings: AnalysisSettings, *, noise=None, execution=None, progress=None, cancel=None,
        full_scale=None, context: FrameContext) -> tuple[DisplacementResult, tuple[Guide, ...], FrameExtras]:
    """The frames of a prepared run on the general r(k) loop (module docstring). execution: as given to `prepare`;
    the loop runs on `pre.execution`, which `prepare` resolved from it, as S7's loop does."""
    src, plan, execution, first, shape, roi0 = pre.src, pre.plan, pre.execution, pre.first, pre.shape, pre.roi0
    (big_x, big_y, _, _), nodes0 = pre.points, pre.nodes0
    chained = settings.reference.mode != "single"
    sched = context.schedule
    dynamic = sched.dynamic if sched is not None else (settings.reference.mode == "partitioned"
                                                       and settings.reference.auto is not None)
    trig = reference_schedule.auto_trigger(settings) if dynamic else None
    n_f, p = len(plan), big_x.size
    roi_pixels = int(np.count_nonzero(roi0)) if roi0 is not None else int(shape[0]) * int(shape[1])
    frames, guides, solvers, notes, items, pairs, records, tried = [], [], [], [], [], [], [], []
    st = _State({0: first}, {0: reference.initial_track(p)}, {0: reference.initial_track(nodes0.n)}, {0: ""},
                np.ones(p, dtype=bool), np.full(p, -1, dtype=np.int64), guide.Motion(pairs, guides))
    gated = 0                                   # run-basis points converged above the acceptance gate (ruling 13)
    track, ref_now, previous, book = None, 0, None, recover.Book(moves=not dynamic, recovers=loosened(context))
    for f, (k, r_plan) in enumerate(plan, 1):
        def report(stage, f=f):
            return None if progress is None else lambda done, total: progress(FieldProgress(f, n_f, stage, done, total))
        if f != 1:
            raise_if_cancelled(cancel)
        current = pre.current if f == 1 else field._load(src.items[k])
        kw = dict(noise=noise, execution=execution, full_scale=full_scale, progress=progress, cancel=cancel,
                  report=report)
        att = _attempt(pre, settings, context, st, f, k, ref_now if dynamic else book.reference(r_plan), current,
                       first_solve=f == 1, **kw)
        if trig is not None:
            stats = reference_schedule.guide_stats(att.solver, att.g)
            why = reference_schedule.fired(trig, stats, previous)
            rec = _record(f, att.r, stats, why, trig)
            if why is not None and att.r != k - 1:             # move to the previous frame and solve frame k again
                att = _attempt(pre, settings, context, st, f, k, k - 1, current, first_solve=False, again=True, **kw)
                stats = reference_schedule.guide_stats(att.solver, att.g)
                second = reference_schedule.fired(trig, stats, previous)
                rec.update(moved_to=k - 1, second={**stats.to_dict(), "below_m_min": stats.accepted < trig.m_min,
                                                   "fired": second})
            records.append(rec)
            ref_now, previous = att.r, stats
        out = _dense(pre, settings, context, st, att, f, chained, roi_pixels, report, cancel)
        def again(r, f=f, k=k, current=current, kw=kw):                   # rule (2) of core.recover
            a2 = _attempt(pre, settings, context, st, f, k, r, current, first_solve=False, again=True, **kw)
            return a2, _dense(pre, settings, context, st, a2, f, True, roi_pixels, kw["report"], cancel)
        att, out, retried = (recover.retry(book, att, out, lambda r: st.tracks[r].alive, again)
                             if chained and not dynamic and book.recovers else (att, out, []))
        notes += [att.note] if att.note is not None else []
        g, solver = att.g, att.solver
        sol, frame_items, track, track_g, n_gated = out
        gated += n_gated
        if chained and book.recovers:                  # D-166e's rules (3), (4): the robust profile only (FIX-GATE)
            solver0 = adaptive_recover.Solver0(lambda: att.solver if att.r == 0 else
                _pair_solver(context, src, st.loaded[0], current, (0, k), settings, roi_mask=roi0, noise=noise,
                             execution=execution, full_scale=full_scale), track.alive)
            track, track_g, sol, frame_items, n_gated, counts = recover.frame(
                solver0, pre, settings, st, (track, track_g, sol), frame_items, f, book)
            sol, frame_items = solver0.finish(sol, frame_items, track.alive, big_x, big_y)     # RQ3 x RQ5
            gated += n_gated
            notes += book.close(f, att.r if dynamic else r_plan, att.r, track, st.tracks[att.r].alive, retried, *counts)
        if chained:                         # status.CHAIN_FLAGS along the chain, every profile (MERGE3A: one carry)
            track, chain = reference.chain_marks(track, sol.flags)
            sol = dataclasses.replace(sol, flags=chain)
            st.alive, st.lost_at = track.alive, track.lost_at
            st.tracks[k], st.tracks_g[k], st.keys[k], st.loaded[k] = track, track_g, att.key, current
            held = ({ref_now, k} if dynamic else {r for _, r in plan[f:]}) | {0, book.last_good}   # later references
            for d in (st.tracks, st.tracks_g, st.keys, st.loaded):
                for j in [j for j in d if j not in held]:
                    del d[j]
        items.append(frame_items)
        frames.append(field._frame_arrays(sol, solver.basis, track if chained else None))
        guides.append(g)
        solvers.append(SimpleNamespace(rule=solver.rule, noise_doc=solver.noise_doc))   # not the solver (AUD2 CF-3)
        if context.seed_records:                # opt-in (lead ruling 155 (d)(1)); after the seed is chosen
            tried.append(seed_positions.position_docs(solver, att.nodes, settings.seeding, g.seeds,
                                                      job_key=pre.job_key, cancel=cancel,
                                                      window=settings.seed_window))     # the reported window (196)
        pairs.append((k, att.r))
        st.last = (k, att.r, g)
        seam = getattr(context, "after_frame", None)
        if seam is not None and loosened(context):     # T9-REAL-F (G10, ruling 282 (b)): the robust profile only
            so_far = (tuple(pairs), list(frames), list(guides), list(solvers), list(items), list(tried))
            seam(FrameDone(f, n_f, pre, context, lambda so_far=so_far, track=track: _assemble(
                pre, settings, context, *so_far, (), track if chained else None, (trig, list(records)), book,
                chained, 0)))
    out = _assemble(pre, settings, context, tuple(pairs), frames, guides, solvers, items, tried, notes,
                    track if chained else None, (trig, records), book, chained, gated)
    result = out, tuple(guides), FrameExtras(tuple(it["residual_field"] for it in items))
    field._check_accepted(out.status, guides, notes, outcome=result)     # FR-020, with the run's record (T8-NS (b))
    return result


@dataclass(frozen=True, eq=False)
class FrameDone:
    """One frame the loop finished, for a robust context's `after_frame` (TRAIN9 unit T9-REAL-F, gap G10; lead ruling
    282 (b)): photo `frame` (1-based) of `n_frames`, the run's `prepared` inputs and `context`, and `result()`, the
    `DisplacementResult` of the frames finished so far (1 to `frame`), built by the code that builds the run's result
    (`_assemble`): its arrays, guide seeds, masks, adaptive-subset sizes and recovery record at each of those frames
    are the run's own, so the robust ladder can climb this photo, at its index frame - 1 as in the run's result,
    before the loop solves the next one."""

    frame: int
    n_frames: int
    prepared: field.Prepared
    context: FrameContext
    result: object                          # () -> DisplacementResult


def _assemble(pre: field.Prepared, settings, context, plan, frames, guides, solvers, items, tried, notes, track,
              trigger, book, chained: bool, gated: int) -> DisplacementResult:
    """The result of the frames `frames` (with their plan, guides, solvers, items and seed records) as the run's own:
    `field._result` with the frame loop's items, the seed records, the adaptive-subset block and the match-prefilter
    notes. trigger: (trig, records) of the automatic update."""
    src, execution = pre.src, pre.execution
    stacked = {name: np.stack([fr[name] for fr in frames]) for name in frames[0]}
    result = field._result(settings, execution, src, plan, pre.points, stacked, guides, solvers, track, pre.shape,
                           pre.roi0, notes,
                           extra=_extra(settings, plan, items, stacked["status"],
                                        _trigger_block(trigger[0], trigger[1], settings),
                                        _averaged(src), (book.block() if chained else None) if book.recovers
                                        else False), gated=gated)            # False: no recovery item (strict)
    if context.seed_records:
        result = seed_positions.with_block(result, settings.seeding, tried, window=settings.seed_window,
                                           subset=settings.subset.size)                # route A (D-150a)
    return match_prefilter.with_notes(adaptive_subset.with_block(
        result, settings, [it[adaptive_recover.ITEM] for it in items]), settings)                  # unit RQ5
