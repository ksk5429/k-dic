"""The run path of `kdic.analyse`: the checks before the run, the frame loop and the run folder (plan S7b section 2,
I0 item 4; moved from plan S7's `commands/analyse.py`, unchanged in behaviour; ARCH 4.8, 5.1-5.2).

Provenance: moved by the S7b I0 agent from `commands/analyse.py` (`_formats`, `_guide_arrays`, `_outputs`, the body
of `analyse`, `_open` and `_cancelled`; lane/S7 d4d4dba lines 204-328) behind the `core.frame_context.FrameContext`
seam, from plans/S7B_TRACKS.md sections 1-2 (specification level); no third-party code. A leading underscore, so
`commands.discover()` skips it. Owner: the integrator; other lanes' lines follow rule 8's table. R1's sweep and the
CLI call `run`, never `analyse`'s body.

`run` is `kdic.analyse` with one more keyword, `context` (None: `frame_context.context_for(settings)`), into which the
series' own saturation masks go when it carries them (PREP's `PreprocessedSeries.saturation`, read by attribute, so no
PREP import; D-81b). The run folder is `commands.analyse`'s (its module docstring) plus plan S7b's sidecars
(section 1, "Run folder"; contract `validation/contracts/kdic_s7b_outputs.schema.json`): diagnostics.json
(kdic-run-diagnostics/1) and diagnostics.npz (its per-point arrays) in every run folder, and residual_field.npz when
the context asks for it. Each sidecar is written after the result files and before provenance.json, is listed in
provenance's output files and in the manifest, and carries the run_id, the result_digest and `release_identity()`
(STAGE_B_SEAMS F13; KR-201). The refusals before a run are `analyse._refusals`.
The run folder's writers are `commands._analyse_folder`'s (moved by unit T9-SPLIT) and re-exported here.
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from kdic.commands import analyse as an
from kdic.commands._analyse_folder import (  # noqa: F401  (moved by T9-SPLIT; read here by their old names)
    DIAGNOSTICS, DIAGNOSTICS_NPZ, RESIDUAL_FIELD, SCHEMAS, _cancelled, _crash, _formats, _guide_arrays, _open,
    _outputs, _per_image, _plain, _residual_field, _run_id, _saturation_sentence, write_diagnostics,
    write_refusal_folder)
from kdic.core import frame_context, frame_loop, pairsolve, reference, run_record, seed
from kdic.core.fieldtypes import Cancelled
from kdic.execution import Execution
from kdic.image import frame_cache
from kdic.io.images import ImageSeries
from kdic.io.runstore import RunStore, folder_name_refusals, portable_refusals
from kdic.metrology import noise_source as noise_src
from kdic.release import release_identity
from kdic.robust import profile as robust_profile
from kdic.settings import AnalysisSettings

if TYPE_CHECKING:
    from kdic.core.frame_context import FrameContext
    from kdic.result import DisplacementResult


def _context(images, settings: AnalysisSettings, context: FrameContext | None) -> FrameContext:
    """The run's context; a series that carries saturation masks (PREP's `PreprocessedSeries.saturation`, D-81b)
    gives them to a context that holds none."""
    ctx = frame_context.context_for(settings) if context is None else context
    masks = getattr(images, "saturation", None)
    if masks is not None and not ctx.saturation:
        ctx = dataclasses.replace(ctx, saturation=tuple(masks))
    return ctx


def _profiled(ctx: FrameContext, profile: str | None) -> FrameContext:
    """The run's context with its resolved profile (FIX-GATE, ruling 240 D1: it gates D-166e's saturation rule and
    recovery of lost points in the engine). The run's `profile` is the one way to choose: a context that names
    another profile is refused."""
    name = robust_profile.resolve(profile)
    if ctx.profile is not None and ctx.profile != name:
        raise ValueError(f"profile: the context names the profile {ctx.profile!r} but the run's profile is {name!r}; "
                         "fix: choose the profile with the run's profile argument only (k-dic analyse --profile)")
    return ctx if ctx.profile == name else dataclasses.replace(ctx, profile=name)


@frame_cache.scoped                             # X6-PERF: each image's whole-frame products once per run
def run(images, settings: AnalysisSettings | None = None, *, roi_mask_image=None, noise=None, execution=None, out=None,
        export=("npz",), progress=None, cancel=None, full_scale=None, context: FrameContext | None = None,
        image_base=None, noise_source=None, profile=None, hold=None) -> DisplacementResult:
    """`kdic.analyse` (its arguments, refusals, run folder and result) with the frame loop's `context`.
    `noise_source`: the kdic-noise-source/1 record of the noise (`metrology.noise_source`; the CLI's `--static`
    images), else the record of `noise` itself; it is the result's blocks["noise_source"] and the result file's
    `meta.noise_source` (lead ruling 139 (b)).

    How a run ends under the robust profile (TRAIN8 T8-NS; `run_record.goes_on(context)`, the unit's one switch;
    with it off, the strict profile, a run ends exactly as before T8-NS). FR-020 (no point accepted in any frame)
    writes the complete run folder, every point with its status, plus refusal.json, and then raises
    `run_record.NoPointAccepted`. Any other exception after the folder exists leaves crash.json (phase, frame, stage,
    exception, settings summary) and is raised again. A frame-1 seeding refusal writes nothing under either profile
    (lead ruling 11); `write_refusal_folder` records it on request."""
    settings = AnalysisSettings() if settings is None else settings
    # RQ8 (D-167): `profile` ("strict" or "robust"; None: `robust.profile.DEFAULT_PROFILE`). "robust" sends the run to
    # `kdic.robust.run`, which calls this function back for every solve with `hold`: a callable that receives the
    # solved run's parts by keyword (store, src, prepared, context, guides, extras, formats, execution) in place of
    # the run folder being written here, because a robust run writes its folder once, after its fallback ladder.
    if hold is None and robust_profile.is_robust(profile):
        from kdic.robust import run as robust_run  # noqa: PLC0415  (only a robust run imports the driver)
        return robust_run.run(images, settings, roi_mask_image=roi_mask_image, noise=noise, execution=execution,
                              out=out, export=export, progress=progress, cancel=cancel, full_scale=full_scale,
                              context=context, image_base=image_base, noise_source=noise_source)
    formats = _formats(export)
    ctx = _profiled(_context(images, settings, context), profile)
    if not isinstance(images, (str, Path, np.ndarray, ImageSeries)):
        images = tuple(images)                  # walked more than once: the checks, the index, the run
    scales: list = []
    refusals, src = an._refusals(images, settings, roi_mask_image, scales)
    if out is not None and settings.points.kind == "points":
        refusals.append("run folder: its kdic-refresults/2 file needs a lattice, line or band (S1 schema), not an "
                        "explicit point list; fix: use a lattice or a line, or run with out=None")
    refusals += portable_refusals(getattr(src, "paths", ()), image_base, out)      # ruling 73 (a)
    refusals += folder_name_refusals(out)                                          # CRIT-4
    if refusals:
        raise ValueError("the analysis cannot start:\n- " + "\n- ".join(refusals))
    execution = Execution() if execution is None else execution
    kwargs = dict(noise=noise, execution=execution.applied(), progress=progress, cancel=cancel,  # the threads it uses
                  full_scale=full_scale)                                                         # (CRIT-6)
    if out is not None and any(p is None for p in src.paths):
        raise ValueError("a run folder needs the image files (its index keys each file by name and sha256, KR-116); "
                         "fix: give paths or LoadedImages read from files, or run with out=None")
    early = pairsolve.noise_refusals(noise) + ([] if out is None else pairsolve.full_scale_refusals(
        src.names, scales, reference.pair_plan(len(scales), settings.reference), full_scale))
    if early:                                   # before the folder (R3-W2, CW-6); else PairSolver.build refuses
        raise ValueError("the analysis cannot start:\n- " + "\n- ".join(early))
    store = None if out is None else RunStore.create(out)        # reserved; nothing is written yet
    t0 = time.perf_counter()
    robust = run_record.goes_on(ctx)            # T8-NS's one switch (D-167a); off: every step below is as before it
    stage = run_record.Stage(progress) if robust else None       # the caller's progress, remembering its last step
    if robust:
        kwargs["progress"] = stage
    try:                                        # frame 1 is seeded before the run folder is written (lead ruling 11)
        prepared = frame_loop.prepare(src.items, settings, roi_mask_image=roi_mask_image, context=ctx, **kwargs)
    except (seed.AmbiguousSeed, seed.NoAcceptedSeed) as exc:
        raise ValueError(f"the analysis cannot start:\n- {exc}") from exc       # refused: nothing is written
    except BaseException as exc:                # any other end belongs to the run: its folder records it (FR-019)
        if store is not None:
            _open(store, src, settings, image_base)
            if isinstance(exc, Cancelled):
                _cancelled(store, t0)
            elif robust:                        # T8-NS (c)
                _crash(store, exc, "prepare", stage, settings, t0)
        raise
    recorded = {"noise_source": noise_src.given_source(noise, settings) if noise_source is None else dict(noise_source)}
    own_pair = getattr(prepared.solver, "pair", None)   # the frame-1 pair; a solver seam without one: built again
    prep = getattr(images, "record", None)      # PREP's record of a prepared series (C8; lead ruling 153 (d)(2))
    recorded.update({"preprocess": dict(prep)} if prep else {})
    if store is None or hold is not None:       # the same record with or without a folder, so exports agree (C9)
        result, guides, extras = frame_loop.run(prepared, settings, context=ctx, **kwargs)
        if hold is not None:                    # RQ8: the robust driver writes the folder after its ladder
            hold(store=store, src=src, prepared=prepared, context=ctx, guides=guides, extras=extras, formats=formats,
                 execution=execution)
        return _with_rho(dataclasses.replace(result, blocks={**result.blocks, **recorded}), src, ctx,
                         roi_mask_image, full_scale, own_pair, run_items=prepared.src.items)
    _open(store, src, settings, image_base)
    phase, empty = "frames", None
    try:
        try:
            result, guides, extras = frame_loop.run(prepared, settings, context=ctx, **kwargs)
        except run_record.NoPointAccepted as exc:    # FR-020 (T8-NS (b)): the folder still gets every point's status
            if exc.outcome is None or not robust:    # the strict profile: raised at once, the folder as it is
                raise
            (result, guides, extras), empty = exc.outcome, exc
        result = _with_rho(dataclasses.replace(result, blocks={**result.blocks, "run_folder": str(store.root),
                                                               **recorded}), src, ctx, roi_mask_image,
                           full_scale, own_pair, run_items=prepared.src.items)
        phase = "outputs"
        if empty is not None:
            store.write_json(run_record.REFUSAL, _plain(run_record.refusal_doc(empty, status=result.status,
                                                                               release=release_identity())))
        _outputs(store, settings, result, guides, formats, execution, time.perf_counter() - t0,
                 stage if robust else progress, cancel, extras, frame_loop._averaged(prepared.src),
                 roi_mask_image=roi_mask_image)
    except Cancelled:
        _cancelled(store, t0)
        raise
    except BaseException as exc:                # T8-NS (c): any other end after the folder exists leaves crash.json
        if robust:
            _crash(store, exc, phase, stage, settings, t0)
        raise
    if empty is not None:                       # the folder is complete and holds refusal.json; FR-020 is still raised
        empty.add_note(f"{run_record.REFUSAL_NOTE} {store.root / run_record.REFUSAL}")
        raise empty
    return result


def _with_rho(result: DisplacementResult, src, ctx: FrameContext, roi_mask_image=None,
              full_scale=None, image_pair=None, *, run_items) -> DisplacementResult:
    """The result with blocks["neighbour_rho"]: the predicted lag-1 neighbour correlation of its point errors
    (`metrology.neighbour_rho`; KR-223 (b), lead ruling 170, T7-21 B4d), on the images the run correlated, with the
    run's own ROI mask image (a mask ROI needs it there; red team round 4 B-1), full_scale (float images) and
    frame 1's pair (`PairSolver.pair`, so the exact form builds no pair of its own; round 4b-G). run_items: the run's
    own image list (`prepared.src.items`; with average_n > 1 the averaged reference, then images[N:], frame_loop rule
    5), which the result's pair indices index (ENGINE integrator, round 4b-G builder Q4). A run that
    excludes pixels by a saturation map (the camera's or PREP's, D-81b) states why it has none: the exact form
    solves its sampled points again on the images alone. The exact form solves them under the run's own profile
    (`ctx.profile`, resolved by `_profiled`; unit FIX-GATE2, the FIX-GATE review's B1)."""
    from kdic.metrology import neighbour_rho  # noqa: PLC0415  (it imports the solver chain)
    maps = bool(ctx.saturation) or any(getattr(i, "saturated", None) is not None and bool(np.any(i.saturated))
                                       for i in src.items)
    block = neighbour_rho.predicted(result, run_items, withheld=neighbour_rho.SATURATION_MAPS if maps else None,
                                    mask=roi_mask_image, full_scale=full_scale, image_pair=image_pair,
                                    profile=ctx.profile)
    return dataclasses.replace(result, blocks={**result.blocks, "neighbour_rho": block})
