"""The robust run: preflight, the solve with its run-level fallbacks, the per-frame ladder, the final guarantee and
the run folder (TRAIN8 unit RQ8; D-166 to D-167).

Provenance: written by the RQ8 builder from D-166e and D-167 (the author: "i dont want strict rules enforced to make
no results. i want good results even if photos taken in real world are bad") and TRAIN8_PLAN.md of 11 Nov 2026; no
third-party code. `commands._analyse_run.run` sends a run here when its profile is "robust"; this driver calls that
function back for every solve (its checks, refusals and frame loop are the one implementation) with `hold`, which
keeps the run folder unwritten until the ladder is done, because a run folder is never rewritten.

The steps.
1. Preflight (`preflight`): the numbers, the plain advice and the settings chosen for the fields the user left at
   their defaults. A preflight that cannot measure changes nothing and says so; it never stops a run.
2. The solve. When the engine refuses the series as a whole (no accepted seed at frame 1, an ambiguous seed, no point
   accepted in any frame: KR-042, KR-216, FR-020), the run tries its run-level fallbacks in order, each on top of the
   one before: ambiguous seeds used (every point of such a frame is then marked doubtful), the single reference
   (every frame against frame 0 on its own), the relaxed acceptance for the whole run, and each larger subset. A
   refusal of the inputs (unreadable images, a ROI too small, a refused setting) is not retried: it is the user's
   to fix, in the engine's own words. When the last fallback is refused too, the run ends with one plain sentence
   that lists what was tried. A stated noise (static images, a sigma) is tried first and set aside, for the rest of
   the run, when a photo solved under it keeps fewer than `min_kept_share` or the series is refused under it
   (`noise_choice`, unit FIX-STATIC); the stopped solve's lost points are kept point by point in the noise record and
   counted against the final result (unit T9-REAL). Without a stated noise, a solve whose single-image noise estimate
   fails (refused for its seeds or points, or photo 1 losing its points to the noise rule) checks the first pair of
   photos once, and a smoothed noise found there becomes the run's correlated noise model (`noise_choice.
   pair_estimate`, unit T9-REAL-F, gap G14). Integer frames in 16-bit files are solved at the data's full scale read
   from every frame when the caller gave none (`solve_full_scale`, T9-NOISE's G13). Each photo the engine finishes,
   and each photo the ladder then works on, sends one progress line to a `progress` callable (`progress`).
3. The ladder (`ladder.climb`), frame by frame in order, on every frame that keeps fewer than `min_kept_share` or
   holds a connected patch of lost points (`patches`, unit FIX-STATIC). Each photo climbs as soon as the engine has
   finished it, before the engine solves the next photo (`core.frame_loop`'s robust seam, `_Photos`; unit T9-REAL-F,
   gap G10), with the values of the ladder after the solve; the photos of a solve that may still be refused or
   stopped climb after it. Each photo's light is checked against the reference, and a photo whose light changed
   inside subsets has its lost points solved again with a high-pass match prefilter (`light_change`, unit T9-SHADOW).
   A frame whose seed was ambiguous (or whose chain stands on one) is judged first (`ambiguity`, ruling 240 D2): its
   values must agree with the motion of the frames before within half the pattern's period, else they are given
   back and the ladder starts again from that motion, with its whole-image rungs off; after the ladder every value
   of such a frame is marked doubtful with a sigma of at least the period, or the frame is refused with its
   sentence. Then every frame gets the warning marks of `marks` (D3): a value its neighbours contradict states that
   disagreement as sigma, and a value whose 3 sigma reach 0.5 px carries HIGH_UNCERTAINTY; with frame 0's subset
   information (`subset_info`, unit T8-SPARSE) the model error is the subset's own and a thin subset where the field
   bends carries SPARSE_PATTERN.
4. The guarantee. Every frame ends with a field or with a plain sentence that says no point could be solved and
   why, and the run goes on with the next frame; every lost point keeps its reason (its status).
5. The record: blocks["robust"] (schema kdic-robust-run/1: profile, preflight, attempts, per-frame rungs, summary,
   "filled": the sentences of what the profile's fill set, `profile.fill`, unit T8-ENTRY;
   its arrays rung, subset and agree are (F, P)), the summary's lines in labels["warnings"], and in a run folder
   robust.json and robust.npz, listed in provenance and the manifest. A point the ladder did not touch keeps every
   value of the engine's solve bit for bit.
"""
from __future__ import annotations

import dataclasses
import time
import warnings
from pathlib import Path

import numpy as np

from kdic.core import field, frame_context, frame_loop, frame_report, grid, pairsolve, seed
from kdic.core.fieldtypes import Cancelled, read_input
from kdic.io import images as io_images
from kdic.io.images import ImageSeries
from kdic.robust import ambiguity, finish, ladder, matching, noise_choice, preflight, summary
from kdic.robust import progress as photo_progress
from kdic.robust.photos import Ladder as _Ladder
from kdic.robust.photos import Photos as _Photos
from kdic.robust.photos import seamed as _seamed
from kdic.robust.profile import OPTIONS, ROBUST, SCHEMA, RobustOptions, engine_settings, fill, solve_context
from kdic.settings import Acceptance, AnalysisSettings, Reference
from kdic.status import Flag, Status

AMBIGUOUS_USED = "ambiguous seeds used (every point of such a frame is marked doubtful)"
PER_PHOTO = True        # T9-REAL-F (G10): each photo's ladder as the engine finishes it; False: after the solve
_KINDS = {"ambiguous": "an ambiguous seed (KR-216)", "seed": "no accepted seed (KR-042)",
          "points": "no point accepted in any frame (FR-020)"}


class RobustRefused(ValueError):
    """The robust run could not give a field on any frame: every run-level fallback was refused. `attempts`: what
    was tried and how each ended."""

    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


def refusal_kind(exc: BaseException) -> str | None:
    """"ambiguous", "seed" or "points" for the engine's refusal of a series as a whole; None for any other error
    (a refusal of the inputs or the settings, which no fallback helps)."""
    seen = exc
    while seen is not None:
        if isinstance(seen, seed.AmbiguousSeed):
            return "ambiguous"
        if isinstance(seen, seed.NoAcceptedSeed):
            return "seed"
        if isinstance(seen, ValueError) and "(FR-020)" in str(seen):
            return "points"
        seen = seen.__cause__
    return None


def _replace(settings, **changes):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dataclasses.replace(settings, **changes)


def larger_sizes(size: int, largest: int, options: RobustOptions) -> tuple[int, ...]:
    """The subset sizes of the "larger subset" rungs: odd, above `size`, at most `subset_max` and `largest`."""
    top = min(options.subset_max, largest)
    out = []
    for factor in options.subset_factors:
        s = min(int(np.ceil(factor * size)) | 1, top if top % 2 else top - 1)
        if s > size and s not in out:
            out.append(s)
    return tuple(out)


def fallbacks(settings: AnalysisSettings, largest: int, options: RobustOptions):
    """The run-level fallbacks after the chosen settings, each on top of the one before: (name, settings)."""
    s = settings
    if s.reference.mode != "single":
        s = _replace(s, reference=Reference(average_n=s.reference.average_n))
        yield "single reference (every frame against frame 0 on its own)", s
    if s.acceptance.rule != "zncc" or s.acceptance.tau > options.relaxed_zncc_min:
        s = _replace(s, acceptance=Acceptance.zncc(options.relaxed_zncc_min))
        yield f"relaxed acceptance for the whole run (ZNCC >= {options.relaxed_zncc_min:g}, points marked)", s
    for size in larger_sizes(s.subset.size, largest, options):
        s = matching.sized(s, size, largest, options)             # with RQ5's adaptive rule made for that size
        yield f"larger subset {size} px", s


def fresh_settings(settings, size: int, relaxed: bool, options):
    """The settings of rungs 3 and 6: the run's, at subset `size`, with the single reference of the pair, the run's
    own lattice, and (relaxed) the fixed ZNCC acceptance at `relaxed_zncc_min`."""
    changes = dict(subset=dataclasses.replace(settings.subset, size=size), reference=Reference())
    if relaxed:
        changes["acceptance"] = Acceptance.zncc(options.relaxed_zncc_min)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dataclasses.replace(settings, **changes)


def run_fresh(pair, settings, **kw):
    """`core.field.run_field` of the two images under the robust profile (FIX-GATE: D-166e's saturation rule);
    (result, None), or (None, the refusal's first line)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ctx = frame_context.FrameContext(profile=ROBUST)
            return field.solve_field(pair, settings, context=ctx, **kw)[0], None
    except ValueError as exc:                     # no accepted seed, an ambiguous seed, no point accepted (FR-020)
        return None, str(exc).splitlines()[0]


def solve_full_scale(items, given, pre_record: dict):
    """The full scale of the robust solve and its ladder (T9-NOISE's G13, wired by T9-REAL-F; lead ruling 282 (b), its
    Q2): the caller's when given; else, for integer frames in a 16-bit container that are not RAW, the data's full
    scale read from every frame's reader info (`io.images.data_full_scale`; a path is read for its info); else None,
    the engine's own (the container's). Every frame is read only when the preflight's sampled frames gave a data full
    scale, since no other frame can then make one. The preflight record gains "used" and "every_image" in
    found.full_scale_rule and one advice line when the data's full scale is used."""
    rule = ((pre_record.get("found") or {}).get("full_scale_rule")) or {}
    if given is not None or rule.get("data") is None:
        return given
    infos = []
    for item in items:
        info = getattr(read_input(item) if isinstance(item, (str, Path)) else item, "info", None)
        if info is None:
            return None
        infos.append(info)
    data = io_images.data_full_scale(infos)
    rule.update(every_image=data, used=data)
    if data is not None:
        pre_record["advice"].append(
            f"full scale: the run used {data:.0f} GL, the full scale of the data read from every image (stored in "
            f"{infos[0].full_scale:.0f} GL containers); give full_scale to state another")
    return data


def _pair_noise(first, second, settings: AnalysisSettings, roi_mask_image, full_scale, execution, options):
    """(model or None, record) of `noise_choice.pair_estimate` on the first pair of photos (T9-REAL-F, gap G14): the
    pair is solved as the ladder's whole-image rung (`run_fresh`) under the run's own acceptance, else under the
    relaxed acceptance (so that no point is refused for a noise the single-image estimate understates), and its
    converged points again by the pair's own solver from the found translation, whose subset residuals
    `pair_estimate` reads. (None, its record) when the pair keeps no point."""
    for relaxed in (False, True):
        s = fresh_settings(matching.plain(settings), settings.subset.size, relaxed, options)
        res, why = run_fresh((first, second), s, roi_mask_image=roi_mask_image, noise=None, execution=execution,
                             full_scale=full_scale)
        if res is not None and bool((res.status[0] == Status.CONVERGED).any()):
            break
    if res is None:
        return None, noise_choice.pair_record(0, None, why=f"the first pair was not solved ({why})")
    kept = np.flatnonzero(res.status[0] == Status.CONVERGED)
    kept = kept[np.linspace(0, kept.size - 1, min(kept.size, noise_choice.PAIR_POINTS)).astype(np.int64)] \
        if kept.size else kept
    ref, cur = field._load(first), field._load(second)
    roi = grid.roi_mask_for(s, field._shape(ref), roi_mask_image)
    solver = pairsolve.PairSolver.build(ref, cur, s, roi_mask=roi, noise=None, execution=execution,
                                        full_scale=full_scale, profile=ROBUST)
    q0 = np.zeros((kept.size, solver.basis.n_params))
    q0[:, 0], q0[:, solver.basis.n_mono] = res.u[0, kept], res.v[0, kept]
    batch = solver.solve(res.x[kept], res.y[kept], q0)
    return noise_choice.pair_estimate(solver, batch)


def _solve(call, settings, largest, options, noise: noise_choice.Noise | None = None, pair=None
           ) -> tuple[object, AnalysisSettings, list[dict], dict]:
    """(result, the settings that solved, attempts, held): `call(settings, hold)` is one solve of the series, with the
    noise `noise` gives (FIX-STATIC: a stated noise first, set aside when the photos differ by far more). pair:
    `pair(settings)` checks the noise of the first pair of photos (T9-REAL-F, gap G14; `noise_choice.pair_estimate`)
    and returns why its correlated model is now the run's noise, else None; it is asked once, when a solve under the
    engine's own single-image estimate is refused for its seeds or points, or its photo 1 loses more than
    1 - min_kept_share of its points to the noise rule (`noise_choice.PairWatch`)."""
    attempts, s, name = [], settings, noise_choice.FIRST
    queue = fallbacks(settings, largest, options)
    unique, noise = False, noise or noise_choice.Noise(None, None, None, options.min_kept_share)
    while True:
        held: dict = {}
        noise.start(name)
        try:
            result = call(s, lambda **parts: held.update(parts))
            noise.finished()
        except (ValueError, Cancelled) as exc:
            kind = refusal_kind(exc) if isinstance(exc, ValueError) else None
            why = noise.set_aside(exc, kind, _KINDS.get(kind), settings_id=s.settings_id)    # T9-REAL: its points
            if why is not None:                   # FIX-STATIC (ruling 240 D4): solved again, as without static images
                attempts.append({"attempt": name, "outcome": "stopped", "reason": "the stated noise set aside",
                                 "detail": why})
                name = f"{name}, with {noise_choice.OWN_NAME}"
                continue
            if kind is None:
                raise
            attempts.append({"attempt": name, "outcome": "refused", "reason": _KINDS[kind],
                             "detail": str(exc).splitlines()[-1].lstrip("- ")[:400]})
            if pair is not None and noise.pair_wanted(kind) and pair(s) is not None:     # T9-REAL-F (G14)
                name = f"{name}, with {noise_choice.PAIR_NAME}"
                s = noise.resized(s, largest, options)        # T9-NOISE-F: the subset under the pair's noise
                continue
            if kind == "ambiguous" and s.seeding.uniqueness_ratio is not None:
                unique = True
                s, name = _replace(s, seeding=dataclasses.replace(s.seeding, uniqueness_ratio=None)), AMBIGUOUS_USED
                continue
            step = next(queue, None)
            if step is None:
                tried = "; ".join(f"{a['attempt']}: {a['reason']}" for a in attempts)
                raise RobustRefused(
                    "robust run: no frame of the series could be solved, after every fallback was tried "
                    f"({tried}); check that the images show the same speckled surface, the ROI lies on it and the "
                    "pattern is in focus", attempts) from exc
            name, s = step
            if unique:
                s = _replace(s, seeding=dataclasses.replace(s.seeding, uniqueness_ratio=None))
            continue
        if pair is not None and noise.pair_wanted(None) and (why := pair(s)) is not None:     # T9-REAL-F (G14)
            attempts.append({"attempt": name, "outcome": "stopped", "reason": noise_choice.PAIR_REASON,
                             "detail": why})
            name = f"{name}, with {noise_choice.PAIR_NAME}"
            s = noise.resized(s, largest, options)            # T9-NOISE-F: the subset under the pair's noise
            continue
        attempts.append({"attempt": name, "outcome": "solved"})
        return result, s, attempts, held


def _mark_doubt(fr: ladder.Frame, at: np.ndarray) -> None:
    """Mark the kept points `at` doubtful (KEPT_LOW_QUALITY), with sigma scaled by sqrt(znssd_ratio) above 1 and
    the rest of the solve's covariance by that variance factor: cov_uv and the WG block (unit SIGMA4)."""
    scale = np.where(np.isfinite(fr.ratio[at]), np.maximum(fr.ratio[at], 1.0), 1.0)
    fr.sigma_u[at], fr.sigma_v[at] = fr.sigma_u[at] * np.sqrt(scale), fr.sigma_v[at] * np.sqrt(scale)
    fr.cov_uv[at] = fr.cov_uv[at] * scale
    if fr.gradient_cov is not None:
        fr.gradient_cov[at] = fr.gradient_cov[at] * scale[:, None, None]
    fr.flags[at] |= np.uint16(Flag.KEPT_LOW_QUALITY)
    fr.agree[at] = 0.0                              # `ladder.recheck` measures it against the neighbours


def _no_coarse(size, relaxed):
    """The ladder's whole-image solve on a photo whose seed is ambiguous: off (`ambiguity.NO_COARSE`)."""
    return None, ambiguity.NO_COARSE


def _frames(result, held, settings, base: AnalysisSettings, options, largest, *, roi_mask_image, noise, full_scale,
            cancel, progress=None, t0=0.0, photos: _Photos | None = None) -> tuple[list[ladder.Frame], list[dict]]:
    """The ladder over every frame of the solved series: (frames, per-frame records). photos: the solve's seam, whose
    ladder has climbed the photos it was handed already (T9-REAL-F); the photos left are climbed here, in order."""
    if photos is not None:
        photos.raise_error()
    lad = photos.ladder if photos is not None and photos.ladder is not None else _Ladder(
        held["prepared"], held["context"], settings, base, options, largest, roi_mask_image=roi_mask_image,
        noise=noise, full_scale=full_scale, cancel=cancel, progress=progress, t0=t0)
    for f in range(lad.done, result.n_frames):
        lad.photo(result, f, result.n_frames)
    return lad.frames, lad.records


def run(images, settings: AnalysisSettings | None = None, *, roi_mask_image=None, noise=None, execution=None,
        out=None, export=("npz",), progress=None, cancel=None, full_scale=None, context=None, image_base=None,
        noise_source=None, options: RobustOptions = OPTIONS):
    """`kdic.analyse` under the robust profile (module docstring): its arguments, and its result with
    blocks["robust"]. Raises the engine's own ValueError for a refusal of the inputs, `RobustRefused` (a ValueError)
    when no frame could be solved after every fallback, and `Cancelled` as the strict run does (cancelled.json). A
    crash leaves `out` closed by crash.json, its exception noted as T8-NS's (`finish.crashed`, unit T8-ENTRY)."""
    from kdic.commands import _analyse_run as ar  # noqa: PLC0415  (it sends the robust profile here)
    requested = AnalysisSettings() if settings is None else settings
    if not isinstance(images, (str, Path, np.ndarray, ImageSeries)):
        images = tuple(images)
    items = list(images.images if isinstance(images, ImageSeries) else images) if not isinstance(
        images, (str, Path, np.ndarray)) else []
    t0 = time.perf_counter()
    chosen, pre_record, largest = (
        preflight.at_start(items, requested, roi_mask_image, full_scale, options) if len(items) > 1
        else (requested, {"found": None, "chosen": None, "changes": [], "error": None, "advice": []}, options.subset_max))
    scale = solve_full_scale(items, full_scale, pre_record)     # T9-REAL-F (T9-NOISE's G13 wiring, ruling 282 (b))
    common = dict(roi_mask_image=roi_mask_image, execution=execution, out=out, export=export, progress=progress,
                  full_scale=scale, image_base=image_base)
    n_photos = len(items) - 1 if len(items) > 1 else None           # unknown for one path or array: no line
    noise_at = noise_choice.Noise(noise, noise_source, cancel, options.min_kept_share,
                                  options.stated_noise_min_kept)            # FIX-SEED3: under half kept sets it aside
    if len(items) > 1:                          # T9-NOISE-F: G5's subset rule read again under the pair's noise
        noise_at.size_rule = lambda model: preflight.pair_subset(items[0], requested, roi_mask_image, scale,
                                                                 pre_record, largest, model, options)
    base_context, seams = solve_context(context), []

    def call(s, hold):                          # FIX-STATIC: the noise of this solve, a progress line per photo
        watch, outer = noise_at.watch, frame_report._WATCH.get()
        pair_watch = noise_at.pair_watch            # T9-REAL-F (G14): photo 1 under the single-image estimate
        on = (lambda: False) if watch is not None or not PER_PHOTO else (
            lambda: pair_watch is None or not pair_watch.tripped)
        seams.append(_Photos(lambda pre, ctx: _Ladder(
            pre, ctx, s, chosen, options, largest, roi_mask_image=roi_mask_image, noise=noise_at.used(),
            full_scale=scale, cancel=cancel, progress=progress, t0=t0), outer, on))       # T9-REAL-F (G10)
        with photo_progress.solving(progress, n_photos, t0, noise_at.attempt, watch or pair_watch):   # every solve
            return ar.run(images, s, hold=hold, profile=ROBUST, context=_seamed(base_context, seams[-1]),
                          **common, **noise_at.kwargs())        # and every set-aside's: the engine's rules robust

    def pair(s):                                # T9-REAL-F (G14): the noise of the first pair of photos, once
        if len(items) < 2:
            return None
        try:
            model, found = _pair_noise(items[0], items[1], s, roi_mask_image, scale, execution, options)
        except ValueError as exc:               # the pair cannot be built: the engine's own estimate stands
            model, found = None, noise_choice.pair_record(0, None, why=f"the first pair was not solved ({exc})")
        return noise_at.adopt(model, found)
    held: dict = {}
    first, used = engine_settings(chosen), None
    filled = fill(chosen)[1] if first.settings_id != chosen.settings_id else []   # W5's sentences (T8-ENTRY)
    try:
        result, used, attempts, held = _solve(call, first, largest, options, noise_at, pair)   # MERGE3A
        frames, records = _frames(result, held, used, chosen, options, largest, roi_mask_image=roi_mask_image,
                                  noise=noise_at.used(), full_scale=scale, cancel=cancel, progress=progress, t0=t0,
                                  photos=seams[-1])
        record = {"schema": SCHEMA, "profile": ROBUST, "options": options.to_dict(),
                  "requested_settings_id": requested.settings_id, "settings_id": used.settings_id,
                  "preflight": pre_record, "attempts": attempts, "rungs": list(ladder.RUNGS), "frames": records,
                  "noise": noise_at.record, "filled": filled}
        noise_choice.refusals(noise_at.record, [fr.status for fr in frames])   # FIX-SEED3: the crack test's refusals
        noise_choice.stopped_counts(noise_at.record, [fr.status for fr in frames], [fr.flags for fr in frames],
                                    used.settings_id)          # T9-REAL (G9): the stopped solve's points, counted
        record["summary"] = summary.summarise(record, result.n_points)
        result = finish.assemble(result, frames, record)
    except Cancelled:
        finish.cancelled(ar, out, images, chosen, image_base, t0)
        raise
    except Exception as exc:                    # T8-ENTRY item 3: crash.json, never a folder left half written
        finish.crashed(ar, out, images, first if used is None else used, image_base, exc, "frames", t0,
                       solved=used is not None)
        raise
    store = held.get("store")
    if store is None:
        return result
    result = dataclasses.replace(result, blocks={**result.blocks, "run_folder": str(store.root)})
    try:
        ar._open(store, held["src"], used, image_base)
        ar._outputs(store, used, result, held["guides"], held["formats"], held["execution"], time.perf_counter() - t0,
                    progress, cancel, held["extras"], frame_loop._averaged(held["prepared"].src),
                    roi_mask_image=roi_mask_image)
    except Cancelled:
        ar._cancelled(store, t0)
        raise
    except Exception as exc:                    # T8-ENTRY item 3: the files written so far, closed by crash.json
        finish.crashed(ar, out, images, used, image_base, exc, "outputs", t0, solved=True)
        raise
    return result
