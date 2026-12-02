"""The robust ladder photo by photo, and the per-frame seam that climbs each photo as the engine finishes it (TRAIN9
unit T9-REAL-F, gap G10; lead ruling 282 (b)).

Provenance: moved here from `kdic.robust.run` by the T9-REAL-F builder (KR-155: a module stays at or under 400
lines): `Ladder.photo` is the body of `run._frames`'s loop as it was (TRAIN8 RQ8, FIX-STATIC, FIX-SEED2, SIGMA,
T8-SPARSE), with T9-SHADOW's light check (its design note, section 5); `Photos` and `Seamed` are T9-REAL-F's. No
third-party code. The helpers of `kdic.robust.run` (run_fresh, fresh_settings, larger_sizes, _mark_doubt,
_no_coarse) are read through that module at call time, so a test that replaces one there reaches the ladder.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from kdic.core import field, frame_context, frame_loop, sweep
from kdic.core.fieldtypes import Cancelled, raise_if_cancelled
from kdic.core.frame_context import NO_CACHE
from kdic.image import match_prefilter
from kdic.robust import ambiguity, ladder, light_change, matching, subset_info, summary
from kdic.robust import marks as warning_marks
from kdic.robust import progress as photo_progress
from kdic.settings import AnalysisSettings
from kdic.status import Flag, Status


def _run():
    from kdic.robust import run  # noqa: PLC0415  (run imports this module)
    return run


@dataclasses.dataclass(frozen=True, eq=False)
class Seamed(frame_context.FrameContext):
    """The context of one robust solve with `core.frame_loop`'s per-frame seam (T9-REAL-F, gap G10): `after_frame`
    gets each finished frame (`Photos`). A subclass, so that `core.frame_context`'s own fields stay as they are."""

    after_frame: object = None


def seamed(context, after_frame) -> Seamed:
    """`context` (None: the one `commands._analyse_run` would make, `frame_context.context_for`) with `after_frame`."""
    base = frame_context.FrameContext() if context is None else context
    return Seamed(**{f.name: getattr(base, f.name) for f in dataclasses.fields(frame_context.FrameContext)},
                   after_frame=after_frame)


class Ladder:
    """The ladder of one solved series, photo by photo in order (`photo`): its per-run state (the tracker of
    ambiguous photos, the chain of warning marks, frame 0's subset information) and per photo its frame and record.
    The same object serves the photos the engine hands over while it solves (`Photos`, T9-REAL-F) and the photos
    left after the solve (`run._frames`), so a photo's ladder is the same code on the same inputs either way."""

    def __init__(self, pre, ctx, settings, base: AnalysisSettings, options, largest, *, roi_mask_image, noise,
                 full_scale, cancel, progress=None, t0=0.0):
        self.pre, self.ctx, self.options, self.roi_mask_image = pre, ctx, options, roi_mask_image
        self.noise, self.full_scale, self.cancel, self.progress, self.t0 = noise, full_scale, cancel, progress, t0
        self.xs, self.ys = pre.points[0], pre.points[1]
        self.size = size = settings.subset.size
        self.step = float(settings.points.spacing) if settings.points.kind != "points" else float(size)
        self.sizes = (size,) + _run().larger_sizes(size, largest, options)
        self.relaxed_run = base.acceptance != settings.acceptance      # the whole run solved under the relaxed rule
        work = _run()._replace(settings, acceptance=base.acceptance) if self.relaxed_run else settings   # its rule
        self.work = matching.plain(work)        # a rung solves at one explicit size (RQ5's rule is the engine's)
        self.gate = ladder.strict_gate(self.work, int(pre.geometry.dx.size)) if self.relaxed_run else None
        self.chained = settings.reference.mode != "single"
        self.tracker = ambiguity.Tracker(self.xs.size, self.chained, pre.first, pre.nodes0, settings.seed_window)
        self.pull = warning_marks.Pull(self.xs.size, self.chained)        # SIGMA: rule 1b's chain
        self.info = subset_info.SubsetInfo.of_run(pre)  # T8-SPARSE: frame 0's features and weights for rules S and 3
        self.frames, self.records, self.prev = [], [], None

    @property
    def done(self) -> int:
        """The photos climbed so far (the next photo is photo `done` + 1)."""
        return len(self.frames)

    def photo(self, result, f: int, n_frames: int) -> None:
        """The ladder of photo f + 1 of `n_frames` (f 0-based), from frame f of `result` (the run's result, or the
        engine's result of the frames finished so far, `core.frame_loop.FrameDone`)."""
        pre, xs, ys, size, options = self.pre, self.xs, self.ys, self.size, self.options
        raise_if_cancelled(self.cancel)
        fr = ladder.frame_of(result, f, size)
        fr.floor = np.zeros(fr.status.size)     # FIX-SEED2: the run's own values stand on no ambiguous photo here
        matching.sizes_into(fr, result, f)      # the subset size of a point the engine solved on a larger subset
        before = int(np.count_nonzero(fr.alive))
        k, loaded, solvers = int(result.frame_index[f]), {}, {}
        ctx = self.ctx
        shared = ctx if ctx.parts is not NO_CACHE else dataclasses.replace(ctx, parts=sweep.SweepCache())  # FIX-STATIC

        def current(k=k, loaded=loaded):
            if "image" not in loaded:
                loaded["image"] = field._load(pre.src.items[k])
            return loaded["image"]

        alive = fr.alive                        # T9-SHADOW (G1, G2; ruling 282 (b)): this photo's light check, every
        kept = (xs[alive], ys[alive], fr.u[alive], fr.v[alive])     # part read at its own kept motion (T9-SHADOW-G)
        light = light_change.measure(pre.first, current(), pre.roi0, size, self.full_scale, motion=kept)
        work = matching.for_ladder(self.work, light)

        def solver(s, k=k, solvers=solvers, current=current, shared=shared, work=work):
            if s not in solvers:
                solvers[s] = frame_loop._pair_solver(        # one image pair and noise tables for every size
                    shared, pre.src, pre.first, current(), (0, k),
                    _run()._replace(work, subset=dataclasses.replace(work.subset, size=s)), roi_mask=pre.roi0,
                    noise=self.noise, execution=pre.execution, full_scale=self.full_scale)
            return solvers[s]

        def fresh(s, relaxed, current=current, work=work):
            return _run().run_fresh((pre.first, current()), _run().fresh_settings(work, s, relaxed, options),
                             roi_mask_image=self.roi_mask_image, noise=self.noise, execution=pre.execution,
                             full_scale=self.full_scale)

        recovery = {r["frame"]: r for r in (result.blocks["reference"].get("recovery") or {}).get("frames", [])}
        rec, seeds, tracker = recovery.get(f + 1), result.blocks["guide"][f]["seeds"], self.tracker
        verdict = tracker.verdict(seeds, rec["reference"] if rec else f * self.chained)
        tracker.part(verdict, seeds, xs, ys)                            # FIX-SEED2: a "some" photo's part
        pu, pv, start = tracker.before(fr, self.prev, f + 1, verdict)   # D2: the values agree, or are given back
        c = ladder.Climb(xs, ys, self.step, size, self.sizes, options, work, solver,
                         _run()._no_coarse if verdict.state in ("all", "tainted") else fresh)
        marks = []
        doubted = False
        if self.relaxed_run:                        # doubtful unless it would pass the run's own strictest threshold
            at = np.flatnonzero(fr.alive & ~(np.isfinite(fr.ratio) & (fr.ratio <= (self.gate or -np.inf))))
            _run()._mark_doubt(fr, at)
            if at.size:
                doubted = True
                marks.append(f"{at.size} point(s) kept under the relaxed acceptance of the whole run")
        if verdict.state:
            _run()._mark_doubt(fr, np.flatnonzero(fr.alive & ((fr.flags & np.uint16(Flag.KEPT_LOW_QUALITY)) == 0)))
        dropped = ladder.recheck(fr, c) if doubted or verdict.state else 0
        tried = ladder.climb(fr, tracker.hopped(start), c)         # FIX-SEED2: a value carries its start's doubt
        if work is not self.work and tried:         # T9-SHADOW: the lost points re-solved with the high-pass; said
            marks.insert(0, light_change.sentence(  # first, and only when the ladder tried something (T9-SHADOW-G)
                light, "; ".join(op.describe() for op in match_prefilter.ops(work))))
        matching.light_step(fr, c, light, tried, marks)            # T9-SHADOW-F (ruling 294 (b) 2): its own floor
        carried = None
        if verdict.state:                           # D2: every value after the ladder, marked with its sigma floor
            tracker.settle(fr, pu, pv, verdict)
            marks.append(verdict.sentence(int(np.count_nonzero(fr.alive))))
        elif (carried := tracker.carried(fr)) is not None:      # FIX-SEED2: a value started from a doubtful one
            marks.append(ambiguity.carried_sentence(carried))
        warning_marks.after_ladder(fr, xs, ys, options.neighbour_steps * self.step, self.pull, self.info)   # D3
        tracker.update(f + 1, fr)
        if rec is not None and (rec["tried"] or rec["planned"] != rec["reference"] or rec["recovered"]):
            tried.insert(0, {"rung": ladder.UPDATE, "name": ladder.RUNGS[ladder.UPDATE], "subset": size,
                             "gained": int(rec["recovered"]), "planned": rec["planned"],
                             "reference": rec["reference"], "solved_again_against": list(rec["tried"])})
        self.records.append(summary.frame_record(fr, f + 1, result.images[k], before, tried, marks, dropped))
        self.records[-1]["light_change"] = light.to_dict()          # T9-SHADOW: every photo
        if verdict.state:
            self.records[-1]["ambiguity"] = verdict.to_dict()
        if carried is not None:
            self.records[-1]["carried"] = carried
        if self.progress is not None and tried:     # FIX-STATIC (D4): a photo the ladder worked on, its final counts
            photo_progress.send(self.progress, photo_progress.photo(f + 1, n_frames, fr.status, fr.flags,
                                                                    time.perf_counter() - self.t0, "ladder"))
        self.frames.append(fr)
        self.prev = fr


class Photos:
    """The per-frame seam of one solve (TRAIN9 unit T9-REAL-F, gap G10; lead ruling 282 (b)): `core.frame_loop` calls
    it after each photo it finishes (`FrameDone`), and it climbs that photo's ladder at once, before the engine solves
    the next photo, so the "after the ladder" line of a photo comes when the photo is done and not after the whole
    series. Values, marks and records are those of the ladder after the solve (`Ladder` is the one code; the engine
    keeps nothing the ladder changes). Photos wait, and the ladder runs after the solve as before, while no photo of
    the solve has kept a point (the engine may still refuse the series, FR-020, and a refused solve's ladder would be
    time lost) and for every photo of a solve that may yet be stopped (`on` False: a stated noise under its watch, or
    the pair noise check, `noise_choice.PairWatch`). The ladder's own solves report to the caller's frame watcher
    `outer`, not to this solve's photo count. An error of the ladder is kept and raised after the solve, where the
    ladder ran before (`raise_error`)."""

    def __init__(self, make, outer, on=lambda: True):
        self.make, self.outer, self.on = make, outer, on
        self.ladder: Ladder | None = None
        self.waiting: list = []
        self.error: BaseException | None = None
        self.closed = False                 # once a photo is left to the ladder after the solve, so is every later one

    def __call__(self, done) -> None:
        self.closed = self.closed or self.error is not None or not self.on()
        if self.closed:
            return
        try:
            self.waiting.append(done.frame - 1)
            res = done.result()                             # the frames so far, photo f at index f
            if self.ladder is None and not bool((res.status == Status.CONVERGED).any()):
                return                                      # no point kept yet: FR-020 may still refuse the solve
            if self.ladder is None:
                self.ladder = self.make(done.prepared, done.context)
            with photo_progress.outside(self.outer):
                while self.waiting:
                    f = self.waiting.pop(0)
                    self.ladder.photo(res, f, done.n_frames)
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001  (raised after the solve, as the ladder after the solve raised it)
            self.error = exc

    def raise_error(self) -> None:
        if self.error is not None:
            raise self.error
