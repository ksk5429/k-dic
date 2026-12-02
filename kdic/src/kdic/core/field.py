"""The field driver of Lab Release 1.0: the frame loop over grid, seeds, guide, dense points and references (plan S7;
ARCH 4.5, 6.2; spec 002 FR-019-FR-021).

Provenance: written by the S7 interface builder (step I0) and the S7 track C builder from plans/S7_LAB_TRACKS.md
sections 1-2 and KDIC_ARCHITECTURE.md 4.5 (specification level); no third-party code. A signature change is the
lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins them).

`run_field` computes the result in memory; `kdic.analyse` (commands/analyse.py) adds the checks before the run, the
run folder and the exports (it calls `prepare`, which seeds frame 1 before the run folder exists, then `solve_field`,
which reuses it and also returns the per-frame guides for guide.npz). The result's `blocks` are RESULT_BLOCKS:
- convention: `kdic.conventions.convention_block()`; settings: the effective settings echo (`to_document()`, with
  the applied rule, KR-026; its "requested": the settings as configured, ruling 25 (i)); execution; acceptance: the
  applied rule, gated_points its points converged above the gate of judged_points converged (S6.1-L, ruling 72 (d));
  noise_model: the noise document per pair;
- grid: {kind, spacing, ix, iy, shape, roi_pixels}; guide: per frame {key, digest, nodes, accepted, seeds};
- reference: {mode, gpg_names, lost_at_frame} (lost_at_frame: (P,) frame of loss, -1 alive; None for a single
  reference); diagnostics: {exit_reason, parent, rank} (F, P) (the solver's exit reason before acceptance);
  labels: {sigma, release, warnings} (the predicted-sigma label, an upper bound in incremental mode, or for FA-GN
  S6's FAGN_SIGMA_WITHHELD, every sigma NaN, rulings 18 and 19 (d); `kdic.release.
  LABEL`; run-level warnings: a seed used although ambiguous, KR-216, a frame without an accepted seed, KR-042, or a
  seed from the guide-neighbour fallback of a given position, L3; and, only when a frame after frame 1 had an
  ambiguous seed search, frame_events: per such frame {frame, event, rule, reason}, `core.run_record`, T8-NS);
- record: {class, reasons, sigma_withheld}; result_digest: S1 `result_digest` of the reported arrays; run_folder: None here.
The frame loop itself is plan S7b's `core.frame_loop` (I0 item 4: `prepare` and `solve_field` delegate to it, and it
calls this module's helpers); it calls the track A and B functions through their modules (grid.requested_points,
...), one call per pair and stage; every value comes from them or from `core.reference`, so a result is independent
of the thread count.
"""
from __future__ import annotations

import dataclasses
import hashlib
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numba
import numpy as np

from kdic.conventions import convention_block
from kdic.core import accept, compat_seed, gradient_cov, pairsolve, run_record, seed, seed_stretch, seed_track
from kdic.core import default_state
from kdic.core.fieldtypes import DenseSolution, FieldProgress, Guide, SolvedBatch, UnreadableImageError, read_input
from kdic.core.frame_report import seen as _report_frame
from kdic.core.subset import SubsetGeometry
from kdic.execution import Execution
from kdic.image import frame_cache
from kdic.io.images import ImageSeries, LoadedImage
from kdic.io.provenance import record_status
from kdic.io.runstore import sha256_file
from kdic.io.schema import result_digest
from kdic.metrology.uncertainty import FAGN_SIGMA_WITHHELD, PREDICTED_LABEL
from kdic.release import LABEL
from kdic.result import DisplacementResult
from kdic.settings_solve import USED_AMBIGUOUS
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import GuideNodes, Seed
    from kdic.settings import AnalysisSettings

RESULT_BLOCKS = ("convention", "settings", "execution", "acceptance", "noise_model", "grid", "guide", "reference",
                 "diagnostics", "labels", "record", "result_digest", "run_folder")
REPORTED = ("u", "v", "zncc", "status", "iterations", "sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "znssd_ratio",
            "flags", "sigma_u", "sigma_v", "cov_uv", "params")
ACCUMULATED = ("; accumulated in quadrature over the increments (KR-051): an upper bound, because consecutive "
               "increments share an image and their errors partly cancel (S7 review r1, CW-1; lead ruling 10)")
DENSE_POINTS_PER_THREAD = 128     # dense points per thread and block [prop]: about 0.6 s per block at S = 31 (GW-1)
DENSE_BLOCK_RANGE = (256, 16384)  # [prop]; the upper end is solve_dense's default


def dense_block(execution: Execution) -> int:
    """Points per dense block: DENSE_POINTS_PER_THREAD x the threads, within DENSE_BLOCK_RANGE, so a cancel waits
    about one block's time on any PC (SC-007; S7 review r1, GW-1). The block never changes a value (test B11)."""
    threads = execution.threads if execution.threads is not None else int(numba.config.NUMBA_NUM_THREADS)
    lo, hi = DENSE_BLOCK_RANGE
    return int(min(hi, max(lo, DENSE_POINTS_PER_THREAD * threads)))


def seed_warnings(guides, *, window: int | None = None, subset: int | None = None) -> list[str]:
    """Run-level sentences for the seeds used although ambiguous (KR-216; S7 review r1, CW-2), frame order: only with
    Seeding.uniqueness_ratio None or below 1.1, since the default refuses such a seed (lead ruling 11). A used seed at
    or above 1.1 is ambiguous by its second match (S7 check 3, CW-3). window, subset: the run's seed search window and
    measurement subset in px (route A, D-150a), named in each sentence when given."""
    out = []
    searched = "" if window is None else f" in the {window} px seed search window for the {subset} px subset"
    for f, g in enumerate(guides, 1):
        for s in g.seeds:
            own = s.method == seed_track.METHOD or getattr(s, "after_ambiguous", False)   # its own note (MERGE3A)
            if s.ambiguous and not s.refused and not own:
                why = (f"below {seed.AMBIGUITY_RATIO}" if s.uniqueness < seed.AMBIGUITY_RATIO else
                       "but a second place also passes the acceptance")
                out.append(f"frame {f}, ROI component {s.component}: {USED_AMBIGUOUS} "
                           f"(uniqueness {s.uniqueness:.3g}{searched}, {why}), because no other candidate "
                           "gave a unique match; on a repeated pattern the field may be off by one period (KR-216); "
                           "fix: place a seed on unique texture, or keep Seeding.uniqueness_ratio at its default "
                           f"{seed.AMBIGUITY_RATIO} to refuse it")
    return out


# ------------------------------------------------------------------ inputs
@dataclasses.dataclass(frozen=True)
class Inputs:
    """The run's images: items (paths, LoadedImage or 2-D arrays), names, sha256 and full paths (None: array)."""

    items: tuple
    names: tuple[str, ...]
    sha256: tuple[str, ...]
    paths: tuple[str | None, ...]


def inputs(images) -> Inputs:
    """Names and hashes of `images` (paths, LoadedImages or an ImageSeries; arrays hashed like solve_points). A file
    that cannot be opened (no permission, held open by another program) is an `UnreadableImageError` (S7 check 5)."""
    if isinstance(images, (str, Path, np.ndarray)):
        raise TypeError("images must be a sequence of images (paths, LoadedImages or arrays) or an ImageSeries")
    items = tuple(images.images if isinstance(images, ImageSeries) else images)
    names, shas, paths = [], [], []
    for i, obj in enumerate(items):
        if isinstance(obj, (str, Path)):
            p = Path(obj)
            if not p.is_file():
                raise FileNotFoundError(f"image not found: {p}")
            try:
                sha = sha256_file(p)
            except OSError as exc:
                raise UnreadableImageError(p, exc) from exc
            names.append(p.name), shas.append(sha), paths.append(str(p.resolve()))
        elif isinstance(obj, LoadedImage):
            names.append(obj.info.name), shas.append(obj.info.sha256), paths.append(str(Path(obj.info.path).resolve()))
        else:
            arr = np.asarray(obj)
            if arr.ndim != 2:
                raise TypeError(f"image {i} must be a path, a LoadedImage or a 2-D array, got shape {arr.shape}")
            h = hashlib.sha256(f"{arr.dtype.str}|{arr.shape}|".encode("ascii") + np.ascontiguousarray(arr).tobytes())
            names.append(f"image {i} (array)"), shas.append(h.hexdigest()), paths.append(None)
    return Inputs(items, tuple(names), tuple(shas), tuple(paths))


def _load(item):
    return read_input(item) if isinstance(item, (str, Path)) else item


def _shape(img) -> tuple[int, int]:
    return tuple(int(s) for s in (img.data if isinstance(img, LoadedImage) else np.asarray(img)).shape)


# ------------------------------------------------------------------ helpers of the frame loop
def _scatter(sol: DenseSolution, idx: np.ndarray, big_x, big_y, n_p: int) -> DenseSolution:
    """The pair's dense solution over all P points: points not solved (lost earlier) are NOT_REACHED with NaN."""
    p = big_x.size
    if idx.size == p:
        return sol
    b = sol.batch

    def full(value, fill, dtype, tail=()):
        a = np.full((p,) + tail, fill, dtype=dtype)
        a[idx] = value
        return a
    nan, nr = np.nan, Status.NOT_REACHED
    xs, ys = np.array(big_x, dtype=float), np.array(big_y, dtype=float)   # unsolved points keep X, Y
    xs[idx], ys[idx] = b.xs, b.ys
    batch = SolvedBatch(xs=xs, ys=ys, q=full(b.q, nan, float, (n_p,)), params=full(b.params, nan, float, (n_p,)),
                        exit_reason=full(b.exit_reason, nr, np.int8), status=full(b.status, nr, np.int8),
                        zncc=full(b.zncc, nan, float), znssd_ratio=full(b.znssd_ratio, nan, float),
                        iterations=full(b.iterations, 0, np.int32), sigma_u=full(b.sigma_u, nan, float),
                        sigma_v=full(b.sigma_v, nan, float), cov_uv=full(b.cov_uv, nan, float),
                        r_t=full(b.r_t, nan, float, b.r_t.shape[1:]),            # S7b D's r_t carrier (F6)
                        gradient_cov=full(b.gradient_cov, nan, float, b.gradient_cov.shape[1:]))   # S8 A-H1
    return DenseSolution(batch=batch, parent=full(sol.parent, -1, np.int64), rank=full(sol.rank, -1, np.int16),
                         flags=full(sol.flags, 0, np.uint16))


def _guide_batch(g: Guide, basis, scale: float) -> SolvedBatch:
    """The guide as a SolvedBatch at its nodes (true-derivative params), for the guide-node track."""
    order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
    n = g.nodes.n
    nan = np.full(n, np.nan)
    return SolvedBatch(xs=g.nodes.xs, ys=g.nodes.ys, q=g.q, params=g.q / scale ** order, exit_reason=g.status,
                       status=g.status, zncc=g.zncc, znssd_ratio=nan, iterations=np.zeros(n, np.int32), sigma_u=nan,
                       sigma_v=nan, cov_uv=nan)


def _frame_arrays(sol: DenseSolution, basis, track) -> dict[str, np.ndarray]:
    b, m = sol.batch, basis.n_mono
    out = {"zncc": b.zncc, "znssd_ratio": b.znssd_ratio, "status": b.status, "iterations": b.iterations,
           "flags": sol.flags, "exit_reason": b.exit_reason, "parent": sol.parent, "rank": sol.rank}
    if track is None:                                   # single reference: the pair's own warp at X
        p = b.params
        out.update(u=p[:, 0], v=p[:, m], sf_dudx=p[:, 1], sf_dudy=p[:, 2], sf_dvdx=p[:, m + 1], sf_dvdy=p[:, m + 2],
                   sigma_u=b.sigma_u, sigma_v=b.sigma_v, cov_uv=b.cov_uv, params=p)
    else:                                               # incremental: the composed track, F_0k - I
        f = track.F
        out.update(u=track.u, v=track.v, sf_dudx=f[:, 0, 0] - 1.0, sf_dudy=f[:, 0, 1], sf_dvdx=f[:, 1, 0],
                   sf_dvdy=f[:, 1, 1] - 1.0, sigma_u=np.sqrt(track.var_u), sigma_v=np.sqrt(track.var_v),
                   cov_uv=track.cov_uv)
    block = gradient_cov.kept(b.gradient_cov if track is None else track.gradient_cov)   # A-H1: CONVERGED only
    if block is not None:
        out["gradient_cov"] = np.where((b.status == Status.CONVERGED)[:, None, None], block, np.nan)
    return _report_frame(out)                           # a read-only report to kdic.frame_reports' watcher, if any


def _seed_doc(s) -> dict:
    return {"node": s.node, "component": s.component, "method": s.method, "zncc": s.zncc, "uniqueness": s.uniqueness,
            "angle_deg": s.angle_deg, "ambiguous": s.ambiguous, "refused": s.refused, **seed_stretch.doc(s)}


def _effective(settings: AnalysisSettings, rules) -> AnalysisSettings:
    """The settings echo: the applied PROVISIONAL rule in place of the default's (KR-026; `accept.echo_settings`)."""
    applied = next((r for r in rules if default_state.is_default(r.state)), None)
    return settings if applied is None else accept.echo_settings(settings, applied)


# ------------------------------------------------------------------ before the frame loop
@dataclasses.dataclass(frozen=True, eq=False)
class Prepared:
    """A run before its frame loop: the inputs, the pair plan, frame 0's ROI, points and guide nodes, the job key, and
    frame 1's current image, `PairSolver` and seeds. `kdic.analyse` prepares before the run folder exists, so an
    ambiguous frame-1 seed refuses the run before it starts (KR-216; lead ruling 11); the run then reuses frame 1."""

    src: Inputs
    plan: tuple[tuple[int, int], ...]
    execution: Execution
    geometry: SubsetGeometry
    first: LoadedImage | np.ndarray
    shape: tuple[int, int]
    roi0: np.ndarray | None
    points: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]     # X, Y, ix, iy (`grid.requested_points`)
    nodes0: GuideNodes
    job_key: str
    current: LoadedImage | np.ndarray
    solver: pairsolve.PairSolver
    seeds: tuple[Seed, ...]
    seed_note: str | None = None          # frame 1's note (`_seeds`): NoAcceptedSeed if it did not stop the run, or L3


def _seeds(solver, nodes, settings: AnalysisSettings, job_key: str, frame: int, n_frames: int, progress, cancel, *,
           whole_run: bool = False, recovers: bool = False, track=None) -> tuple[tuple[Seed, ...], str | None]:
    """`find_seeds` of one frame between its two "seeding" progress steps; an `AmbiguousSeed` names the frame. Returns
    the seeds and the frame's note: when none was accepted, the `NoAcceptedSeed` sentence (raised instead when
    `whole_run`: the run can then accept nothing; S7 seed test A9), else `seed.neighbour_note` (L3, ruling 72 (f)).
    track: None (the strict profile: an `AmbiguousSeed` is raised at any frame, lead ruling 11), or the pair's
    `seed_track.Track` (the robust profile, TRAIN8 T8-NS (a)): frame 1 is still raised, and at a later frame the run
    goes on with `seed_track.after_ambiguous`'s seeds and note."""
    if progress is not None:
        progress(FieldProgress(frame, n_frames, "seeding", 0, 1))
    seen = seed.Attempts(solver)
    try:
        seeds = (compat_seed if settings.compat.tm_sqdiff_seed else seed).find_seeds(   # track X (KR-140)
            seen, nodes, settings.seeding, job_key=job_key, cancel=cancel)
    except seed.AmbiguousSeed as exc:
        if frame == 1 or track is None:
            raise exc.at(frame) from None
        seeds, note = seed_track.after_ambiguous(exc.at(frame), seen, nodes, settings, guesses=track.guesses,
                                                 cancel=cancel)
        if progress is not None:
            progress(FieldProgress(frame, n_frames, "seeding", 1, 1))
        return seeds, note
    note = seed.neighbour_note(frame, seen, nodes, settings.seeding, seeds)
    if seeds and all(s.refused for s in seeds):
        refusal = seed.NoAcceptedSeed(frame, seen.statuses, len(seeds), settings.solver.max_iter, whole_run=whole_run,
                                      series=settings.reference.mode, window=settings.seed_window,
                                      subset=settings.subset.size,                # route A (lead ruling 196 GW-1)
                                      recovers=recovers)                          # its words: the profile's (FIX-GATE)
        if whole_run:
            raise refusal
        note = str(refusal)
    if progress is not None:
        progress(FieldProgress(frame, n_frames, "seeding", 1, 1))
    return seeds, note


def prepare(images, settings: AnalysisSettings, *, roi_mask_image=None, noise=None, execution=None, progress=None,
            cancel=None, full_scale=None, context=None) -> Prepared:
    """Everything `solve_field` needs before frame 2, frame 1's pair and seeds included (arguments as `run_field`;
    context: plan S7b's `core.frame_context.FrameContext`, None for a run without one). Raises `seed.AmbiguousSeed`
    naming frame 1 (lead ruling 11), `seed.NoAcceptedSeed` when frame 1 has no accepted seed and the run has one frame
    or an incremental reference (nothing could be accepted; S7 seed test A9), and ValueError on a refused setting or
    input. The body is plan S7b's `core.frame_loop.prepare` (I0 item 4)."""
    from kdic.core import frame_context, frame_loop  # noqa: PLC0415  (frame_loop imports this module)
    ctx = frame_context.context_for(settings) if context is None else context
    return frame_loop.prepare(images, settings, roi_mask_image=roi_mask_image, noise=noise, execution=execution,
                              progress=progress, cancel=cancel, full_scale=full_scale, context=ctx)


# ------------------------------------------------------------------ the frame loop (plan S7b: core.frame_loop)
@frame_cache.scoped                             # X6-PERF: each image's whole-frame products once per run
def solve_field(images, settings: AnalysisSettings, *, roi_mask_image=None, noise=None, execution=None, progress=None,
                cancel=None, full_scale=None, prepared: Prepared | None = None, context=None,
                ) -> tuple[DisplacementResult, tuple[Guide, ...]]:
    """`run_field` with the per-frame guides (for the run folder's guide.npz). prepared: `prepare`'s result for the
    same arguments (`kdic.analyse` passes it), else prepared here; context as in `prepare`. The loop is plan S7b's
    `core.frame_loop.run` (I0 item 4)."""
    from kdic.core import frame_context, frame_loop  # noqa: PLC0415  (frame_loop imports this module)
    ctx = frame_context.context_for(settings) if context is None else context
    pre = prepared if prepared is not None else frame_loop.prepare(
        images, settings, roi_mask_image=roi_mask_image, noise=noise, execution=execution, progress=progress,
        cancel=cancel, full_scale=full_scale, context=ctx)
    result, guides, _ = frame_loop.run(pre, settings, noise=noise, execution=execution, progress=progress,
                                       cancel=cancel, full_scale=full_scale, context=ctx)
    return result, guides


def _check_accepted(status: np.ndarray, guides, notes=(), outcome=None) -> None:
    """FR-020: raises `run_record.NoPointAccepted` (a ValueError) when no point of any frame was accepted. outcome:
    the frame loop's return value for this run, which the error carries so that the run folder is still written
    with every point's status (TRAIN8 T8-NS (b))."""
    if (status == Status.CONVERGED).any():
        return
    counts = Counter(Status(int(s)).name for s in status.ravel().tolist())
    refused = sum(s.refused for g in guides for s in g.seeds)
    reasons = ", ".join(f"{name} {n}" for name, n in sorted(counts.items()))
    check = ("check the ROI, the subset size, the noise level and the images" if any(g.seeds for g in guides) else
             "no guide node exists, so nothing was solved: the ROI holds no part with a full subset")      # CF-1
    raise run_record.NoPointAccepted(
        f"no point was accepted in any of the {status.shape[0]} frames (FR-020): exit reasons {reasons}; "
        f"{refused} seed(s) refused; {check}" + "".join(f"\n- {n}" for n in notes),
        counts=counts, frames=status.shape[0], refused_seeds=refused, outcome=outcome)


def _result(settings, execution, src, plan, grid_pts, stacked, guides, solvers, track, shape, roi0, notes=(),
            extra=None, gated=0):
    """extra: plan S7b's items (`core.frame_loop`): "arrays" (residual_norm) and the items nested in the
    diagnostics, reference and labels blocks, all outside REPORTED and the result digest. gated: the run-basis points
    converged above the acceptance gate over all frames (`PairSolver.gated_count`; ruling 13, CW-1)."""
    big_x, big_y, ix, iy = grid_pts
    present = {k: stacked[k] for k in REPORTED if k in stacked}
    common = dict(x=big_x, y=big_y, images=src.names, image_sha256=src.sha256, frame_index=[k for k, _ in plan],
                  pair_ref_index=[r for _, r in plan])
    probe = DisplacementResult(**common, **present)
    rules = [s.rule for s in solvers]
    rule_docs = [r.to_dict() for r in rules]
    record_class, reasons = record_status(execution)
    diagnostics = {k: stacked[k] for k in ("exit_reason", "parent", "rank")}
    for a in diagnostics.values():
        a.setflags(write=False)
    lost = None if track is None else track.lost_at
    withheld = FAGN_SIGMA_WITHHELD if settings.shape_function.solver == "fagn" else None   # rulings 18, 19 (d)
    blocks = {
        "convention": convention_block(),
        "settings": {**_effective(settings, rules).to_document(), "requested": settings.to_dict()},
        "execution": {**execution.to_dict(), "fastmath": execution.profile == "fast"},
        "acceptance": {**(rule_docs[0] if all(d == rule_docs[0] for d in rule_docs) else {"per_frame": rule_docs}),
                       "gated_points": gated,            # over all frames, as solve_points' block (ruling 13, CW-1)
                       "judged_points": int(np.count_nonzero(diagnostics["exit_reason"] == Status.CONVERGED))},
        "noise_model": [dict(s.noise_doc) for s in solvers],
        "grid": {"kind": settings.points.kind, "spacing": settings.points.spacing, "ix": np.asarray(ix).tolist(),
                 "iy": np.asarray(iy).tolist(), "shape": list(shape),
                 "roi_pixels": None if roi0 is None else int(np.count_nonzero(roi0))},
        "guide": [{"key": g.key, "digest": g.digest(), "nodes": int(g.nodes.n),
                   "accepted": int(np.count_nonzero(g.status == Status.CONVERGED)),
                   "seeds": [_seed_doc(s) for s in g.seeds], "seed_window": settings.seed_window,    # route A
                   "measurement_subset": settings.subset.size} for g in guides],
        "reference": {"mode": settings.reference.mode, "gpg_names": list(settings.reference.gpg_names()),
                      "lost_at_frame": lost},
        "diagnostics": diagnostics,
        "labels": {"sigma": withheld or PREDICTED_LABEL + (ACCUMULATED if track is not None else ""),
                   "release": LABEL, "warnings": seed_warnings(guides, window=settings.seed_window,
                                                               subset=settings.subset.size) + list(notes),
                   **run_record.frame_events(notes)},         # T8-NS (a): only when a frame has an event
        "record": {"class": record_class, "reasons": list(reasons), "sigma_withheld": withheld},
        "result_digest": result_digest({k: getattr(probe, k) for k in present}),
        "run_folder": None,
    }
    extra = {} if extra is None else extra
    for name in ("diagnostics", "reference", "labels"):
        blocks[name] = {**blocks[name], **extra.get(name, {})}
    return DisplacementResult(**common, **present, **extra.get("arrays", {}), blocks=blocks,
                              gradient_cov=stacked.get("gradient_cov"))                # S8 A-H1


def run_field(images, settings: AnalysisSettings, *, roi_mask_image=None, noise=None, execution=None, progress=None,
              cancel=None, full_scale=None) -> DisplacementResult:
    """The displacement field of `images` (images[0] the reference, D-64e) on `settings.points`.

    Per pair of `core.reference.pair_plan`: `PairSolver.build`, `core.grid` nodes (frame 0, or `moved_nodes` in
    incremental mode), `find_seeds`, `guide_key` and `build_guide`, `solve_dense`, then `compose` (incremental).
    Returns a `DisplacementResult` of shape (F, P), F = N - 1, with the blocks above. progress: None or a callable
    receiving `FieldProgress`; cancel: anything with `is_set()`, checked between batches (raises `Cancelled`).
    Raises `run_record.NoPointAccepted` (a ValueError) with the reason when no point is accepted (FR-020). This
    function runs the strict profile (`frame_context.context_for`); `solve_field` takes a context.
    """
    return solve_field(images, settings, roi_mask_image=roi_mask_image, noise=noise, execution=execution,
                       progress=progress, cancel=cancel, full_scale=full_scale)[0]
