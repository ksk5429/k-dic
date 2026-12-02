"""The run folder of `kdic.analyse` (plan S7b section 1, "Run folder"; contract
`validation/contracts/kdic_s7b_outputs.schema.json`): the result files' formats, guide.npz, the sidecars
diagnostics.json and diagnostics.npz (in every run folder) and residual_field.npz (when the context asks for it),
provenance.json and the manifest, written last (`_outputs`); the index and settings (`_open`), cancelled.json,
crash.json (`_crash`) and a frame-1 refusal's small folder (`write_refusal_folder`). Each sidecar is written after the
result files and before provenance.json, is listed in provenance's output files and in the manifest, and carries the
run_id, the result_digest and `release_identity()` (STAGE_B_SEAMS F13; KR-201). `commands._analyse_run`, which runs
the frame loop, re-exports every name here, and its callers (the robust driver, the facade, the tests) read them there.

Provenance: moved unchanged in behaviour by the TRAIN9 T9-SPLIT builder (gap G18, ruling 4361 q6) from
`commands/_analyse_run.py` (moved there by the S7b I0 agent from `commands/analyse.py`, plans/S7B_TRACKS.md sections
1-2, specification level); no third-party code. A leading underscore, so `commands.discover()` skips it.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from kdic.commands import analyse as an
from kdic.core import adaptive_subset, compat, field, gradient_cov, run_record
from kdic.core.fieldtypes import FieldProgress, raise_if_cancelled
from kdic.image import average
from kdic.io import export as ex
from kdic.io import provenance
from kdic.io.images import ImageSeries
from kdic.io.provenance import build_provenance
from kdic.io.runstore import RunStore, sha256_file
from kdic.io.schema import save_npz
from kdic.release import release_identity
from kdic.robust import profile as robust_profile
from kdic.seeds import local_job_key
from kdic.settings import AnalysisSettings

if TYPE_CHECKING:
    from kdic.core.frame_loop import FrameExtras

DIAGNOSTICS, DIAGNOSTICS_NPZ, RESIDUAL_FIELD = "diagnostics.json", "diagnostics.npz", "residual_field.npz"
SCHEMAS = {DIAGNOSTICS: "kdic-run-diagnostics/1", DIAGNOSTICS_NPZ: "kdic-run-diagnostics-arrays/1",
           RESIDUAL_FIELD: "kdic-residual-field/1"}


def _formats(export) -> tuple[str, ...]:
    """The result files of the run folder, npz first, always. Checked against `analyse.RESULT_FILES`, not the export
    formats, so a format that only `k-dic export` writes (MAT, once track W adds it) is refused with that fix, never
    dropped (plan S7b section 2, I0 item 4)."""
    asked = (export,) if isinstance(export, str) else tuple(export)
    bad = [f for f in asked if f not in an.RESULT_FILES]
    if bad:
        later = [f for f in bad if f in ex.FORMATS or f in ("mat", "mat73")]
        fix = (f"write it from the run folder: k-dic export RUN --format {later[0]}" if later else
               f"choose from {', '.join(an.RESULT_FILES)}")
        raise ValueError(f"export format(s) {bad}: analyse writes {', '.join(an.RESULT_FILES)} into the run folder; "
                         f"fix: {fix}")
    return ("npz",) + tuple(f for f in ("h5", "csv") if f in asked)              # npz first, always


def _guide_arrays(guides, digests) -> dict[str, np.ndarray]:
    out = {"keys": np.array([g.key for g in guides]), "digests": np.array(digests)}
    for f, g in enumerate(guides, 1):
        pre = f"frame{f:05d}_"
        out.update({pre + "xs": g.nodes.xs, pre + "ys": g.nodes.ys, pre + "valid": g.nodes.valid,
                    pre + "component": g.nodes.component, pre + "q": g.q, pre + "status": g.status,
                    pre + "zncc": g.zncc, pre + "parent": g.parent, pre + "round": g.round})
    return out


def _plain(obj):
    """A JSON-safe copy: numpy scalars as Python values, non-finite floats as null (strict JSON)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _run_id(store: RunStore) -> str:
    """provenance.json's run_id (`io.provenance.build_provenance`: local-<job key[:16]> of the inputs and the
    requested settings_id, which settings.json holds)."""
    sid = json.loads((store.root / "settings.json").read_text(encoding="utf-8"))["settings_id"]
    return f"local-{local_job_key([e.sha256 for e in store.entries], sid)[:16]}"


def _per_image(result, per_frame: list[dict]) -> list[dict]:
    """masks.saturated_pixels: per image of the result (images[0] first) its saturated pixels and their sources."""
    out = [{"image": name, "pixels": None, "sources": []} for name in result.images]
    for f, m in enumerate(per_frame):
        for side, index in (("reference", int(result.pair_ref_index[f])), ("current", int(result.frame_index[f]))):
            if out[index]["pixels"] is None and m["saturated_pixels"][side] is not None:
                out[index].update(pixels=m["saturated_pixels"][side], sources=list(m["sources"][side]))
    return out


def _saturation_sentence(masks: dict, per_image: list[dict], solutions: int) -> str | None:
    """masks.saturation_exclusion: the argument for PREP's `preprocessing_section(..., saturation_exclusion=)` (D-75c,
    D-81b; lead ruling 46 (e)): None when the engine applies no exclusion (track M's stub state; PREP's section then
    says the saturated pixels entered the correlation), else the engine's exclusion in one sentence."""
    if masks["state"] == "stub":
        return None
    found = [p for p in per_image if p["pixels"]]
    sources = sorted({s for p in found for s in p["sources"]})
    seen = (f"{sum(p['pixels'] for p in found)} saturated pixels in {len(found)} of {len(per_image)} images "
            f"(sources: {', '.join(sources)})") if found else "no saturated pixel in any image"
    if "min_usable_share" not in masks:         # the strict profile: D-75c's rule (FIX-GATE, ruling 240 D1)
        return (f"saturation exclusion (D-75c): {masks['masked_points']} of {solutions} point solutions MASKED with "
                f"flag SATURATED, their subset plus a margin of {masks['exclusion_margin_px']} px touching a saturated "
                f"pixel; {seen}")
    return (f"saturation (D-166e): clipped pixels left out of each subset's correlation; "
            f"{masks['flagged_points']} of {solutions} point solutions kept with flag SATURATED (their subset holds a "
            f"saturated or left-out pixel; share per point in diagnostics.npz), {masks['masked_points']} MASKED with flag "
            f"SATURATED (fewer than {masks['min_usable_share']:.0%} of the subset's pixels usable); {seen}")


def write_diagnostics(store: RunStore, result) -> tuple[str, str]:
    """Write diagnostics.json (kdic-run-diagnostics/1) and diagnostics.npz (its per-point arrays: tests uint8 (F, P),
    prior_status int8 (F, P), saturated bool (F, P), and under the robust profile saturated_share float64 (F, P),
    D-166e) of `result` into the run folder; returns their names."""
    diag, ref = result.blocks["diagnostics"], result.blocks["reference"]
    disc = {k: v for k, v in diag["discontinuity"].items() if k not in ("tests", "prior_status")}
    masks = {k: v for k, v in diag["masks"].items() if k not in ("saturated", "saturated_share")}
    per_image = _per_image(result, masks["per_frame"])
    masks = {**masks, "saturated_pixels": per_image,
             "saturation_exclusion": _saturation_sentence(masks, per_image, result.n_frames * result.n_points)}
    head = {"run_id": _run_id(store), "result_digest": result.blocks["result_digest"], "release": release_identity()}
    doc = {"schema": SCHEMAS[DIAGNOSTICS], **head, "frames": result.n_frames, "points": result.n_points,
           "discontinuity": disc, "masks": masks, "compat": diag["compat"],
           "reference": {k: ref.get(k) for k in ("mode", "average_n", "reference_images", "update_frames", "schedule",
                                                 "trigger", "k_upd", "noise_note")},
           "labels": {"guide": result.blocks["labels"].get("guide")}}
    store.write_json(DIAGNOSTICS, _plain(doc))
    meta = json.dumps(_plain({"schema": SCHEMAS[DIAGNOSTICS_NPZ], **head}), sort_keys=True)
    share = {} if "saturated_share" not in diag["masks"] else {"saturated_share": diag["masks"]["saturated_share"]}
    save_npz(store.root / DIAGNOSTICS_NPZ, {"tests": diag["discontinuity"]["tests"],
                                            "prior_status": diag["discontinuity"]["prior_status"],
                                            "saturated": diag["masks"]["saturated"], **share,
                                            "meta_json": np.array(meta)})
    return DIAGNOSTICS, DIAGNOSTICS_NPZ


def _residual_field(store: RunStore, result, extras: FrameExtras | None) -> list[str]:
    """residual_field.npz when the run computed the per-pixel residual (`FrameContext.residual_field`)."""
    if extras is None or all(f is None for f in extras.residual_fields):
        return []
    shape = tuple(result.blocks["grid"]["shape"])
    fields = np.stack([np.full(shape, np.nan) if f is None else np.asarray(f, np.float64)
                       for f in extras.residual_fields])
    meta = {"schema": SCHEMAS[RESIDUAL_FIELD], "run_id": _run_id(store), "result_digest": result.blocks["result_digest"],
            "release": release_identity(), "unit": "1",
            "frames": result.n_frames, "shape": list(shape)}
    save_npz(store.root / RESIDUAL_FIELD, {"residual_field": fields,
                                           "meta_json": np.array(json.dumps(_plain(meta), sort_keys=True))})
    return [RESIDUAL_FIELD]


def _scope(store: RunStore, settings, result, formats, roi_mask_image=None):
    """The run's scope state for its own result files (unit SCOPE-LINE), which are written before provenance.json:
    `run_scope` with the inputs that `_folder_scope.scope_state` reads of the finished folder, from memory, so both are
    one state (an odd scope.json included). None without a matching verification record: nothing is computed then (with
    one, the reference image is read and measured here and again by `build_provenance`, whose arguments these are). A scope.json that does not load gives "outside" with
    UNREADABLE_REASON, so the run keeps its files (`_folder_scope.build_scope`, which the later `folder_scope` shares).
    The package is hashed once here (`identity.one_identity`, unit SCOPE-LINE-2)."""
    from kdic.identity import code_identity, one_identity  # noqa: PLC0415
    from kdic.verification import load_record, record_state  # noqa: PLC0415
    with one_identity():
        record = load_record()
        if record_state(record) != "matched":
            return None
        from kdic.analysis_profile import analysis_profile  # noqa: PLC0415
        from kdic.commands import _folder_scope, report  # noqa: PLC0415
        from kdic.image.preprocess_positions import crop_of  # noqa: PLC0415
        from kdic.report.scope import run_scope  # noqa: PLC0415
        scope, unloadable = _folder_scope.build_scope(record)
        if unloadable is not None:                       # the build's scope.json does not load: the run is kept
            return unloadable
        pattern, _ = provenance.pattern_record(store.entries, settings.roi, store.image_base, roi_mask_image,
                                               crop=crop_of(settings.image_filtering))
        try:
            return run_scope(result.blocks["settings"]["settings"], record=record, scope=scope, pattern=pattern,
                             profile=analysis_profile(result),
                             applied_acceptance=result.blocks.get("acceptance") if "npz" in formats else None,
                             run_identity=code_identity(), record_class=result.blocks["record"])
        except _folder_scope._bad(report):       # as `folder_scope` reads it: the run is never lost to its scope line
            return _folder_scope._unreadable("provenance.json holds a block of the wrong type", record)


def _outputs(store: RunStore, settings, result, guides, formats, execution, wall, progress, cancel,
             extras: FrameExtras | None = None, averaged=None, roi_mask_image=None) -> None:
    n_f = result.n_frames
    names = ["guide.npz"] + [an.RESULT_FILES[f] for f in formats]
    step = (lambda i: None) if progress is None else (
        lambda i: progress(FieldProgress(n_f, n_f, "export", i, len(names) + 1)))
    digests = [g["digest"] for g in result.blocks["guide"]]
    raise_if_cancelled(cancel)
    save_npz(store.root / "guide.npz", _guide_arrays(guides, digests))
    step(1)
    paths = [e.path for e in store.entries]
    if averaged is not None:                    # rule 5: images[0] is the run folder's reference_average.tif
        paths = [str(store.root / average.NAME)] + paths[averaged.n:]
    scope_state = _scope(store, settings, result, formats, roi_mask_image)
    for i, fmt in enumerate(formats, 2):
        raise_if_cancelled(cancel)
        ex.export_result(result, store.root / an.RESULT_FILES[fmt], fmt, image_paths=paths, scope_state=scope_state)
        step(i)
    robust_side = robust_profile.sidecars(store, result)   # RQ8: robust.json, robust.npz ([] for a strict run)
    raise_if_cancelled(cancel)
    side = [*write_diagnostics(store, result), *_residual_field(store, result, extras),   # before provenance (F13)
            *([run_record.REFUSAL] if (store.root / run_record.REFUSAL).is_file() else []),   # FR-020 (T8-NS (b))
            *([] if averaged is None else average.write_reference(store, averaged)),
            *[p.name for p in (gradient_cov.write_sidecar(store.root, result),) if p is not None],   # S8 A-H1 (F13)
            *adaptive_subset.write_sidecar(store.root, result)]                      # unit RQ5: [] without its block
    prov = build_provenance(settings=settings, execution=execution, entries=store.entries, routines=("seed_features",),
                            timings={"wall_s": wall, "compute_s": wall},
                            output_files=[(n, sha256_file(store.root / n)) for n in ["settings.json", *names, *side,
                                                                                       *robust_side]],
                            result_digest=result.blocks["result_digest"], portable=store.image_base is not None,
                            roi=None if settings.roi is None else settings.to_dict()["roi"],
                            image_base=store.image_base, roi_mask_image=roi_mask_image)
    keys = json.dumps([g.key for g in guides]).encode("ascii")
    prov = {**prov, "settings": {**prov["settings"], "effective": result.blocks["settings"]["settings"],
                                 "guide_key": hashlib.sha256(keys).hexdigest()}}
    if compat.switches_on(settings):                     # track X (KR-140): the profile and the switches on
        prov = {**prov, "compat": compat.block(settings)}
    store.write_json("provenance.json", prov)
    step(len(names) + 1)
    raise_if_cancelled(cancel)
    store.finalize_manifest()


def write_refusal_folder(out, images, settings: AnalysisSettings | None, refusal: BaseException, *,
                         image_base=None) -> Path:
    """Record a frame-1 seeding refusal on request (TRAIN8 T8-NS (a)): `run` itself writes nothing then (lead ruling
    11), so a caller that wants the record gives the ValueError `run` raised ("the analysis cannot start", caused by
    `seed.AmbiguousSeed` or `seed.NoAcceptedSeed`) with the run's images and settings and a new folder `out`. The
    folder is closed and small: index.json, settings.json and refusal.json (`run_record.refusal_doc`); it has no
    manifest, because it holds no result (`kdic.run_state` reads it "incomplete", `run_record.outcome` "refused")."""
    if not run_record.seeding_refusal(refusal):
        raise ValueError("write_refusal_folder records a frame-1 seeding refusal (KR-216 or KR-042) only")
    settings = AnalysisSettings() if settings is None else settings
    if not isinstance(images, (str, Path, np.ndarray, ImageSeries)):
        images = tuple(images)
    store = RunStore.create(out)
    _open(store, field.inputs(images), settings, image_base)
    store.write_json(run_record.REFUSAL, _plain(run_record.refusal_doc(refusal, release=release_identity())))
    return store.root


def _crash(store: RunStore, exc: BaseException, phase: str, stage, settings: AnalysisSettings, t0: float) -> None:
    """crash.json of a run that ended in `exc` (`run_record.write_crash`); the exception then carries the note
    `run_record.CRASH_NOTE` with the file's path, which `k-dic analyse` reads to name the record."""
    if run_record.write_crash(store, exc, phase=phase, stage=stage, settings=settings, t0=t0,
                              release=release_identity):
        exc.add_note(f"{run_record.CRASH_NOTE} {store.root / run_record.CRASH}")


def _open(store: RunStore, src, settings: AnalysisSettings, image_base=None) -> None:
    """Write the run folder's index (it refuses a folder inside an image folder; a base makes it portable), settings."""
    store.register_series(src.paths, base=image_base)
    store.write_json("settings.json", settings.to_document())


def _cancelled(store: RunStore, t0: float) -> None:
    store.write_json(an.CANCELLED, {"state": "cancelled", "reason": "cancelled by the caller (FR-019)",
                                    "elapsed_s": time.perf_counter() - t0})
