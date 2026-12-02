"""The run half of the `kdic.api` facade the GUI imports (spec 002 plan, lead ruling 1; contracts/kdic_engine_api.md
5, 7, 8, 10; tasks T009(b)-(d), T013, T014, T016's Python twin): `check_run`, `run_analysis`, `strain`,
`noise_floor` and `replay_run`.

Provenance: written by the lane API builder from spec 002 FR-010, FR-018-FR-023, FR-027, FR-029, FR-030 and the
contract (specification level), over S7's `kdic.analyse` and run folder and ENG-3's `metrology/strain.py` and
`metrology/floors.py`; no third-party code. The facade computes no number: every array is the engine's.

`run_analysis` is `kdic.analyse` plus T009's keywords. S7 owns `analyse` and pins its signature
(test_s7_interfaces.py), so the record, labels and interface go into `run_info.json`, written after the manifest
and bound to it by the manifest's sha256 (and the result digest): a run folder with a manifest is complete, and its
run record names exactly that manifest. A run that ends in an error gets `error.json` with the reason (T009(d));
`kdic.run_state` still reads it "incomplete", never complete.

The analysis profile (D-167a; `kdic.robust.profile`): `run_analysis` is a library call, so its default is STRICT
(profile=None, as `kdic.analyse`); the user entry points (`k-dic run`, the window) name the robust profile, their
default. run_info.json records the profile that made the run as "analysis_profile" (never the bare "profile", which
is the execution profile), and `replay_run` re-creates a run under it (a run_info.json without it is strict).

`strain` and `noise_floor` are `kdic.api_measures`', `replay_run` is `kdic.api_replay`'s (moved by unit T9-SPLIT;
re-exported here, where `kdic.api`, `k-dic run` and the tests read them).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from kdic.api_inputs import argument_refusals, full_scale_refusals, listed_twice, preview_points
from kdic.api_measures import NOT_MEASURED, NoiseFloor, Strain, noise_floor, strain  # noqa: F401  (T9-SPLIT)
from kdic.api_refusals import (NO_FIELD_RULE, POINT_LIST_RULE, S6_FULL_SCALE, Refusal, RunRefused, from_run_error,
                                make, refusal_from_engine)
from kdic.api_replay import ReplayResult, replay_run  # noqa: F401  (moved by T9-SPLIT; read here by its old name)
from kdic.commands import _analyse_run
from kdic.commands import analyse as an
from kdic.core import field
from kdic.core.fieldtypes import Cancelled, UnreadableImageError
from kdic.execution import Execution
from kdic.io.images import ImageSeries, LoadedImage
from kdic.io.runstore import ERROR_FILE, MANIFEST, RunStore, folder_name_refusals, sha256_file
from kdic.robust import profile as robust_profile
from kdic.settings import AnalysisSettings

_engine_refusals = from_run_error           # its "the analysis cannot start" half, by its former name

RUN_INFO, ERROR = "run_info.json", ERROR_FILE
RUN_INFO_SCHEMA, ERROR_SCHEMA = "kdic-api-run/1", "kdic-api-error/1"
INTERFACES = ("api", "gui", "cli", "replay")
# Disk estimate per (frame, point) and format: about 25 float64 values per point in NPZ and HDF5, text in CSV.
BYTES_PER_VALUE = {"npz": 256, "h5": 256, "csv": 512}
BYTES_FIXED = 2_000_000                  # index, settings, provenance, guide and manifest


# ------------------------------------------------------------------ check_run (T009(a), (c))
def free_bytes(folder: Path) -> int:
    """Free bytes on the disk of `folder` (its nearest existing parent)."""
    p = Path(folder).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return int(shutil.disk_usage(p).free)


def bytes_needed(n_frames: int, n_points: int, formats) -> int:
    """An upper estimate of the run folder's size for `n_frames` x `n_points` and the result files `formats`."""
    names = dict.fromkeys(("npz",) + tuple(formats))
    return BYTES_FIXED + int(n_frames) * int(n_points) * sum(BYTES_PER_VALUE.get(f, BYTES_PER_VALUE["csv"]) for f in names)


def _first_shape(images) -> tuple[int, int]:
    first = images.images[0] if isinstance(images, ImageSeries) else images[0]
    if isinstance(first, (str, Path)):
        from kdic.io.images import read_image  # noqa: PLC0415
        first = read_image(first)
    data = first.data if isinstance(first, LoadedImage) else np.asarray(first)
    return int(data.shape[0]), int(data.shape[1])


def _series_rules(images, settings, out) -> list[Refusal]:
    """The run folder's rules that `kdic.analyse` applies after `check_analysis` (R1-W2): an explicit point list,
    arrays without files, and `open_series`' listed-twice rule (same path or same sha256; decision 4)."""
    p, found = Path(out), []
    if settings.points.kind == "points":
        found.append(make(POINT_LIST_RULE, f"the settings give an explicit point list and the run folder {p.name}",
                          subject=p.name))
    try:
        src = field.inputs(images)
    except (FileNotFoundError, TypeError, UnreadableImageError):
        return found                                    # check_analysis states the "images" or the file's refusal
    arrays = [name for name, path in zip(src.names, src.paths) if path is None]
    if arrays:
        found.append(make("image files for a run folder", f"the series holds {len(arrays)} array(s) without a file "
                                                          f"({', '.join(arrays)})", subject=p.name))
    gone = [name for name, path in zip(src.names, src.paths) if path is not None and not Path(path).is_file()]
    if gone:                                            # images read, then their files moved (RD3:141-143; T9-CRASH)
        found.append(make("image files for a run folder", f"the series holds {len(gone)} image(s) whose file is not "
                                                          f"there any more ({', '.join(gone)})", subject=p.name))
    seen_path, seen_sha = set(), {}
    for path, sha in ((Path(q), s) for q, s in zip(src.paths, src.sha256) if q is not None):
        key = os.path.normcase(str(path))
        if key in seen_path:
            found.append(listed_twice(path))
        elif sha in seen_sha:
            found.append(listed_twice(path, seen_sha[sha], sha))
        seen_path.add(key)
        seen_sha.setdefault(sha, path.name)
    return found


def _folder_refusals(images, settings, roi_mask_image, out, export) -> list[Refusal]:
    p = Path(out)
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        return [make("run folder", f"{p} exists and is not empty; results are never rewritten", subject=p.name)]
    src, target, found = field.inputs(images), p.resolve(), []
    for path in dict.fromkeys(q for q in src.paths if q is not None):
        folder = Path(path).parent
        if (target == folder or target.is_relative_to(folder)) and folder.name not in found:
            found.append(folder.name)
    if found:
        return [make("run folder", f"the run folder {p} lies in the image folder {', '.join(found)}; nothing is "
                                   "written beside the input images (KR-116)", subject=p.name)]
    n_points = preview_points(_first_shape(images), settings, roi_mask_image=roi_mask_image).n_points
    try:
        need, free = bytes_needed(len(src.items) - 1, n_points, export), free_bytes(p)
    except OSError as exc:                               # a removed or unmapped drive (CRIT-5)
        return [make("run folder", f"the disk of {p} cannot be reached ({exc})", subject=p.name)]
    if free < need:
        return [make("disk space", f"the run needs about {need / 1e6:.1f} MB and {free / 1e6:.1f} MB are free on "
                                   f"the disk of {p}", subject=p.name)]
    return []


def check_run(images, settings: AnalysisSettings | None = None, *, roi_mask_image=None, noise=None, out=None,
              export=("npz",), full_scale=None, progress=None, cancel=None, profile=None) -> list[Refusal]:
    """Every refusal of `kdic.check_analysis`, structured (FR-018), an unknown export format, a noise or full scale
    the engine refuses (R2-W1: float images without a full_scale), frame 1's seeding with the run's own noise and
    full scale, and with `out` the run folder's own: an explicit point list, arrays instead of files, images whose
    files are not there any more (RD3:141-143), a file listed twice (by path or by content, as `open_series`), a used
    folder, one inside an image folder, a disk too small (stating the space needed). [] when the run can start:
    `run_analysis` raises `RunRefused` with exactly these refusals. `progress` gets the seed search's
    `kdic.FieldProgress`; a set `cancel` stops it (`kdic.Cancelled`; lead ruling 60 (c), G-7). `profile` as
    `run_analysis` (None: the library default, strict): under "robust" frame 1 is not seeded here, since the robust
    run seeds it by its own rules and refusals (unit T8-ENTRY, D-167a).
    An internal error of the check raises `RunRefused` with `k-dic analyse`'s exit code 5 and plain sentence, under
    either profile, as `run_analysis` ends it (T8-RUNX2), so the window's check step, which calls this function
    itself, says it so too (unit T9-CRASH, T8-RUNX2's q3); nothing is written. An error of the inputs (an OSError,
    a ValueError) is raised as it is, an OSError with its `plain_sentence` (`analyse.say_os_error`)."""
    try:
        return _check_run(images, settings, roi_mask_image=roi_mask_image, noise=noise, out=out, export=export,
                          full_scale=full_scale, progress=progress, cancel=cancel, profile=profile)
    except (Cancelled, RunRefused):
        raise
    except Exception as exc:
        refused = from_run_error(exc)               # an internal error: the class of one inside the run
        if refused is not None and refused.exit_code is not None:
            raise refused from exc
        an.say_os_error(exc)
        raise


def _check_run(images, settings, *, roi_mask_image, noise, out, export, full_scale, progress, cancel, profile):
    robust = robust_profile.is_robust(profile)          # an unknown name: ValueError
    settings = AnalysisSettings() if settings is None else settings
    if not isinstance(images, (str, Path, np.ndarray, ImageSeries)):
        images = tuple(images)
    # S7's public check_analysis seeds frame 1 once, as the run seeds it, with the run's noise and full scale (G-8;
    # INT-R4 CW-1, G-7); the noise and full-scale rules are stated once, by argument_refusals with their subject, and
    # S6's full-scale sentence of float files is the "full scale" rule below (R3-W2)
    args = argument_refusals(noise, full_scale)
    texts = an._before_seed(images, settings, roi_mask_image, noise, full_scale)[0] if robust else an.check_analysis(
        images, settings, roi_mask_image=roi_mask_image, noise=noise, full_scale=full_scale, progress=progress,
        cancel=cancel)
    found = [r for r in (refusal_from_engine(t) for t in texts if not t.startswith(S6_FULL_SCALE))
             if not any(r.rule_id == a.rule_id for a in args)]
    readable = not found                                # images read, sized and in scope: their pairs can be read
    formats = (export,) if isinstance(export, str) else tuple(export)
    try:                                                # the engine's own check of what a run folder holds (S7b I0)
        _analyse_run._formats(formats)
    except ValueError as exc:
        found.append(refusal_from_engine(str(exc)))
    found += args
    if readable and full_scale is None:
        found += full_scale_refusals(images, settings)
    if out is not None:
        found += [refusal_from_engine(t) for t in folder_name_refusals(out)]     # CRIT-4
        found += _series_rules(images, settings, out)
        if not found:
            found += _folder_refusals(images, settings, roi_mask_image, out, formats)
    return found


# ------------------------------------------------------------------ run_analysis (T009(b), (d))
def _noise_doc(noise) -> dict:
    if noise is None:
        return {"kind": "none"}
    if isinstance(noise, (int, float, np.floating, np.integer)) and not isinstance(noise, bool):
        return {"kind": "sigma_gl", "value": float(noise)}
    to_dict = getattr(noise, "to_dict", None)
    return {"kind": "model", "type": type(noise).__name__, "document": to_dict() if callable(to_dict) else None}


def _mask_doc(mask) -> dict | None:
    if mask is None:
        return None
    if isinstance(mask, LoadedImage):
        return {"path": str(Path(mask.info.path).resolve()), "sha256": mask.info.sha256}
    if isinstance(mask, (str, Path)):
        return {"path": str(Path(mask).resolve()), "sha256": sha256_file(mask)}
    arr = np.ascontiguousarray(np.asarray(mask, dtype=bool))
    return {"array": list(arr.shape), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}


def _write_new(path: Path, doc: dict) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n")


def _write_error(out, exc: BaseException) -> None:
    """error.json in a run folder this call made (check_run found it new or empty) that has no manifest."""
    root = None if out is None else Path(out)
    if root is None or not root.is_dir() or (root / MANIFEST).exists() or (root / ERROR).exists():
        return
    _write_new(root / ERROR, {"schema": ERROR_SCHEMA, "state": "error", "reason": f"{type(exc).__name__}: {exc}"})


def _run(images, settings, *, roi_mask_image, noise, execution, out, export, progress, cancel, full_scale, record,
         labels, interface, replay_of=None, profile=None):
    profile = robust_profile.resolve(profile)          # an unknown name: ValueError before anything runs
    if interface not in INTERFACES:
        raise RunRefused([make("interface", f"interface {interface!r} is not one of {INTERFACES}")])
    settings = AnalysisSettings() if settings is None else settings
    execution = Execution() if execution is None else execution
    if not isinstance(images, (str, Path, np.ndarray, ImageSeries)):
        images = tuple(images)
    started = False                                 # the check: an internal error there ends as one of the run does,
    try:                                            # and nothing is written (unit T8-RUNX2)
        refusals = check_run(images, settings, roi_mask_image=roi_mask_image, noise=noise, out=out, export=export,
                             full_scale=full_scale, profile=profile)
        if refusals:
            raise RunRefused(refusals)
        started = True
        result = an.analyse(images, settings, roi_mask_image=roi_mask_image, noise=noise, execution=execution,
                            out=out, export=export, progress=progress, cancel=cancel, full_scale=full_scale,
                            profile=profile)
    except (Cancelled, RunRefused):
        raise
    except Exception as exc:
        refused = from_run_error(exc, out)          # W3: a run without a field gets the CLI's sentence and code
        if started and (refused is None or refused.exit_code is not None):
            _write_error(out, exc)
        if refused is not None:
            raise refused from exc
        raise
    if out is not None:
        from kdic.commands.report import folder_scope  # noqa: PLC0415
        from kdic.release import output_label  # noqa: PLC0415
        root = Path(out)                            # complete: the label line states its scope (unit SCOPE-LINE)
        line = output_label(folder_scope(root))
        _write_new(root / RUN_INFO, {
            "schema": RUN_INFO_SCHEMA, "interface": interface, "labels": [line, *labels], "record": record,
            "noise": _noise_doc(noise), "roi_mask_image": _mask_doc(roi_mask_image),
            "export": list(dict.fromkeys((export,) if isinstance(export, str) else tuple(export))),
            "full_scale": full_scale, "execution": execution.applied().to_dict(),
            "mixed_depth_confirmed": isinstance(images, ImageSeries) and images.mixed_depth_confirmed,
            "images": [{"name": e.name, "sha256": e.sha256} for e in RunStore.open(root).entries],
            "result_digest": result.blocks["result_digest"],
            "manifest_sha256": sha256_file(root / MANIFEST), "replay_of": replay_of, "analysis_profile": profile})
    said = an.every_photo_refused(result)       # D-181d: every photo refused, so no field (unit T9-INT7)
    if said is not None:
        raise RunRefused([make(NO_FIELD_RULE, said)], plain_sentence=said, exit_code=an.EXIT_NO_POINT)
    return result


def run_analysis(images, settings: AnalysisSettings | None = None, *, roi_mask_image=None, noise=None,
                 execution=None, out=None, export=("npz",), progress=None, cancel=None, full_scale=None,
                 record: dict | None = None, labels=(), interface: str = "api", profile: str | None = None):
    """`kdic.analyse` (same arguments, same result) after `check_run` (given the same noise, out, export,
    full_scale and profile), plus T009(b): with `out`, `run_info.json`
    holds the record's metadata, the labels (the Lab Release label first), the interface ("api", "gui", "cli",
    "replay"), the noise and mask inputs a replay needs and the analysis profile ("analysis_profile"). `profile`:
    "strict" or "robust" as `kdic.analyse`; None is the LIBRARY default, strict (`robust.profile.DEFAULT_PROFILE`);
    the user entry points (`k-dic run`, the window) pass their own default, robust (D-167a). Raises `RunRefused`
    (a ValueError) with structured refusals before anything is written, `kdic.Cancelled` on a cancel
    (cancelled.json, no run record), and the engine's error otherwise, after writing `error.json` with the reason.
    A run that started and gave no field (FR-020, the robust run's refusal after every fallback, or an internal
    error) writes `error.json` and raises `RunRefused` whose `exit_code` (4 or 5) and `plain_sentence` are those of
    `k-dic analyse` (unit T8-DEFAULT, W3); so does an internal error inside the check before the run (5, nothing
    written; unit T8-RUNX2). A refusal before the run has neither; an error of the inputs is raised as it is.
    A robust run whose every photo was refused because every match on its repeating dot pattern is ambiguous (the
    author's D-181d; `analyse.every_photo_refused`) raises it too, with exit code 4 and that sentence, after its
    folder and run_info.json are complete (no error.json), so `k-dic run` and the window end it as `k-dic analyse`
    does (unit T9-INT7). A strict run is never refused so."""
    return _run(images, settings, roi_mask_image=roi_mask_image, noise=noise, execution=execution, out=out,
                export=export, progress=progress, cancel=cancel, full_scale=full_scale, record=record,
                labels=tuple(str(x) for x in labels), interface=interface, profile=profile)
