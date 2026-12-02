"""Provenance block of one run, schema `kdic-provenance/1` (ARCH 9.3; KR-113; contracts/provenance.schema.json).

Provenance: written from KDIC_ARCHITECTURE.md 9.3-9.4 and the contract (specification level); no third-party
code. Harness-only fields (ledger phase, runner, CPU node, machine load, register snapshot, row) are null for a
run outside the harness, which fills them (plan S3a). Outside the harness the job key is the sha256 of the
input hashes and the settings id (plan conventions), so every seed can be re-derived from this block.

`inputs.pattern` (unit PATTERN-REC; lead ruling 277 (c); plan S9 part R, R5 and item 29; D-81h, D-83a, D-87b) is the
pattern class of the run's reference, the record the per-run guard (`report.scope.run_key`) and the harness's
envelope writer read: `image.pattern.pattern_report` of the reference file (frame 0 of the run index, read again by
`io.images.read_image`; with an averaged reference, the first averaged image) over the measured region (the ROI's
bounding box with the ROI as mask, else the whole image; then its centred window of at most PATTERN_WINDOW_PX per
side), giving `contrast_flag`, `periodic`, `one_dimensional` and `image_type` ('<format> <dtype>', e.g. 'tiff uint8'),
with `contrast_fraction`, `secondary_peak` and `source` (the file and the region) beside them. A cropped run (a crop op
in the settings, `k-dic analyse --preprocess`) is measured on the reference file cut to the crop, the region in the
crop's pixels, as the run analysed it, and `source` names the crop (unit PATTERN-REC-C). When the class cannot
be measured (no file, a changed file, a portable path without its base, float samples without a full scale, a mask
ROI without its mask image, or a mask image the engine's rule `core.grid._mask_image` refuses or that does not fit the
reference; a run hands its own mask image, `roi_mask_image`, unit PATTERN-REC-M; a crop that leaves the reference
file), `inputs.pattern` is null and
`null_reasons["inputs.pattern"]` says why: the guard then reads "no pattern class recorded" (the safe side). The
record enters no result and no digest.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

# By full name, not "from kdic import _testing" (that reaches kdic.__getattr__ -> kdic.api): no import cycle
# (ruling 60 (e)), and the figure path imports alone, as S6's solve_points does (rulings 56 (d), 58).
import kdic._testing as _testing
from kdic.execution import Execution
from kdic.identity import code_identity
from kdic.io import heldout
from kdic.seeds import SEEDING_ROUTINES, derive, local_job_key, seeding_key
from kdic.settings import AnalysisSettings

SCHEMA = "kdic-provenance/1"
RUNTIME_DISTS = ("numpy", "scipy", "numba", "llvmlite", "tifffile", "h5py", "opencv-python-headless")
THREAD_VARS = ("PYTHONHASHSEED", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
# `code.dirty` covers the code, lock and criteria paths only (ARCH 2.1 rule 7; the contract's description)
DIRTY_PATHS = ("kdic/src", "validation/env/requirements.lock", "validation/criteria")
LOCK_PATH = "validation/env/requirements.lock"
PATTERN_KEY = "inputs.pattern"
PATTERN_WINDOW_PX = 1024     # largest measured side: bounds the autocorrelation's memory on a camera frame [px]


def record_status(execution: Execution) -> tuple[str, tuple[str, ...]]:
    """("RECORD", ()) or ("NON-RECORD", reasons) for the conditions kdic itself can see (ARCH 2.1 rule 7)."""
    reasons = []
    mutant = _testing.active_mutant()
    if mutant is not None:
        reasons.append(f"KDIC_MUTANT={mutant}")
    if not execution.record_eligible:
        reasons.append(f"execution profile {execution.profile!r} (fastmath) is never a record")
    return ("NON-RECORD", tuple(reasons)) if reasons else ("RECORD", ())


def _git(package_dir: Path) -> tuple[str | None, str | None]:
    try:
        out = subprocess.run(["git", "-C", str(package_dir), "rev-parse", "HEAD", "--show-toplevel"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.split("\n")
    except (OSError, subprocess.SubprocessError):
        return None, None
    return out[0].strip() or None, (out[1].strip() or None) if len(out) > 1 else None


def _toplevel(package_dir: Path) -> Path | None:
    try:
        out = subprocess.run(["git", "-C", str(package_dir), "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(out) if out else None


def source_tree_state(package_dir: Path) -> tuple[str | None, bool | None]:
    """(git commit, dirty) of the source tree the package runs from (KR-113 (b), R5 (ii)); (None, None) outside
    one. dirty: `git status --porcelain` over DIRTY_PATHS, untracked files included."""
    top = _toplevel(package_dir)
    if top is None:
        return None, None
    try:
        commit = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(top), "status", "--porcelain", "--", *DIRTY_PATHS],
                                capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    return (commit or None), (bool(status.strip()) if commit else None)


def lock_sha256(package_dir: Path) -> str | None:
    """KDIC_ENV_LOCK_SHA256 when set, else the sha256 of the source tree's requirements.lock, else None."""
    if os.environ.get("KDIC_ENV_LOCK_SHA256"):
        return os.environ["KDIC_ENV_LOCK_SHA256"]
    top = _toplevel(package_dir)
    lock = None if top is None else top / LOCK_PATH
    return hashlib.sha256(lock.read_bytes()).hexdigest() if lock is not None and lock.is_file() else None


def display_adapters() -> tuple[str, ...]:
    """The display adapters' names (Windows `user32.EnumDisplayDevicesW`), each once, in enumeration order;
    () on another system or when the call is not available."""
    if sys.platform != "win32":
        return ()
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    class DisplayDevice(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("DeviceName", wintypes.WCHAR * 32),
                    ("DeviceString", wintypes.WCHAR * 128), ("StateFlags", wintypes.DWORD),
                    ("DeviceID", wintypes.WCHAR * 128), ("DeviceKey", wintypes.WCHAR * 128)]
    try:
        enum = ctypes.windll.user32.EnumDisplayDevicesW
    except (AttributeError, OSError):
        return ()
    names: list[str] = []
    for i in range(64):
        dev = DisplayDevice()
        dev.cb = ctypes.sizeof(dev)
        if not enum(None, i, ctypes.byref(dev), 0):
            break
        name = dev.DeviceString.strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def gpu_text() -> str | None:
    """machine.gpu: the display adapters' names joined by "; ", or None when none is found."""
    names = display_adapters()
    return "; ".join(names) if names else None


def _packages() -> dict[str, str]:
    out = {}
    for name in RUNTIME_DISTS:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "not installed"
    return out


def _numba_block() -> dict:
    import llvmlite.binding as llvm  # noqa: PLC0415
    import numba  # noqa: PLC0415
    try:
        layer = numba.threading_layer()
    except ValueError:                     # no parallel kernel has run in this process yet
        layer = None
    return {"NUMBA_CPU_NAME": os.environ.get("NUMBA_CPU_NAME"), "llvm_host_cpu_name": llvm.get_host_cpu_name(),
            "llvm_host_cpu_features": llvm.get_host_cpu_features().flatten(), "threading_layer": layer,
            "cache_state": "unknown"}


def _measured(data, roi, mask_image=None) -> tuple[object, object, str]:
    """(pixels, mask or None, its words) of the measured region: the ROI's bounding box with the ROI as mask (else
    the whole image), then its centred window of at most PATTERN_WINDOW_PX per side. mask_image: a mask ROI's bool
    image (`roi_mask`)."""
    import numpy as np  # noqa: PLC0415
    from kdic.core.subset import roi_mask  # noqa: PLC0415  (the solver chain: imported only when a run is recorded)
    h, w = data.shape
    mask = None if roi is None else np.asarray(roi_mask(roi, (h, w), mask_image), dtype=bool)
    if mask is not None and not mask.any():
        raise ValueError("the ROI selects no pixel of the reference")
    ys = np.array([0, h - 1]) if mask is None else np.nonzero(mask.any(axis=1))[0]
    xs = np.array([0, w - 1]) if mask is None else np.nonzero(mask.any(axis=0))[0]
    rows, cols = (int(ys[0]), int(ys[-1]) + 1), (int(xs[0]), int(xs[-1]) + 1)
    hh, ww = min(rows[1] - rows[0], PATTERN_WINDOW_PX), min(cols[1] - cols[0], PATTERN_WINDOW_PX)
    y0, x0 = rows[0] + (rows[1] - rows[0] - hh) // 2, cols[0] + (cols[1] - cols[0] - ww) // 2
    box = (slice(y0, y0 + hh), slice(x0, x0 + ww))
    cut = hh < rows[1] - rows[0] or ww < cols[1] - cols[0]
    words = (f"{'the whole image' if roi is None else f'the {roi.kind} ROI'}, {ww} x {hh} px from x {x0}, y {y0}"
             + (f" (its centred window of at most {PATTERN_WINDOW_PX} px per side)" if cut else ""))
    return data[box], None if mask is None else mask[box], words


def pattern_record(entries: Sequence, roi=None, image_base: str | Path | None = None,
                   mask_image=None, crop=None) -> tuple[dict | None, str | None]:
    """(inputs.pattern, None) of the run's reference, or (None, the reason it cannot be measured); module docstring.
    mask_image: the run's mask image of a mask ROI (a bool array, a path or a LoadedImage), read by the engine's rule
    `core.grid._mask_image` (its sha256 against `roi.sha256`, then non-zero); ignored for another ROI.
    crop: the run's (x0, y0, width, height) (`crop_of` of its settings): the reference is cut to it first, and the ROI
    and the mask image are in the crop's pixels (unit PATTERN-REC-C)."""
    from kdic.image.pattern import pattern_report  # noqa: PLC0415
    from kdic.io.images import read_image  # noqa: PLC0415  (cv2 and tifffile: only when a run is recorded)
    ref = entries[0]
    name, path = getattr(ref, "name", None) or "of frame 0", getattr(ref, "path", None)
    if not path:
        return None, f"the run index names no file for the reference image {name}"
    p = Path(path)
    if not p.is_absolute():
        if image_base is None:
            return None, (f"the reference image path {path} is relative to the run's image base, which provenance "
                          "was not given")
        p = Path(image_base) / p
    try:
        img = read_image(p)
        if img.info.sha256 != getattr(ref, "sha256", None):
            return None, (f"the reference image {p} has sha256 {img.info.sha256}, not the run index's "
                          f"{getattr(ref, 'sha256', None)}: the file changed after the run read it")
        if img.info.full_scale is None:
            return None, (f"the reference image {name} holds {img.info.dtype} samples, which carry no full scale; the "
                          "contrast flag needs one")
        data, cropped = img.data, ""
        if crop is not None:
            x0, y0, cw, ch = crop
            h, w = data.shape
            if x0 < 0 or y0 < 0 or x0 + cw > w or y0 + ch > h:
                return None, (f"the run's crop (x0 {x0}, y0 {y0}, width {cw}, height {ch}) leaves the reference "
                              f"image {name} ({h} x {w} px)")
            data, cropped = data[y0:y0 + ch, x0:x0 + cw], f", cropped to x0 {x0}, y0 {y0}, width {cw}, height {ch}"
        given = None
        if mask_image is not None and roi is not None and roi.kind == "mask":
            from kdic.core import grid  # noqa: PLC0415  (the engine's mask rule; the solver chain, as roi_mask)
            given = grid._mask_image(mask_image, roi.sha256)
        data, mask, words = _measured(data, roi, given)
        r = pattern_report(data, full_scale=img.info.full_scale, mask=mask, subset_sizes=(), normalise_window=None)
    except (OSError, ValueError, MemoryError) as exc:
        return None, f"the pattern class of the reference image {name} could not be measured: {exc}"
    peak = r.secondary_peak
    return {"source": f"reference image {name}{cropped}: {words}",
            "image_type": f"{img.info.format} {img.info.dtype}",
            "contrast_fraction": float(r.contrast_fraction), "contrast_flag": r.contrast_flag,
            "periodic": bool(r.periodic), "secondary_peak": float(peak) if math.isfinite(peak) else None,
            "one_dimensional": bool(r.one_dimensional)}, None


def build_provenance(*, settings: AnalysisSettings, execution: Execution, entries: Sequence,
                     routines: Sequence[str] = (), timings: Mapping[str, float] | None = None,
                     output_files: Sequence[tuple[str, str]] = (), result_digest: str | None = None,
                     run_id: str | None = None, status: str = "OK", roi: Mapping | None = None,
                     portable: bool = False, image_base: str | Path | None = None, roi_mask_image=None) -> dict:
    """The provenance.json block of a run. `entries` are the run index entries (KR-116 keys). A portable run (lead
    ruling 73 (a)) records no checkout folder: `code.worktree` is None; the commit, dirty flag and identity stay.
    `image_base`: the base a portable run's relative image paths resolve against (for `inputs.pattern` only).
    `roi_mask_image`: the run's own mask image of a mask ROI (for `inputs.pattern` only; `pattern_record`)."""
    if not entries:
        raise ValueError("a run needs at least one input image")
    images = [{"name": e.name, "sha256": e.sha256, "frame": e.frame} for e in entries]
    from kdic.image.preprocess_positions import crop_of  # noqa: PLC0415
    pattern, why = pattern_record(entries, settings.roi, image_base, roi_mask_image,
                                  crop=crop_of(settings.image_filtering))
    job_key = local_job_key([e.sha256 for e in entries], settings.settings_id)
    seed_key = seeding_key([e.sha256 for e in entries], settings)      # the seeding routines' key (ruling 27 (a))
    package_dir = Path(__file__).resolve().parents[1]
    _, worktree = _git(package_dir)
    worktree = None if portable else worktree
    git_commit, dirty = source_tree_state(package_dir)
    cls, reasons = record_status(execution)
    threads = {v: os.environ.get(v) for v in THREAD_VARS}
    used = execution.applied().threads                   # the threads the run used; a larger request is named (CRIT-6)
    threads.update({"execution.threads": None if used is None else str(used),
                    "execution.chunk": str(execution.chunk),
                    **({} if used == execution.threads else {"execution.threads_requested": str(execution.threads)})})
    t = dict(timings or {})
    campaign = heldout.gate_campaign()           # D-74d: a run in gate mode records its campaign; else no key
    gate = {} if campaign is None else {heldout.GATE_VAR: campaign.to_dict()}
    from kdic import __version__  # noqa: PLC0415
    return {
        "schema": SCHEMA, "run_id": run_id or f"local-{job_key[:16]}", "job_key": job_key, "status": status,
        "ledger_phase": None, "runner": None,
        "code": {"name": "K-DIC", "version": __version__, "code_identity": code_identity(),
                 "executable_sha256": None, "wrapper_sha256": None, "git_commit": git_commit,
                 "worktree": worktree, "dirty": dirty},
        "environment": {"lock_sha256": lock_sha256(package_dir), "python": sys.version.split()[0],
                        "packages": _packages(), "threads": threads, "numba": _numba_block(),
                        "profile": execution.profile, "KDIC_MUTANT": _testing.active_mutant(), **gate},
        "machine": {"platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
                    "gpu": gpu_text(), "cpu_node": None, "load_start": None, "load_end": None},
        "inputs": {"images": images, "roi": None if roi is None else dict(roi), "register_snapshot": None,
                   "row_id": None, "acquisition": None, "pattern": pattern},
        "settings": {"requested": settings.to_dict(), "effective": settings.to_dict(),
                     "settings_id": settings.settings_id, "displacement_floor_key": settings.displacement_floor_key,
                     "guide_key": None},
        "seeds": {r: derive(seed_key if r in SEEDING_ROUTINES else job_key, r) for r in routines},
        "determinism": {"scheme": "two-level guide + independent points (ARCH 6.2)",
                        "batch_K": settings.propagation.batch},
        "timings": {"wall_s": t.get("wall_s"), "compute_s": t.get("compute_s")},
        "outputs": {"files": [{"path": p, "sha256": h} for p, h in output_files], "result_digest": result_digest},
        "record": {"class": cls, "reasons": list(reasons)},
        **({} if why is None else {"null_reasons": {PATTERN_KEY: why}}),
    }
