"""The refusals before a run of `kdic.analyse` and `kdic.check_analysis` (FR-018): held-back test images, the
images' size, bit depth and finite pixels, the ROI and its points, the settings this build does not run, and the
checks up to frame 1's seeding (`_before_seed`). `commands.analyse` holds the public `check_analysis`, which ends
with the seeding; `commands._analyse_run.run` and `kdic.api_run.check_run` call these through `commands.analyse`,
which re-exports every name here.

Provenance: moved unchanged in behaviour by the TRAIN9 T9-SPLIT builder (gap G18, ruling 4361 q6) from
`commands/analyse.py` (written by the S7 interface builder and the S7 track C builder from plans/S7_LAB_TRACKS.md
section 1 and KDIC_ARCHITECTURE.md 4.8 and 5, specification level); no third-party code. A leading underscore, so
`commands.discover()` skips it.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from kdic.core import field, grid, pairsolve, reference
from kdic.core.fieldtypes import UnreadableImageError, read_input
from kdic.core.subset import SubsetGeometry
from kdic.image.preprocess_positions import analysed_refusals
from kdic.image.preprocess_record import lens_refusals
from kdic.io.heldout import HeldOutListError
from kdic.io.images import ImageSeries, LoadedImage
from kdic.settings import AnalysisSettings


# ------------------------------------------------------------------ refusals before a run (FR-018)
def _heldout(src: field.Inputs) -> list[str]:
    """Lane RAW's test-image guard (D-64d), called when it exists; never reimplemented here."""
    try:
        guard = importlib.import_module("kdic.io.heldout")
    except ModuleNotFoundError as exc:
        if exc.name == "kdic.io.heldout":
            return []
        raise
    errors = (ValueError, getattr(guard, "HeldOutListError", ValueError))
    out = []
    for name, sha in zip(src.names, src.sha256):
        try:
            guard.check_sha256(sha, name)
        except errors as exc:
            out.append(str(exc))
    return out


def _describe(item) -> tuple[tuple[int, int], str, float | None, np.ndarray]:
    """(shape, bit depth, full scale: 2^bits - 1 for integer data, None for float data, the grey levels)."""
    if isinstance(item, (str, Path)):
        item = read_input(item)                 # an empty or cut file: UnreadableImageError (S7 check 5, CW-5)
    if isinstance(item, LoadedImage):
        return tuple(item.info.shape), item.info.depth, item.info.full_scale, item.data
    arr = np.asarray(item)
    fs = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else None
    return tuple(arr.shape), f"{arr.dtype.name} array", fs, arr


def _image_refusals(images, src: field.Inputs, scales: list) -> tuple[list[str], tuple[int, int] | None]:
    """The image refusals and the common shape; `scales` receives each image's full scale (None: float data)."""
    out = []
    if len(src.items) < 2:
        out.append("images: a run needs at least two images (the reference first, then the deformed images); "
                   "fix: add the deformed images")
    shapes, depths = {}, {}
    for item, name in zip(src.items, src.names):
        try:
            shape, depth, fs, grey = _describe(item)
        except (ValueError, OSError, HeldOutListError) as exc:   # unreadable, unsupported, held back, no list (N5)
            out.append(f"{exc}" if name in str(exc) or isinstance(exc, HeldOutListError) else f"{name}: {exc}")
            continue
        if fs is None:                                # float data: S6's finite-pixel rule, before the run folder (CW-7)
            out += pairsolve.finite_refusals(name, grey)
        scales.append(fs)
        shapes.setdefault(shape, []).append(name)
        depths.setdefault(depth, []).append(name)
    if len(shapes) > 1:
        listing = "; ".join(f"{h} x {w} px: {', '.join(n)}" for (h, w), n in shapes.items())
        out.append(f"image size: the images differ in size ({listing}); K-DIC never pads or resamples (KR-003); "
                   "fix: crop every image to one size")
    confirmed = isinstance(images, ImageSeries) and images.mixed_depth_confirmed
    if len(depths) > 1 and not confirmed:
        listing = "; ".join(f"{d}: {', '.join(n)}" for d, n in depths.items())
        out.append(f"bit depth: the series mixes bit depths ({listing}); K-DIC never rescales intensities (KR-002); "
                   "fix: use images of one bit depth, or confirm the mix with an ImageSeries")
    return out, (next(iter(shapes)) if len(shapes) == 1 else None)


def _roi_sentence(exc: ValueError) -> str:
    """The "ROI" refusal of a ROI the engine cannot use; an unreadable mask image file gives the file's own fix."""
    if isinstance(exc, UnreadableImageError):
        return f"ROI: the mask image file {exc.name} cannot be read ({exc.cause}); fix: {exc.fix}"
    return f"ROI: {exc}; fix: draw the ROI inside the image (and give the mask image of a mask ROI)"


def _roi_refusals(settings: AnalysisSettings, shape, roi_mask_image, scope: list[str]) -> list[str]:
    try:
        roi = grid.roi_mask_for(settings, shape, roi_mask_image)
    except (ValueError, HeldOutListError) as exc:       # no list of held-back images: its own sentence (N5)
        return [str(exc) if isinstance(exc, HeldOutListError) else _roi_sentence(exc)]
    largest, size = grid.largest_subset(shape, roi), settings.subset.size
    if largest < size:
        return [f"ROI too small for one subset: the largest square subset with full support in the image and the ROI "
                f"is {largest} px, the subset is {size} px (KR-027); fix: enlarge the ROI or choose a subset of at "
                f"most {largest} px"]
    if any(m.startswith("points (GPG row A7)") for m in scope):
        return []
    try:
        grid.requested_points(settings.points, shape, roi, SubsetGeometry.from_settings(settings.subset))
    except ValueError as exc:
        return [f"points (GPG row A7): {exc}; fix: place the points or the line inside the ROI"]
    return []


def _refusals(images, settings: AnalysisSettings, roi_mask_image,
              scales: list | None = None) -> tuple[list[str], field.Inputs | None]:
    """check_analysis before seeding, and the inputs (None: unreadable); `scales` gets each image's full scale."""
    scales = [] if scales is None else scales
    out = reference.scope_refusals(settings)
    scope = list(out)
    gaussians = [op.describe() for op in settings.image_filtering if op.kind == "gaussian"]
    if gaussians:
        out.append(f"image filtering (GPG row A2): the engine does not apply a Gaussian pre-filter "
                   f"({'; '.join(gaussians)}) and refuses it rather than ignore it (S6); fix: remove it")
    out += [f"{rule}: {cause}; fix: {fix}" for rule, cause, fix in analysed_refusals(settings)]   # PREP T041
    out += [f"{rule}: {cause}; fix: {fix}" for rule, cause, fix in lens_refusals(settings, images)]   # IO-1, E1
    try:
        src = field.inputs(images)
    except UnreadableImageError as exc:           # a file held open by another program, or without permission
        return out + [str(exc)], None
    except (FileNotFoundError, TypeError) as exc:
        return out + [f"images: {exc}; fix: give the image files in order, the reference first"], None
    out += _heldout(src)
    found, shape = _image_refusals(images, src, scales)
    out += found
    if shape is not None:
        out += _roi_refusals(settings, shape, roi_mask_image, scope)
    return list(dict.fromkeys(out)), src


def _before_seed(images, settings: AnalysisSettings, roi_mask_image, noise, full_scale):
    """`check_analysis` up to frame 1's seeding: (refusals, inputs, whether it seeds frame 1 next). The robust
    profile's check stops here (`kdic.api_run.check_run`; unit T8-ENTRY, D-167a): its run owns frame 1's seed."""
    out, src = _refusals(images, settings, roi_mask_image)
    out += pairsolve.noise_refusals(noise) + pairsolve.full_scale_refusals((), [], (), full_scale)   # given ones
    floats = not out and full_scale is None and any(not isinstance(item, (str, Path, LoadedImage))
                                                    and np.asarray(item).dtype.kind == "f" for item in src.items[:2])
    return out, src, not out and not floats       # a float array without full_scale: analyse seeds it
