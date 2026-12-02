"""Every check of a configuration against a series, before any image is processed (spec 003 FR-005, FR-007,
FR-009-FR-014, FR-018, FR-031; contract §3, §3.1).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. `check_series` returns a `Plan` (what to apply, with the calibration frames read) or raises one
`PreprocessRefused` holding every refusal found. Calibration frames are read with `kdic.io.images.read_image`, so
the held-back guard and the ARW preview firewall apply to them as to any image (a held-back or preview frame is
refused by the reader itself).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kdic.image import darkflat as df
from kdic.image import darkflat_checks as dfc
from kdic.image import raw_grey
from kdic.image.preprocess_config import FileRef, PreprocessConfig
from kdic.image.preprocess_errors import (
    R_BITS, R_CROP, R_CUT, R_DARK, R_FILE, R_FLAT, R_MASK, R_RAW, PreprocessRefused, raise_refusals,
)
from kdic.io.images import LoadedImage, UnsupportedImageError, read_image
from kdic.io.raw_arw import ArwImage
from kdic.io.runstore import sha256_file

KNOWN_AFTER = "known after preprocess_series"   # a record value only the images decide (contract §1.3)
CUT_NAMES = {"raw_grey": "RAW-to-grey method", "data_bits": "bit-depth declaration", "rescale": "rescale",
             "saturation": "saturation masking in the images", "dark": "dark subtraction",
             "flat": "flat-field correction", "crop": "crop", "mask": "mask", "distortion": "distortion correction",
             "lowpass": "Gaussian low-pass"}


@dataclass
class Plan:
    arw: bool
    method: str | None                       # "mean4" or "green_channel" for a7 II RAW, else None
    shape: tuple[int, int]                   # full-frame shape of the grey images
    crop: tuple[int, int, int, int] | None
    mask: np.ndarray | None = None           # bool, full frame; True = left out
    mask_sha256: str | None = None
    darks: tuple[LoadedImage, ...] = ()
    flats: tuple[LoadedImage, ...] = ()
    flat_darks: tuple[LoadedImage, ...] = ()
    metadata_check: dict = field(default_factory=dict)     # role -> "checked" or "waived"
    calibration_inputs: list = field(default_factory=list)
    lens: object | None = None
    lens_name: str | None = None
    master_flat: df.MasterFlat | None = None     # made in the checks, so an empty flat is refused (T078)


def configured(config: PreprocessConfig) -> tuple[str, ...]:
    """The operations a configuration names, by key (`raw_grey` only for green_channel)."""
    on = {"raw_grey": config.raw_grey == "green_channel", "data_bits": config.data_bits is not None,
          "rescale": config.rescale is not None, "saturation": config.saturation_mask is True,
          "dark": config.dark is not None, "flat": config.flat is not None, "crop": config.crop is not None,
          "mask": config.mask is not None, "distortion": config.distortion is not None,
          "lowpass": config.lowpass is not None}
    return tuple(k for k, v in on.items() if v)


def cut_refusals(config: PreprocessConfig, cuts) -> list:
    return [(R_CUT, f"{CUT_NAMES[k]}: not in this build", "remove the operation from the preprocessing file")
            for k in configured(config) if k in cuts]


def _read(config: PreprocessConfig, ref: FileRef, label: str, role: str, rule: str, bad: list, plan: Plan):
    """Read one calibration file (existence and given checksum first) and record it in `calibration_inputs`."""
    path = config.resolve(ref)
    if not path.is_file():
        bad.append((R_FILE, f"{label} file {ref.path} not found ({path})", "restore the file or correct the path"))
        return None
    sha = sha256_file(path)
    if ref.sha256 is not None and ref.sha256 != sha:
        bad.append((R_FILE, f"{label} file {path.name}: sha256 {sha} differs from the given {ref.sha256}",
                    "use the file the checksum belongs to, or remove the checksum"))
        return None
    try:
        img = read_image(path)
    except (UnsupportedImageError, OSError) as exc:
        bad.append((rule, f"{label} file {path.name} cannot be read: {exc}", "use a readable image"))
        plan.calibration_inputs.append({"role": role, "path": str(path), "sha256": sha})
        return None
    plan.calibration_inputs.append(dfc.calibration_entry(role, str(path), sha, dfc.frame_facts(img)))
    return img


def crop_unifies(config: PreprocessConfig, infos) -> bool:
    """Whether a series of several image sizes is made one size by the configuration: it names a crop and nothing
    else, and the crop lies inside every image, so every cropped frame is the crop's size (FR-013: one rectangle
    inside every image; lead ruling 155 (d)(2), KR-003 (b)). Every other series of several sizes is refused."""
    if config.crop is None or configured(config) != ("crop",):
        return False
    x0, y0, w, hgt = config.crop
    return all(x0 + w <= info.shape[1] and y0 + hgt <= info.shape[0] for info in infos)


def _series_refusals(series, config: PreprocessConfig, bad: list) -> None:
    infos = [i.info for i in series.images]
    depths: dict[str, list[str]] = {}
    for info in infos:
        depths.setdefault(info.depth, []).append(info.name)
    if len(depths) > 1:
        listing = "; ".join(f"{d}: {', '.join(n)}" for d, n in depths.items())
        bad.append((R_BITS, f"the series mixes bit depths ({listing}) while preprocessing is on, even though the mix "
                    "was confirmed at reading", "use one bit depth, or switch preprocessing off"))
    if len({info.shape for info in infos}) > 1 and not crop_unifies(config, infos):
        sizes = "; ".join(f"{i.name} {i.shape[0]} x {i.shape[1]}" for i in infos)
        bad.append((R_CROP, f"the images differ in size ({sizes}); the preprocessor works on a series of one size",
                    "use images of one size"))
    if config.data_bits is not None:
        for info in infos:
            if info.full_scale is None or info.format == "arw":
                bad.append((R_BITS, f"bit_depth.data_bits is given for {info.name}, a "
                            f"{'float' if info.full_scale is None else 'a7 II RAW'} image", "remove data_bits"))
            elif not info.value_bits <= config.data_bits <= info.bits_per_sample:
                bad.append((R_BITS, f"bit_depth.data_bits = {config.data_bits} for {info.name}, whose values use "
                            f"{info.value_bits} bits in a {info.bits_per_sample}-bit container",
                            f"declare between {info.value_bits} and {info.bits_per_sample} bits"))
    if config.crop is not None:
        x0, y0, w, hgt = config.crop
        for info in infos:
            if x0 + w > info.shape[1] or y0 + hgt > info.shape[0]:
                bad.append((R_CROP, f"crop (x0, y0, width, height) = {config.crop} lies outside {info.name} "
                            f"({info.shape[0]} x {info.shape[1]} rows x columns)", "draw the crop inside the image"))


def _mask(config: PreprocessConfig, plan: Plan, bad: list, *, images: bool = True) -> None:
    img = _read(config, config.mask, "mask", "mask", R_MASK, bad, plan)
    if img is None:
        return
    native = np.asarray(img.native)
    values = np.unique(native)
    if native.ndim != 2 or values.size > 2:
        bad.append((R_MASK, f"mask {img.info.name} has {values.size} values (or several channels); a mask has two "
                    "values, non-zero = left out", "save the mask with two values"))
        return
    if not images:                     # the record of the configuration alone: size and coverage wait for images
        plan.mask_sha256 = img.info.sha256
        return
    if native.shape != plan.shape:
        bad.append((R_MASK, f"mask {img.info.name} is {native.shape[0]} x {native.shape[1]}, the images "
                    f"{plan.shape[0]} x {plan.shape[1]} (the full frame, before any crop)",
                    "use a mask of the full frame's size"))
        return
    masked = native != 0
    inside = masked if plan.crop is None else masked[plan.crop[1]:plan.crop[1] + plan.crop[3],
                                                     plan.crop[0]:plan.crop[0] + plan.crop[2]]
    if inside.all():
        bad.append((R_MASK, f"mask {img.info.name} leaves no pixel to analyse"
                    + ("" if plan.crop is None else " inside the crop"), "mask fewer pixels"))
        return
    masked.setflags(write=False)
    plan.mask, plan.mask_sha256 = masked, img.info.sha256


_FIX_EMPTY_FLAT = ("take flat frames of an evenly lit target, brighter than their dark frames and below saturation "
                   "(less light or a shorter exposure)")


def _kind_shape(img: LoadedImage) -> tuple:
    return isinstance(img, ArwImage), np.shape(img.native if isinstance(img, ArwImage) else img.data)


def _master_flat(config: PreprocessConfig, plan: Plan, bad: list) -> None:
    """The master flat (builder B's arithmetic), made in the all-checks pass once every flat and flat dark frame is
    read and all are of one kind and size: a flat that leaves no valid flat pixel (every pixel at or below its dark,
    not finite or saturated; for a7 II RAW, every photosite of one cell position) is refused here, before any image
    is processed, naming the flat files (FR-005, FR-010; T078, PREP-W7)."""
    frames = plan.flats + plan.flat_darks
    if (len(plan.flats) != len(config.flat.files) or len(plan.flat_darks) != len(config.flat.dark_files)
            or not plan.flats or not plan.flat_darks or len({_kind_shape(f) for f in frames}) != 1):
        return
    try:
        plan.master_flat = df.master_flat(
            [dfc.calibration_values(f) for f in plan.flats], [dfc.calibration_values(f) for f in plan.flat_darks],
            saturated=dfc.flat_saturated(plan.flats, data_bits=config.data_bits),
            pattern=raw_grey.RGGB if isinstance(plan.flats[0], ArwImage) else None)
    except df.NoValidFlatPixel as exc:
        bad.append((R_FLAT, f"the master flat of {', '.join(f.info.name for f in plan.flats)} leaves no valid flat "
                    f"pixel{exc.where}: every pixel there is at or below the flat's dark frames, not finite, or "
                    "saturated in a flat frame", _FIX_EMPTY_FLAT))


def _darkflat(series, config: PreprocessConfig, plan: Plan, bad: list) -> None:
    """Read the dark and flat frames and check them with builder B's rules (every fault at once, D-75d waiver)."""
    images, waive = [dfc.frame_facts(i) for i in series.images], config.waive_exposure_iso_check
    if config.dark is not None:
        darks = [_read(config, r, "dark frame", "dark", R_DARK, bad, plan) for r in config.dark.files]
        plan.darks = tuple(d for d in darks if d is not None)
        if plan.darks:
            found, plan.metadata_check["dark"] = dfc.check_dark_frames(
                [dfc.frame_facts(d) for d in plan.darks], images, waive=waive)
            bad += found
    if config.flat is not None:
        flats = [_read(config, r, "flat frame", "flat", R_FLAT, bad, plan) for r in config.flat.files]
        fdarks = [_read(config, r, "flat dark frame", "flat_dark", R_FLAT, bad, plan) for r in config.flat.dark_files]
        plan.flats = tuple(f for f in flats if f is not None)
        plan.flat_darks = tuple(d for d in fdarks if d is not None)
        if plan.flats and plan.flat_darks:
            found, plan.metadata_check["flat"] = dfc.check_flat_frames(
                [dfc.frame_facts(f) for f in plan.flats], [dfc.frame_facts(d) for d in plan.flat_darks], images,
                waive=waive)
            bad += found
        _master_flat(config, plan, bad)


def _lens(series, config: PreprocessConfig, plan: Plan, bad: list) -> None:
    """Load the lens calibration (builder B's reader) and check its grid and full frame against the images (when
    `series` is None, the record of the configuration alone: the check against the images waits for them)."""
    ref = config.distortion.file
    path = config.resolve(ref)
    if not path.is_file():
        bad.append((R_FILE, f"lens calibration file {ref.path} not found ({path})", "restore the file"))
        return
    from kdic.image import distortion  # noqa: PLC0415  (builder B's module, contract §2)
    try:
        model = distortion.load_lens_model(path, sha256=ref.sha256)
    except PreprocessRefused as exc:
        bad.extend(exc.refusals)
        return
    if series is not None:
        grid, shape = distortion.grid_of(series.images[0])
        bad += distortion.check_lens_grid(model, grid=grid, full_frame_shape=shape)
    plan.calibration_inputs.append({"role": "lens", "path": str(path), "sha256": model.sha256})
    plan.lens, plan.lens_name = model, path.name


def _alone_state(found: tuple[list, str], waive: bool, bad: list) -> str:
    """`metadata_check` from the calibration frames alone: a missing value without the waiver is refused; with the
    waiver and every value present, the images decide between "checked" and "waived"."""
    refusals, state = found
    bad += refusals
    return KNOWN_AFTER if waive and state == "checked" else state


def check_files(config: PreprocessConfig, cuts=()) -> Plan:
    """The calibration files of a configuration without the images (the record of the configuration alone, contract
    §1.3): each file read and its checksum checked; the dark frames checked among themselves (each against the
    first), the flat frames against their own dark frames and against the dark frames, field by field as against the
    images (T087, PREP-W9); every check against the images runs with `preprocess_series`. One `PreprocessRefused`
    with every refusal."""
    bad = cut_refusals(config, cuts)
    plan = Plan(arw=False, method=config.raw_grey, shape=(0, 0), crop=config.crop)
    if config.mask is not None:
        _mask(config, plan, bad, images=False)
    read = lambda refs, label, role, rule: tuple(  # noqa: E731
        f for f in (_read(config, r, label, role, rule, bad, plan) for r in refs) if f is not None)
    waive = config.waive_exposure_iso_check
    if config.dark is not None:
        plan.darks = read(config.dark.files, "dark frame", "dark", R_DARK)
        plan.metadata_check["dark"] = _alone_state(dfc.check_dark_set(
            [dfc.frame_facts(d) for d in plan.darks], waive=waive), waive, bad)
    if config.flat is not None:
        plan.flats = read(config.flat.files, "flat frame", "flat", R_FLAT)
        plan.flat_darks = read(config.flat.dark_files, "flat dark frame", "flat_dark", R_FLAT)
        plan.metadata_check["flat"] = _alone_state(dfc.check_flat_frames(
            [dfc.frame_facts(f) for f in plan.flats], [dfc.frame_facts(d) for d in plan.flat_darks], [],
            waive=waive), waive, bad)
        if plan.darks:
            bad += dfc.check_flats_against_darks([dfc.frame_facts(f) for f in plan.flats],
                                                 [dfc.frame_facts(d) for d in plan.darks], waive=waive)
        _master_flat(config, plan, bad)
    plan.arw = {isinstance(f, ArwImage) for f in plan.darks + plan.flats} == {True}
    if config.distortion is not None:
        _lens(None, config, plan, bad)
    raise_refusals(list(dict.fromkeys(bad)))
    return plan


def empty_frame_refusals(images) -> list:
    """Every prepared frame left with no finite pixel, by the union of the mask file, saturated and flat-invalid
    pixels and the low-pass's growth of them (spec Edge Cases): refused before the analysis, naming the frame."""
    return [(R_MASK, f"frame {k} ({img.info.name}) has no finite pixel left after preparation: the mask file, "
             "saturated and flat-invalid pixels and the low-pass's spread of them leave out every pixel",
             "mask fewer pixels, or remove the low-pass") for k, img in enumerate(images)
            if not np.isfinite(np.asarray(img.data)).any()]


def check_series(series, config: PreprocessConfig, cuts=()) -> Plan:
    """Every check of §3 on all images and calibration files; one `PreprocessRefused` with every refusal."""
    bad = cut_refusals(config, cuts)
    images = series.images
    if not images:
        raise ValueError("a series needs at least one image")
    arw = all(isinstance(i, ArwImage) for i in images)
    if config.raw_grey is not None and not arw:
        names = ", ".join(i.info.name for i in images if not isinstance(i, ArwImage))
        bad.append((R_RAW, f"raw.grey = {config.raw_grey!r} is given for images that are not a7 II RAW ({names})",
                    "remove raw.grey (it applies to a7 II RAW files only)"))
    plan = Plan(arw=arw, method=(config.raw_grey or "mean4") if arw else None, shape=images[0].info.shape,
                crop=config.crop)
    if config.identity:
        raise_refusals(bad)
        return plan
    _series_refusals(series, config, bad)
    if config.mask is not None:
        _mask(config, plan, bad)
    _darkflat(series, config, plan, bad)
    if config.distortion is not None:
        _lens(series, config, plan, bad)
    raise_refusals(list(dict.fromkeys(bad)))
    return plan
