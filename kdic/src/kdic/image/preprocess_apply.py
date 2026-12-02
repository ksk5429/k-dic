"""The operations of the preprocessor, per image, in the fixed order of spec 003 FR-002 (contract §2 behaviour 3,
§4, §4.1, §4.5-§4.7).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. Order: saturation detection (on the input samples) -> dark subtraction -> flat-field correction -> RAW to
grey -> bit-depth declaration or rescale -> crop -> mask -> Gaussian low-pass. Nothing is clipped, resampled or
stretched; masked pixels become NaN. The dark and flat arithmetic, its op params and its record are builder B's
(`kdic.image.darkflat`, `kdic.image.darkflat_checks`); the low-pass is `kdic.image.prefilter.gaussian_prefilter`,
unchanged.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from kdic.image import darkflat as df
from kdic.image import darkflat_checks as dfc
from kdic.image import raw_grey
from kdic.image.prefilter import gaussian_kernel, gaussian_prefilter
from kdic.image.preprocess_checks import Plan, configured
from kdic.image.preprocess_config import PreprocessConfig
from kdic.io.images import LoadedImage, check_geometry
from kdic.io.raw_arw import ArwImage, superpixel_any
from kdic.settings import ImageOp

VALUE_CHANGING = ("dark", "flat", "raw_grey", "rescale", "lowpass")
IMAGE_OPS = ("dark", "flat", "raw_grey", "data_bits", "rescale", "crop", "mask", "lowpass", "saturation")
ENGINE_REACH = "the engine's interpolation reach"


@dataclass
class Applied:
    images: tuple
    saturation: tuple
    ops: tuple[ImageOp, ...] = ()
    replaced: tuple[str, ...] = ()
    master_frames: dict = field(default_factory=lambda: {"dark": None, "flat": None})
    warnings: list = field(default_factory=list)


def masks_in_images(config: PreprocessConfig) -> bool:
    """Saturated pixels become NaN in the images: asked for, or an operation changes grey values (FR-008)."""
    return config.saturation_mask is True or any(k in configured(config) for k in VALUE_CHANGING)


def _frozen(a) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def detect(img: LoadedImage, method: str | None, data_bits: int | None) -> np.ndarray | None:
    """Saturated pixels on the frame's grey grid, from its input samples (contract §4.1); None for float data."""
    if isinstance(img, ArwImage):
        return raw_grey.frame_saturated(img, method or "mean4")
    native = np.asarray(img.native)
    if not np.issubdtype(native.dtype, np.integer):
        return None
    top = 2 ** (data_bits or img.info.bits_per_sample) - 1
    return native == top if native.ndim == 2 else np.any(native[..., :3] == top, axis=-1)


def _cut(a, crop):
    if a is None or crop is None:
        return a
    x0, y0, w, h = crop
    return a[y0:y0 + h, x0:x0 + w]


def _masters(plan: Plan, out: Applied):
    """The master dark (`MasterFrame`) and master flat (`MasterFlat`), builder B's arithmetic (FR-009, FR-010)."""
    dark = flat = None
    if plan.darks:
        dark = df.master_frame([dfc.calibration_values(f) for f in plan.darks])
        out.master_frames["dark"] = dark.to_record()
        if dark.warning:
            out.warnings.append(f"master dark: {dark.warning}")
    if plan.flats:
        flat = plan.master_flat                       # made and checked in the all-checks pass (T078)
        out.master_frames["flat"] = flat.to_record()
    return dark, flat


def _black_mosaic(img: ArwImage) -> np.ndarray:
    black = raw_grey.by_index(img.info.arw.black_level)
    p = np.asarray(raw_grey.RGGB)
    out = np.empty(img.native.shape, dtype=np.float64)
    for r in (0, 1):
        for k in (0, 1):
            out[r::2, k::2] = float(black[p[r, k]])
    return out


def _cells(flags: np.ndarray, method: str) -> np.ndarray:
    if method == "mean4":
        return superpixel_any(flags)
    (r1, k1), (r2, k2) = raw_grey._green_cells(raw_grey.RGGB)
    return flags[r1::2, k1::2] | flags[r2::2, k2::2]


def _full_scale(img: LoadedImage, plan: Plan, config: PreprocessConfig, dark) -> float | None:
    """The full scale after the operations (contract §4.6): camera white minus the master dark per position; a
    declared `data_bits` level is the input's full scale, before the dark is taken from it (§3)."""
    fs = img.info.full_scale if config.data_bits is None else float(2 ** config.data_bits - 1)
    if isinstance(img, ArwImage) and plan.method == "green_channel":
        white, black = img.info.arw.camera_white_level, img.info.arw.black_level       # by cell position
        greens = [(0, 1, 1), (1, 0, 2)]                                                 # (row, column, position)
        fs = sum(white[p] - (black[p] if dark is None else float(np.mean(dark.mean[r::2, k::2])))
                 for r, k, p in greens) / 2.0
    elif isinstance(img, ArwImage) and dark is not None:
        fs = df.full_scale_after_dark(dark.mean, camera_white=img.info.arw.camera_white_level, pattern=raw_grey.RGGB)
    elif dark is not None and fs is not None:
        fs = df.full_scale_after_dark(dark.mean, full_scale=fs)
    if config.rescale is not None and fs is not None:
        fs = fs * config.rescale
    return fs


def _values(img: LoadedImage, plan: Plan, config: PreprocessConfig, dark, flat):
    """(grey values, invalid mask on the grey grid) after dark, flat, RAW grey and rescale."""
    inv = None
    gain, invalid = (None, None) if flat is None else (flat.gain, flat.invalid)
    if isinstance(img, ArwImage):
        if dark is not None or flat is not None:
            sub = _black_mosaic(img) if dark is None else dark.mean
            base = df.correct(dfc.calibration_values(img), dark=sub, gain=gain, invalid=invalid)
            vals = raw_grey.grey(base, plan.method, raw_grey.RGGB, (0, 0, 0, 0))
            inv = None if invalid is None else _cells(np.asarray(invalid, bool), plan.method)
        elif plan.method == "green_channel":
            vals = raw_grey.green_channel(img.native, raw_grey.RGGB, raw_grey.by_index(img.info.arw.black_level))
        else:
            vals = img.data
    elif dark is not None or flat is not None:
        vals = df.correct(dfc.calibration_values(img), dark=None if dark is None else dark.mean, gain=gain,
                          invalid=invalid)
        inv = None if invalid is None else np.asarray(invalid, bool)
    else:
        vals = img.data
    if config.rescale is not None:
        vals = np.asarray(vals, dtype=np.float64) * config.rescale
    return vals, inv


def operations(config: PreprocessConfig, plan: Plan, dark=None,
               flat=None) -> tuple[tuple[ImageOp, ...], tuple[str, ...]]:
    """The ops of the series, in the order of contract §4, and the reader conversions they replace."""
    ops, replaced = [], []
    if dark is not None:
        facts = [dfc.frame_facts(f) for f in plan.darks]           # the value every recording frame agrees on
        ops.append(ImageOp("preprocess", dfc.dark_op_params(
            dark, [f.info.sha256 for f in plan.darks], raw=plan.arw, metadata_check=plan.metadata_check["dark"],
            exposure_s=dfc.recorded_value(facts, "exposure_time_s"), iso=dfc.recorded_value(facts, "iso"))))
        replaced += ["black_level_subtracted"] if plan.arw else []
    if flat is not None:
        ops.append(ImageOp("preprocess", dfc.flat_op_params(
            flat, [f.info.sha256 for f in plan.flats], [f.info.sha256 for f in plan.flat_darks], raw=plan.arw,
            metadata_check=plan.metadata_check["flat"],
            iso=dfc.recorded_value([dfc.frame_facts(f) for f in plan.flats], "iso"))))
    if plan.method == "green_channel":
        ops.append(raw_grey.op("green_channel"))
        replaced.append(raw_grey.REPLACES)
    if config.data_bits is not None:
        ops.append(ImageOp.preprocess("data_bits", bits=config.data_bits))
    if config.rescale is not None:
        ops.append(ImageOp.preprocess("rescale", factor=config.rescale))
    if config.crop is not None:
        ops.append(ImageOp.crop(*config.crop))                  # checked on every frame by preprocess_checks
    if config.mask is not None or masks_in_images(config) or config.flat is not None:
        ops.append(ImageOp.preprocess(
            "mask", saturation="masked" if masks_in_images(config) else "passed",
            mask_sha256=plan.mask_sha256 or "none", flat_invalid="masked" if config.flat is not None else "none",
            exclusion_margin=ENGINE_REACH))
    if config.lowpass is not None:
        w = gaussian_kernel(config.lowpass.sigma, config.lowpass.size)
        factor = float(np.sum(w * w)) ** 2
        ops.append(ImageOp.preprocess("gaussian_lowpass", sigma=config.lowpass.sigma, size=config.lowpass.size,
                                      boundary="mirror", noise_variance_factor=factor,
                                      noise_correlation_px=config.lowpass.size))
    return tuple(ops), tuple(replaced)


def smoothing_text(op: ImageOp) -> str:
    p = dict(op.params)
    f = p["noise_variance_factor"]
    return (f"a Gaussian low-pass filter (sigma {p['sigma']}, size {p['size']}) was applied. Smoothing biases DIC "
            f"results and changes the noise floor: for white camera noise this filter multiplies the noise variance "
            f"by {f:.3f} (the standard deviation by {math.sqrt(f):.2f}) and correlates the noise over "
            f"{p['noise_correlation_px']} pixels. The predicted uncertainty assumes unfiltered pixel noise and is "
            "not valid for these images; only a noise floor measured from static images with the same "
            "preprocessing applies.")


def _frame(img: LoadedImage, vals, sat, conversions, full_scale) -> LoadedImage:
    data = _frozen(np.asarray(vals, dtype=np.float64))
    info = dataclasses.replace(img.info, conversions=conversions, shape=tuple(int(s) for s in data.shape),
                               full_scale=full_scale)
    if isinstance(img, ArwImage):
        flags = sat if sat is not None else np.zeros(data.shape, bool)
        return ArwImage(data, img.native, info, _frozen(flags))
    return LoadedImage(data, img.native, info)


def plan_operations(config: PreprocessConfig, plan: Plan, out: Applied):
    """The master frames, the ops, the replaced reader conversions and the warnings of a plan, into `out`; the
    master dark and flat are returned for the frames. Used by `apply` and by the record of a configuration alone."""
    if not any(k in configured(config) for k in IMAGE_OPS):
        return None, None                            # only a lens model: no image operation
    dark, flat = _masters(plan, out)
    out.ops, out.replaced = operations(config, plan, dark, flat)
    out.warnings += [smoothing_text(op) for op in out.ops if dict(op.params).get("name") == "gaussian_lowpass"]
    return dark, flat


def apply(series, config: PreprocessConfig, plan: Plan) -> Applied:
    """Every frame prepared in the fixed order; the input frames are never changed."""
    images = series.images
    sats = [_cut(detect(i, plan.method, config.data_bits), plan.crop) for i in images]
    out = Applied(images=images, saturation=tuple(None if s is None else _frozen(s) for s in sats))
    if not any(k in configured(config) for k in IMAGE_OPS):
        return out                                   # only a lens model: the frames are the input's own objects
    dark, flat = plan_operations(config, plan, out)
    nan_sat = masks_in_images(config)
    mask = _cut(plan.mask, plan.crop)
    frames = []
    for img, sat in zip(images, out.saturation):
        vals, inv = _values(img, plan, config, dark, flat)
        if plan.crop is not None:                               # the cut of check_geometry, one frame at a time
            vals = check_geometry([LoadedImage(np.asarray(vals), img.native, img.info)], plan.crop).arrays[0]
        inv = _cut(inv, plan.crop)
        bad = np.zeros(vals.shape, dtype=bool)
        for m in (mask, sat if nan_sat else None, inv):
            if m is not None:
                bad |= m
        if bad.any():
            vals = np.array(vals, dtype=np.float64, copy=True)
            vals[bad] = np.nan
        if config.lowpass is not None:
            vals = gaussian_prefilter(vals, config.lowpass.sigma, config.lowpass.size)
        keep = tuple(op for op in img.info.conversions if dict(op.params).get("name") not in out.replaced)
        frames.append(_frame(img, vals, sat, keep + out.ops, _full_scale(img, plan, config, dark)))
    out.images = tuple(frames)
    return out
