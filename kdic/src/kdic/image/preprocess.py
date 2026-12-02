"""The image preprocessor: an explicit, recorded image preparation between reading the images and correlating them
(spec 003; contract §1-§2, §4, §5; lane PREP, D-71, D-73, D-75).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. The public names are those of the contract; the work is split over `preprocess_config` (the file),
`preprocess_checks` (every check before any image), `preprocess_apply` (the operations in their fixed order),
`preprocess_record` (`kdic-preprocess/1`) and `preprocess_positions` (positions under a crop).

- Identity (no configuration, or one that names no operation) returns the very series it was given: nothing is
  copied, so values, stored samples, dtype, shape, order and checksums are the reader's (FR-001).
- Otherwise every check runs first and one `PreprocessRefused` names every fault (FR-005); then each frame is
  prepared in the fixed order (FR-002) into a new frame whose `native` and `info.sha256` stay the input's.
- `preprocess_settings` is called on every route, identity included: it joins the reader's conversions and every
  operation to `AnalysisSettings.image_filtering` (GPG row A2) through `with_image_filtering`, moves the member's
  full-frame positions into a crop and fills Table 6.1 row C4 with a lens model (FR-003, FR-021, FR-033, F3).
- `saturation_masks` passes each frame's saturation mask on the analysed grid without changing a frame (D-75c).
"""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from kdic.hardware import CameraCalibration
from kdic.image.prefilter import check_prefilter
from kdic.image.preprocess_apply import Applied, apply, detect, plan_operations
from kdic.image.preprocess_checks import KNOWN_AFTER, check_files, check_series, cut_refusals, empty_frame_refusals
from kdic.image.preprocess_config import (  # noqa: F401  (re-exported, contract §1.1)
    CONFIG_SCHEMA, RAW_GREY_METHODS, DarkSpec, DistortionSpec, FileRef, FlatSpec, LowpassSpec, PreprocessConfig,
    load_preprocess_config,
)
from kdic.image.preprocess_errors import (  # noqa: F401  (re-exported, contract §1.1)
    R_BITS, R_CONFIG, R_CROP, R_CUT, R_DARK, R_DISTORTION, R_EXPORT, R_FILE, R_FLAT, R_LOWPASS, R_MASK, R_RAW,
    R_REPLAY, R_SATURATION, R_SETTINGS, RULE_IDS, MixedDepthRefused, PreprocessRefused, PreprocessWarning,
    SmoothingWarning, raise_refusals,
)
from kdic.image.preprocess_positions import (
    bare, crop_of, crop_refusals, declare, frame_refusals, positions_frame, shift_settings,
)
from kdic.image.preprocess_record import (  # noqa: F401  (re-exported)
    ORDER, PREPROCESS_SCHEMA, build_record, identity_warnings, results_block, values_sha256,
)
from kdic.io.images import ImageSeries, LoadedImage, read_image, read_series
from kdic.io.runstore import sha256_file
from kdic.settings import AnalysisSettings

CUT_OPERATIONS: tuple[str, ...] = ()   # operations cut from this build (D-71a); empty unless the lead cuts (T048)
KNOWN_AFTER_PREPARATION = ("frames", "original_shape", "saturation_in_images")   # of the record of a configuration


@dataclass(frozen=True, eq=False)
class PreprocessedSeries(ImageSeries):
    record: Mapping[str, Any] = field(default_factory=dict)
    roi_mask: np.ndarray | None = None           # the member's ROI mask image cut to the crop (§4.4)
    saturation: tuple = ()                       # per frame, the §4.1 mask on the output grid, or None (D-75c)


def check_cuts(config: PreprocessConfig) -> None:
    """Refuse an operation cut from this build with "<operation>: not in this build" (FR-031)."""
    raise_refusals(cut_refusals(config, CUT_OPERATIONS))


def _emit(texts) -> None:
    for text in texts:
        cls = SmoothingWarning if text.startswith("a Gaussian low-pass filter") else PreprocessWarning
        warnings.warn(text, cls, stacklevel=3)


def _roi_mask(obj, crop, shape) -> np.ndarray | None:
    """The member's full-frame ROI mask image as a read-only bool array cut to the crop; another size than the
    full frame is refused, because the cut would truncate it silently and the engine takes the array as given."""
    if obj is None:
        return None
    if isinstance(obj, (str, Path)):
        obj = read_image(obj)
    arr = (np.asarray(obj.native) != 0) if isinstance(obj, LoadedImage) else np.asarray(obj, dtype=bool)
    if arr.shape != tuple(shape):
        raise_refusals([(R_MASK, f"the ROI mask image is {' x '.join(map(str, arr.shape))}, the images "
                         f"{shape[0]} x {shape[1]} (the full frame, before any crop)",
                         "use an ROI mask image of the full frame's size")])
    if crop is not None:
        x0, y0, w, h = crop
        arr = arr[y0:y0 + h, x0:x0 + w]
    arr = np.ascontiguousarray(arr)
    arr.setflags(write=False)
    return arr


def _config(config) -> PreprocessConfig:
    if config is None:
        return PreprocessConfig()
    if not isinstance(config, PreprocessConfig):
        raise TypeError(f"config must be a PreprocessConfig or None, got {type(config).__name__}")
    return config


def preprocess_series(series: ImageSeries, config: PreprocessConfig | None = None, *,
                      roi_mask_image=None) -> ImageSeries:
    """The series prepared by `config`; identity returns `series` itself (FR-001)."""
    config = _config(config)
    plan = check_series(series, config, CUT_OPERATIONS)
    if config.identity:
        _emit(identity_warnings(series.images, saturation_masks(series, config), config))
        return series
    roi_mask = _roi_mask(roi_mask_image, config.crop, plan.shape)
    out = apply(series, config, plan)
    raise_refusals(empty_frame_refusals(out.images))
    record = build_record(config, images=out.images, saturation=out.saturation, applied=out, plan=plan,
                          inputs=series.images)
    _emit(record["warnings"])
    return PreprocessedSeries(out.images, series.mixed_depth_confirmed, record=record, roi_mask=roi_mask,
                              saturation=out.saturation)


def _config_record(config: PreprocessConfig) -> dict:
    """The record of a configuration alone (contract §1.3): every operation with the params that the configuration
    and its calibration files fix, each calibration file's sha256 (every file read and checked; a fault is refused)
    and the master frames; `known_after_preparation` names each value that only the images decide."""
    after = list(KNOWN_AFTER_PREPARATION)
    if config.identity:
        rec = build_record(config)
    else:
        plan = check_files(config, CUT_OPERATIONS)
        out = Applied(images=(), saturation=())
        plan_operations(config, plan, out)
        rec = build_record(config, applied=out, plan=plan)
        after += [f"operations.{name}.metadata_check" for role, name in (("dark", "dark_subtract"),
                  ("flat", "flat_field")) if plan.metadata_check.get(role) == KNOWN_AFTER]
    rec["known_after_preparation"] = after
    return rec


def preprocess_record(config: PreprocessConfig | None = None, series: ImageSeries | None = None) -> dict:
    """The record: of the configuration alone, of an identity series, or of the output of `preprocess_series`."""
    config = _config(config)
    if isinstance(series, PreprocessedSeries):
        if series.record.get("config_sha256") != config.config_sha256:
            raise ValueError("the series was prepared with another configuration (config_sha256 differs)")
        return dict(series.record)
    if series is None:
        return _config_record(config)
    if not config.identity:
        raise ValueError("preprocess_record(config, series) needs the output of preprocess_series(series, config)")
    return build_record(config, images=series.images, saturation=saturation_masks(series, config))


def saturation_masks(series: ImageSeries, config: PreprocessConfig | None = None) -> tuple:
    """One read-only bool array per frame on the analysed grid (None for float images); changes no frame."""
    if isinstance(series, PreprocessedSeries):
        return series.saturation
    config = _config(config)
    method = config.raw_grey or "mean4"
    out = []
    for img in series.images:
        sat = detect(img, method, config.data_bits)
        if sat is not None:
            if config.crop is not None:
                x0, y0, w, h = config.crop
                sat = sat[y0:y0 + h, x0:x0 + w]
            sat = np.ascontiguousarray(sat, dtype=bool)
            sat.setflags(write=False)
        out.append(sat)
    return tuple(out)


_FIX_STALE = ("start from the member's settings without the preprocessing and crop operations of the earlier "
              "preparation, with every position in full-frame pixels")
_FIX_READER = "start from the member's settings without the reader conversions of other images"
_FIX_FRAME = ('declare positions_frame = "full" for full-frame positions, or give the member\'s settings, positions in '
              "full-frame pixels and no crop op (as the results file's parameters.requested and the report's Settings "
              "block hold them), or the analysed settings unchanged")


def _op_label(op) -> str:
    p = dict(op.params)
    if op.kind == "crop":
        return f"crop (x0 {p['x0']}, y0 {p['y0']}, width {p['width']}, height {p['height']})"
    if op.kind == "reader_conversion" and p.get("detail"):
        return f"{p.get('name')} ({p['detail']})"
    return str(p.get("name"))


def _replaced(ops) -> set:
    """The reader conversions that an operation of the series replaces (F12), by name."""
    return {dict(op.params).get("replaces") for op in ops if op.kind == "preprocess"} - {None, "none"}


def _stale_refusals(settings: AnalysisSettings, ops, lens) -> list:
    """`preprocess` and `crop` ops and a lens model of the settings that are not the series' own (settings of
    another preparation, whose positions may already be moved; T070, PREP-W3), and reader conversions the frames
    do not carry and no operation replaces (settings joined to other images; T077, PREP-W8) (FR-013, FR-021)."""
    own, replaced = set(ops), _replaced(ops)
    bad = [(R_SETTINGS, f"the settings list {_op_label(op)}, an operation of another preparation that this series "
            "was not prepared with", _FIX_STALE) for op in settings.image_filtering
           if op.kind in ("preprocess", "crop") and bare(op) not in own]
    bad += [(R_SETTINGS, f"the settings list the reader conversion {_op_label(op)}, which the frames of this series "
             "do not carry (settings joined to other images)", _FIX_READER) for op in settings.image_filtering
            if op.kind == "reader_conversion" and op not in own and dict(op.params).get("name") not in replaced]
    held = settings.calibration.lens_distortion if settings.calibration is not None else ""
    if settings.calibration is not None and settings.calibration.lens_model_sha256 and held != (lens or {}).get("text"):
        bad.append((R_SETTINGS, "the settings hold the lens model of another preparation in row C4, which this "
                    f"series was not prepared with ({held})", _FIX_STALE))
    return bad


def _outside_crop_refusals(settings: AnalysisSettings, crop) -> list:
    """Settings whose crop op declares the analysed frame: their positions are read in the crop (contract §2
    behaviour 2). A position outside the crop's own frame shows full-frame positions declared as analysed ones,
    which would be analysed off by the crop offset (T076, PREP-W6; lead ruling, fix round 3)."""
    w, h = crop[2], crop[3]
    found = crop_refusals(settings, (0, 0, w, h), frame="analysed px")
    if not found:
        return []
    return [(R_SETTINGS, f"the settings declare positions_frame = 'analysed' for this series' crop, so their positions "
             f"are read as analysed positions in the crop (0 <= x <= {w - 1}, 0 <= y <= {h - 1}), and they leave it: "
             + "; ".join(cause for _, cause, _ in found), _FIX_FRAME)]


def preprocess_settings(settings: AnalysisSettings, series: ImageSeries) -> AnalysisSettings:
    """Settings that list every operation of the series (reader conversions included) with positions in the
    analysed frame, the crop op declaring it (`positions_frame` = "analysed"), and the lens model in row C4; refuses
    a position outside a crop (`preprocessing crop`) and settings of another preparation or other images, or whose
    crop op declares no positions frame (`preprocessing settings`). Settings without the crop op are the member's,
    in full-frame pixels; settings with it are read in the frame they declare, and joined once."""
    ops = series.image_filtering
    lens = getattr(series, "record", {}).get("lens")
    crop, held = crop_of(ops), crop_of(settings.image_filtering)
    bad = _stale_refusals(settings, ops, lens)
    if crop is not None and held == crop:
        bad += frame_refusals(settings)
    raise_refusals(bad)
    replaced = _replaced(ops)
    keep = tuple(bare(op) for op in settings.image_filtering
                 if not (op.kind == "reader_conversion" and dict(op.params).get("name") in replaced))
    from kdic.io.images import with_image_filtering  # noqa: PLC0415
    out = with_image_filtering(dataclasses.replace(settings, image_filtering=keep), ops)
    if crop is not None:
        if held is None or positions_frame(settings) == "full":
            raise_refusals(crop_refusals(settings, crop))
            out = shift_settings(out, -crop[0], -crop[1])
        else:
            raise_refusals(_outside_crop_refusals(settings, crop))
        out = declare(out, "analysed")
    if lens:
        cal = settings.calibration if settings.calibration is not None else CameraCalibration()
        out = dataclasses.replace(out, calibration=dataclasses.replace(cal, lens_distortion=lens["text"],
                                                                       lens_model_sha256=lens["sha256"]))
    check_prefilter(out)
    return out


def _replay_refusals(record: Mapping) -> list:
    bad = []
    items = [("input image", f.get("path"), f.get("input_sha256")) for f in record.get("frames", [])]
    items += [(c["role"], c.get("path"), c.get("sha256")) for c in record.get("calibration_inputs", [])]
    for role, path, sha in items:
        p = Path(path) if path else None
        if p is None or not p.is_file():
            bad.append((R_REPLAY, f"the {role} {path} that the record names is missing", "restore the file"))
        elif sha256_file(p) != sha:
            bad.append((R_REPLAY, f"the {role} {p.name} has changed since the run (sha256 differs from {sha})",
                        "restore the file the record names"))
    return bad


def replay_series(record: Mapping, *, allow_mixed_depth: bool = False) -> ImageSeries:
    """Prepare the recorded input files again from the record and check every prepared frame's checksum."""
    raise_refusals(_replay_refusals(record))
    series = read_series([f["path"] for f in record["frames"]], allow_mixed_depth=allow_mixed_depth)
    out = preprocess_series(series, PreprocessConfig.from_record(record))
    got = preprocess_record(PreprocessConfig.from_record(record), out)["frames"] if isinstance(
        out, PreprocessedSeries) else [{"output_sha256": values_sha256(i.data)} for i in out.images]
    diff = [f["name"] for f, g in zip(record["frames"], got) if f["output_sha256"] != g["output_sha256"]]
    if diff:
        raise PreprocessRefused([(R_REPLAY, f"the prepared values of {', '.join(diff)} differ from the record",
                                  "replay on the build that made the record")])
    return out
