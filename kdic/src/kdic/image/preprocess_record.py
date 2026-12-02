"""The record `kdic-preprocess/1` (spec 003 FR-003, FR-022-FR-024, FR-032; contract §5, §7).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. The record holds the configuration and its checksum, every operation, every calibration file with its
checksum, the master frames' noise, the crop offset, the lens model (applied after correlation), the K-DIC version
and code identity, and per image its input checksum, the checksum of the prepared values and its counts. The
prepared values' checksum stays in the record, never in the settings, so `settings_id` does not depend on images.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from kdic.image.preprocess_apply import Applied, masks_in_images
from kdic.image.preprocess_checks import Plan
from kdic.image.preprocess_config import PreprocessConfig
from kdic.io.raw_arw import ArwImage

PREPROCESS_SCHEMA = "kdic-preprocess/1"
ORDER = ("saturation", "dark_subtract", "flat_field", "raw_grey", "data_bits", "rescale", "crop", "mask",
         "gaussian_lowpass")
FLOAT_SATURATION = "saturation: not defined for float images"
BLOCK_DROPS = ("frames",)


def values_sha256(a) -> str:
    """sha256 of dtype|shape|C-order bytes, every NaN as one bit pattern (as int's `field.inputs` and
    `result_digest` hash arrays)."""
    arr = np.ascontiguousarray(a)
    if arr.dtype.kind == "f":
        arr = np.where(np.isnan(arr), np.array(np.nan, dtype=arr.dtype), arr)
    return hashlib.sha256(f"{arr.dtype.str}|{arr.shape}|".encode("ascii") + arr.tobytes()).hexdigest()


def _count(mask) -> int | None:
    return None if mask is None else int(np.count_nonzero(mask))


def frame_entries(images, saturation) -> list[dict]:
    out = []
    for k, img in enumerate(images):
        data = np.asarray(img.data)
        finite = data[np.isfinite(data)]
        sat = saturation[k] if k < len(saturation) else None
        out.append({"frame": k, "name": img.info.name, "path": img.info.path, "input_sha256": img.info.sha256,
                    "output_sha256": values_sha256(data), "shape": [int(s) for s in data.shape],
                    "full_scale": img.info.full_scale, "max_value": float(finite.max()) if finite.size else None,
                    "saturated_pixels": _count(sat), "masked_pixels": int(np.count_nonzero(np.isnan(data)))})
    return out


def size_warning(inputs, config: PreprocessConfig) -> str | None:
    """The record's statement of a series of several image sizes that the crop made one size (lead ruling 155 (d)(2);
    FR-013: the original size is recorded): each image's size, since original_shape is the first image's."""
    shapes = [tuple(i.info.shape) for i in inputs]
    if len(set(shapes)) < 2 or config.crop is None:
        return None
    sizes = "; ".join(f"{i.info.name} {s[0]} x {s[1]}" for i, s in zip(inputs, shapes))
    return (f"the images differ in size ({sizes}; rows x columns); the crop (x0, y0, width, height) = "
            f"{tuple(config.crop)} lies inside every image, so every prepared frame is {config.crop[3]} x "
            f"{config.crop[2]}; original_shape is the first image's (lead ruling 155 (d)(2), FR-013)")


def kept_saturation_warning(frames: list[dict]) -> str | None:
    counts = [f["saturated_pixels"] for f in frames]
    if not any(counts):
        return None
    listing = "; ".join(f"frame {f['frame']}: {f['saturated_pixels']}" for f in frames)
    return (f"saturated pixels keep their values ({listing}); the analysis's exclusion of saturated pixels (S7b) "
            "has not landed, so they enter the correlation")


def container_warning(images, config: PreprocessConfig) -> str | None:
    if config.data_bits is not None:
        return None
    infos = [i.info for i in images if not isinstance(i, ArwImage) and i.info.full_scale is not None]
    if not infos:
        return None
    used, box = max(i.value_bits for i in infos), infos[0].bits_per_sample
    if used >= box:
        return None
    return (f"the data use {used} of {box} bits; the saturation level is the container's {2 ** box - 1}; declare "
            f"bit_depth.data_bits = {used} if the camera writes {used}-bit data")


def identity_warnings(images, saturation, config: PreprocessConfig) -> list[str]:
    """The report-only facts of an identity series (D-75c), without building its record."""
    counts = [{"frame": k, "saturated_pixels": _count(s)} for k, s in enumerate(saturation)]
    return [w for w in (container_warning(images, config), kept_saturation_warning(counts)) if w]


def lens_block(plan: Plan | None, config: PreprocessConfig) -> dict | None:
    m = None if plan is None else plan.lens
    if m is None:
        return None
    from kdic.image.distortion import lens_text  # noqa: PLC0415  (builder B's C4 and A9 text, contract §4.3)
    block = {**m.to_record(), "file": plan.lens_name, "text": lens_text(m, plan.lens_name)}
    if config.crop is not None:
        shifted = m.shifted(config.crop[0], config.crop[1])
        block["centre_after_crop"] = [shifted.cx, shifted.cy]                # FR-015
    return block


def saturation_state(images, config: PreprocessConfig) -> str:
    if all(i.info.full_scale is None for i in images) and images:
        return FLOAT_SATURATION
    return "masked" if masks_in_images(config) else "unchanged"


def build_record(config: PreprocessConfig, *, images=(), saturation=(), applied: Applied | None = None,
                 plan: Plan | None = None, inputs=()) -> dict:
    """The record of one preparation; `images` are the prepared frames (the input under identity)."""
    from kdic import __version__  # noqa: PLC0415
    from kdic.identity import code_identity  # noqa: PLC0415
    frames = frame_entries(images, saturation)
    for f, img in zip(frames, inputs):
        f["input_sha256"], f["path"] = img.info.sha256, img.info.path
    warnings = list(applied.warnings) if applied is not None else []
    for w in (container_warning(inputs or images, config), size_warning(inputs, config),
              None if masks_in_images(config) else kept_saturation_warning(frames)):
        if w:
            warnings.append(w)
    original = list(inputs[0].info.shape) if inputs else (list(images[0].info.shape) if images else None)
    rec = {
        "schema": PREPROCESS_SCHEMA, "identity": config.identity, "kdic_version": __version__,
        "code_identity": code_identity(), "config": config.to_mapping(), "config_sha256": config.config_sha256,
        "config_dir": config.base_dir, "order": list(ORDER),
        "operations": [] if applied is None else [{"kind": op.kind, "params": dict(op.params)} for op in applied.ops],
        "replaced_reader_conversions": [] if applied is None else list(applied.replaced),
        "saturation_in_images": saturation_state(images, config) if images else (
            "masked" if masks_in_images(config) else "unchanged"),
        "calibration_inputs": [] if plan is None else list(plan.calibration_inputs),
        "master_frames": {"dark": None, "flat": None} if applied is None else dict(applied.master_frames),
        "metadata_check": {} if plan is None else dict(plan.metadata_check),
        "crop_offset": [0, 0] if config.crop is None else [config.crop[0], config.crop[1]],
        "original_shape": original, "lens": lens_block(plan, config), "frames": frames, "warnings": warnings,
    }
    return json.loads(json.dumps(rec))


def _names(ops) -> str:
    return ", ".join(str(o["params"].get("name", o["kind"])) for o in ops) or "none"


def record_disagreements(settings, record) -> list[str]:
    """Why `record` is not the record of the preparation these settings were joined to (the results writer's check,
    contract §7; FR-021, FR-022; T070, PREP-W3): another crop, other operations, another lens model, the record of
    a configuration alone, or no record for settings that list a preparation."""
    from kdic.image.preprocess_positions import bare, crop_of  # noqa: PLC0415
    staged = [bare(op) for op in settings.image_filtering if op.kind in ("preprocess", "crop")]   # image operations
    held = settings.calibration
    lens = held.lens_distortion if held is not None and held.lens_model_sha256 else None   # the mark (ruling 79 (c))
    if record is None:
        return ((["these settings list preprocess or crop ops; to_refresults needs their record (preprocess_record=, "
                  "spec 003 FR-022)"] if staged else [])
                + (["these settings hold a lens model in row C4; to_refresults needs their record (preprocess_record="
                    ", spec 003 FR-022)"] if lens else []))
    bad = []
    if "known_after_preparation" in record:
        bad.append("the record is of a configuration alone (preprocess_record(config)); to_refresults needs the "
                   "record of the prepared series")
    want = [{"kind": op.kind, "params": dict(op.params)} for op in staged]
    ops = [] if record.get("identity") else list(record.get("operations") or [])
    if ops != want:
        bad.append(f"the record lists the operations {_names(ops)}; the settings {_names(want)}" if _names(ops) !=
                   _names(want) else "the record's operations differ from the settings' in their parameters")
    crop = crop_of(staged)
    offset = [0, 0] if crop is None else [int(crop[0]), int(crop[1])]
    got = list(record.get("crop_offset") or [0, 0])
    if got != offset:
        bad.append(f"the record's crop offset {got}; the settings' crop is at {offset}")
    if (record.get("lens") or {}).get("text") != lens:
        bad.append("the record's lens model differs from row C4 of the settings")
    return bad


def lens_refusals(settings, images=None) -> list[tuple[str, str, str]]:
    """Settings that hold K-DIC's lens model in row C4 run only on images that carry the record of that preparation
    (a `PreprocessedSeries`, whose `record` the run writes): the writer refuses them otherwise, so `kdic.check_analysis`
    states it before a run folder exists, with or without one (lead ruling 79 (c), IO-1; ruling 170, T7-21 E1).
    Refused when the images carry no record, or when `record_disagreements(settings, record)` names a difference.
    Free text in row C4 is the user's record of a lens and is not concerned."""
    held = settings.calibration
    if held is None or not held.lens_model_sha256:
        return []
    record = getattr(images, "record", None)
    if record is None:
        return [("preprocessing settings", "the settings hold the lens model of a preparation in row C4 "
                 f"({held.lens_distortion}), but the images carry no preparation record",
                 "analyse the prepared series (preprocess_series) these settings were joined to, or remove the lens "
                 "model from row C4 of the settings")]
    return [("preprocessing settings", f"{why} (the preparation record of the images)",
             "analyse the prepared series these settings were joined to (preprocess_settings of that series)")
            for why in record_disagreements(settings, record)]


def results_block(record: dict | None) -> dict:
    """`meta.preprocess` of a results file (contract §7): the record without its per-image array."""
    if record is None or record.get("identity"):
        return {"schema": PREPROCESS_SCHEMA, "identity": True}
    return {k: v for k, v in record.items() if k not in BLOCK_DROPS}
