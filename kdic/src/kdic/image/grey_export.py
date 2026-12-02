"""The grey export: the reader's grey images of a7 II RAW files, for lens calibration on the analysis grid (spec 003
FR-036; D-75e; contract §8.1).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. One single-page 64-bit float TIFF per frame (`kdic.io.images.write_tiff`), holding the grey values exactly:
black-subtracted values below zero are kept and nothing is rescaled, rounded or clipped (FR-021); saturated
values are kept too (a calibration tool needs every pixel) and counted in the provenance file. The provenance
`grey_export.json` is written last, so a folder without it is incomplete. Every refusal comes before anything is
written: the run folder's rules (no folder beside an input image, never a non-empty folder; `kdic.io.runstore`)
and no folder inside a sealed record (a folder holding `manifest.json`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kdic.image import raw_grey
from kdic.image.preprocess_checks import configured
from kdic.image.preprocess_config import PreprocessConfig
from kdic.image.preprocess_errors import R_EXPORT, raise_refusals
from kdic.image.preprocess_record import values_sha256
from kdic.io.images import write_tiff
from kdic.io.raw_arw import ArwImage
from kdic.io.runstore import MANIFEST, sha256_file

GREY_EXPORT_SCHEMA = "kdic-grey-export/1"
PROVENANCE = "grey_export.json"


def place_refusals(series, folder: Path, what: str) -> list[tuple[str, str]]:
    """(cause, fix) for a `folder` (holding `what`) in an input image's folder or in a sealed record (FR-030)."""
    bad = []
    target = Path(folder).resolve()
    for parent in sorted({Path(i.info.path).resolve().parent for i in series.images}):
        if target == parent or target.is_relative_to(parent):
            bad.append((f"{what} lies in the image folder {parent}; nothing is written beside the input images "
                        "(FR-030)", "name a folder outside every image folder"))
    for up in (target, *target.parents):
        if (up / MANIFEST).is_file():
            bad.append((f"{what} lies in the sealed record {up}", "name a folder outside it"))
            break
    return bad


def _folder_refusals(series, folder: Path) -> list:
    bad = []
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        bad.append((R_EXPORT, f"folder {folder} exists and is not empty; an export never writes over files",
                    "name a new folder"))
    return bad + [(R_EXPORT, cause, fix) for cause, fix in place_refusals(series, folder, f"folder {folder}")]


def export_refusals(series, config: PreprocessConfig, folder) -> list:
    bad = [(R_EXPORT, f"the export writes the reader's grey images by the RAW method alone; the configuration also "
            f"names {k}", "remove every operation but raw.grey") for k in configured(config) if k != "raw_grey"]
    other = [i.info.name for i in series.images if not isinstance(i, ArwImage)]
    if other:
        bad.append((R_EXPORT, f"{', '.join(other)} are not a7 II RAW files; other images are on their analysis grid "
                    "already", "export RAW files only"))
    return bad + _folder_refusals(series, Path(folder))


def _values(img: ArwImage, method: str) -> np.ndarray:
    if method == "mean4":
        return np.asarray(img.data)
    return raw_grey.green_channel(img.native, raw_grey.RGGB, raw_grey.by_index(img.info.arw.black_level))


def export_grey(series, config: PreprocessConfig, folder) -> dict:
    """Write the grey image of every a7 II RAW frame into a new `folder`; returns the provenance (§8.1)."""
    from kdic import __version__  # noqa: PLC0415
    from kdic.identity import code_identity  # noqa: PLC0415
    raise_refusals(export_refusals(series, config, folder))
    method = config.raw_grey or "mean4"
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    frames = []
    for k, img in enumerate(series.images):
        values = _values(img, method)
        name = f"{k:04d}_{Path(img.info.name).stem}_{method}.tif"
        write_tiff(root / name, values)
        frames.append({"frame": k, "name": img.info.name, "input_sha256": img.info.sha256,
                       "black_level": [int(b) for b in img.info.arw.black_level], "file": name,
                       "file_sha256": sha256_file(root / name), "values_sha256": values_sha256(values),
                       "saturated_pixels": int(np.count_nonzero(raw_grey.frame_saturated(img, method)))})
    prov = {"schema": GREY_EXPORT_SCHEMA, "kdic_version": __version__, "code_identity": code_identity(),
            "config": config.to_mapping(), "config_sha256": config.config_sha256, "method": method,
            "rule": raw_grey.RULES[method], "grid": "superpixel", "centre": raw_grey.CENTRE,
            "full_frame_shape": [int(s) for s in series.images[0].info.shape], "lens_distortion": "not corrected",
            "frames": frames}
    with open(root / PROVENANCE, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(prov, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return json.loads(json.dumps(prov))
