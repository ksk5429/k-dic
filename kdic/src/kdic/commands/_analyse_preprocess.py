"""`k-dic analyse --preprocess CONFIG` for the crop only (lead ruling 153 (d)(2): PREP's coordination item C5, its
narrow part; KR-003; spec 003 FR-013, FR-022, FR-026).

Provenance: written by the KDIC-WRITERS builder from ruling 153 (d)(2) and PREP's contract
(specs/003-image-preprocessor/contracts/preprocess_api.md sections 1-2, 7, 8; specification level) and K-DIC's own
code; no third-party code. A leading underscore, so `commands.discover()` skips it.

The file is PREP's kdic-preprocess-config/1, read by `load_preprocess_config`, and it must name a crop and nothing
else; any other operation, or no crop, is refused (only the crop of C5 is in this build). The images are read by S5's
`read_series` and prepared by PREP's own `preprocess_series` (its checks, its one-size rule and its crop) with the
ROI mask image cut to the crop; the settings are PREP's `preprocess_settings` (the crop op, declaring the analysed
frame, and every position moved into the crop). The prepared series carries PREP's record, which `_analyse_run.run`
puts into the result (blocks["preprocess"]) and the result file's writer into `meta.preprocess`, with x and y in
full-frame pixels (`io.schema.to_refresults`, FR-013, FR-022). `--static` with it is refused: the static images
would be analysed uncropped. Every refusal is raised before any run folder exists.
"""
from __future__ import annotations

import warnings

from kdic.image.preprocess import load_preprocess_config, preprocess_series, preprocess_settings
from kdic.image.preprocess_checks import configured
from kdic.io.images import read_series

RULING = "lead ruling 153 (d)(2)"
CROP_ONLY = f"--preprocess: this build applies a crop only ({RULING}; PREP's C5, its narrow part)"


def refusals(config, static) -> list[str]:
    """Why the configuration cannot run with `k-dic analyse` in this build ([] when it can)."""
    named = configured(config)
    out = []
    if "crop" not in named:
        out.append(f"{CROP_ONLY}, and the file names no crop; fix: give the crop (x0, y0, width, height)")
    others = [n for n in named if n != "crop"]
    if others:
        out.append(f"{CROP_ONLY}, and the file also names {', '.join(others)}; fix: remove them, or prepare the "
                   "images through the programming interface")
    if static:
        out.append(f"{CROP_ONLY}: --static with --preprocess would estimate the noise model on uncropped static "
                   "images; fix: give --noise-sigma, or leave --static out")
    return out


def prepare(path, images, settings, roi_mask, *, static=None):
    """(the prepared series, its settings, the ROI mask image cut to the crop or None) for `k-dic analyse`."""
    config = load_preprocess_config(path)
    bad = refusals(config, static)
    if bad:
        raise ValueError("the analysis cannot start:\n- " + "\n- ".join(bad))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # PREP's warnings are in its record (meta.preprocess)
        prepared = preprocess_series(read_series(images), config, roi_mask_image=roi_mask)
    mask = None if roi_mask is None else prepared.roi_mask
    return prepared, preprocess_settings(settings, prepared), mask
