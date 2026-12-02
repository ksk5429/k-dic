"""The run report's "Preprocessing" section (spec 003 FR-003, FR-008, FR-012, FR-014, FR-019, FR-023, FR-032;
contract §6; D-75c, D-75d).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. The operation lines come from the settings' `preprocess` and `crop` ops, which every `settings.json` holds,
so every report of a run carries them; the per-image counts, the master-frame noise and the lens model come from
the record (`kdic-preprocess/1`) when the run folder holds it. The text holds no time stamp.
"""
from __future__ import annotations

from typing import Mapping

from kdic.image.distortion import NOT_CORRECTED as LENS_NOT  # noqa: F401  (builder B's text, used by run_report)

TITLE = "## Preprocessing"
IDENTITY = "Preprocessing: none (identity)."
NO_IMAGE_OP = "Preprocessing: no image operation (the analysed images are the reader's own)."   # lens only
NO_DARKFLAT = "Dark and flat correction: not applied."
NOT_RECORDED = "per-image counts: not recorded in this run folder"
EXCLUDED = "The analysis left out and flagged every subset that touches one."          # D-75c: the strict profile
EXCLUDED_D166E = ("The analysis left the clipped pixels out of each subset, flagged every subset that holds a "
                  "saturated pixel and masked those with too few usable pixels (D-166e).")    # the robust profile
NOT_EXCLUDED = ("They were not excluded in this build: the analysis's exclusion of saturated pixels (S7b) has not "
                "landed, so they entered the correlation.")
POLE = {3: 0.27, 5: 0.43}     # |z1| of the B-spline prefilter: 2 - sqrt(3) at degree 3, 0.4306 at degree 5
_SKIP = ("a Gaussian low-pass", "saturated pixels keep", "master dark:")


def engine_reach(degree: int) -> int:
    """Pixels the engine excludes around a non-finite pixel: its tap reach, degree // 2 + 2 (int core/screen.py)."""
    return int(degree) // 2 + 2


def _p(op) -> dict:
    return dict(op.params)


def _calib(role: str, line: str, record) -> list[str]:
    """A dark or flat op's line from its params and its master frame's lines from the record (builder B's text)."""
    from kdic.image.darkflat_checks import master_lines  # noqa: PLC0415
    block = ((record or {}).get("master_frames") or {}).get(role)
    return [line] + ([f"   {ln}" for ln in master_lines({role: block})] if block else [])


def _mask(p: dict, record, degree: int) -> list[str]:
    frames = (record or {}).get("frames") or []
    counts = "; ".join(f"frame {f['frame']}: {f['saturated_pixels']}" for f in frames)
    sat = ("saturated pixels masked" + (f" ({counts})" if counts else "") if p.get("saturation") == "masked"
           else "saturated pixels keep their values (passed to the analysis)")
    sha = p.get("mask_sha256", "none")
    parts = [sat, "no mask file" if sha == "none" else f"mask file sha256 {sha}"]
    if p.get("flat_invalid") == "masked":
        parts.append("flat-invalid pixels masked")
    reach = engine_reach(degree)
    return [f"Mask: {'; '.join(parts)}; subsets within {reach} px of a masked pixel are left out; beyond that, the "
            f"engine's fill of masked pixels still affects the interpolation by a factor of about "
            f"{POLE.get(degree, POLE[5])} per pixel, not counted in this result."]


def _rule_line(settings, acceptance: Mapping | None) -> str:
    """FR-019's line: the rule the run applied (lead ruling 13; RT-1), or before a run the rule in its settings."""
    if acceptance is None:
        return f"   Acceptance rule in the run's settings: {settings.acceptance.describe()}."
    from kdic.report.acceptance import stated  # noqa: PLC0415
    return f"   Acceptance rule the run applied: {stated(acceptance)}."


def _lowpass(p: dict, settings, acceptance) -> list[str]:
    from kdic.image.preprocess_apply import smoothing_text  # noqa: PLC0415
    from kdic.settings import ImageOp  # noqa: PLC0415
    text = smoothing_text(ImageOp("preprocess", p))
    return [f"Gaussian low-pass: sigma {p['sigma']} px, size {p['size']}, {p.get('boundary', 'mirror')} boundary.",
            f"   Warning: {text[0].upper()}{text[1:]}",
            _rule_line(settings, acceptance)]


def _op_lines(op, settings, record, acceptance=None) -> list[str]:
    if op.kind == "crop":
        p = _p(op)
        return [f"Crop (windowing): x0 {p['x0']}, y0 {p['y0']}, width {p['width']}, height {p['height']} full-frame "
                "px; every position in this report is in full-frame pixels."]
    p = _p(op)
    name = p.get("name")
    if name in ("dark_subtract", "flat_field"):
        from kdic.image.darkflat_checks import dark_line, flat_line  # noqa: PLC0415  (builder B's lines)
        dark = name == "dark_subtract"
        return _calib("dark" if dark else "flat", (dark_line if dark else flat_line)(p), record)
    if name == "raw_grey":
        return [f"RAW to grey: green channel, {p['rule']}; each value stands for the cell centre ({p['centre']}); it "
                "replaces the reader's superpixel mean."]
    if name == "data_bits":
        return [f"Data bits: {p['bits']} declared; no value changed; saturation level {2 ** p['bits'] - 1}."]
    if name == "rescale":
        return [f"Rescale: every value and the full scale multiplied by {p['factor']}."]
    if name == "mask":
        return _mask(p, record, settings.interpolant.degree)
    if name == "gaussian_lowpass":
        return _lowpass(p, settings, acceptance)
    return [f"{op.describe()}."]


def lens_line(settings, record=None) -> str | None:
    lens = (record or {}).get("lens")
    text = None
    if lens:
        text = lens["text"]
    elif settings.calibration is not None and settings.calibration.lens_model_sha256:     # the mark, ruling 79 (c)
        text = settings.calibration.lens_distortion
    return None if text is None else f"Lens distortion: {text}"


def _saturation(record, saturation_exclusion) -> list[str]:
    if not record:
        return []
    state = record.get("saturation_in_images")
    if state and state.startswith("saturation: not defined"):
        return ["Saturation: not defined for float images."]
    if state != "unchanged":
        return []
    counts = "; ".join(f"frame {f['frame']}: {f['saturated_pixels']}" for f in record.get("frames") or [])
    loosened = str(saturation_exclusion or "").startswith("saturation (D-166e)")   # the engine's sentence (FIX-GATE)
    return [f"Saturated pixels (values unchanged): {counts or 'not recorded'}.",
            (EXCLUDED_D166E if loosened else EXCLUDED) if saturation_exclusion else NOT_EXCLUDED]


def preprocessing_section(settings, record: Mapping | None = None, *, saturation_exclusion=None,
                          acceptance: Mapping | None = None) -> str:
    """The "## Preprocessing" section of one run: identity, or the ops in the order applied, with the record's
    counts and noise when given. `saturation_exclusion` is the engine's statement of its exclusion (S7b); `acceptance`
    the rule the run applied (its result's `acceptance` block; RT-1)."""
    ops = [op for op in settings.image_filtering if op.kind in ("preprocess", "crop")]
    lines: list[str] = []
    lens = lens_line(settings, record)
    if not ops:
        lines.append(NO_IMAGE_OP if lens else IDENTITY)          # a lens model alone is not identity (§2)
    for k, op in enumerate(ops, start=1):
        first, *rest = _op_lines(op, settings, record, acceptance)
        lines += [f"{k}. {first}"] + rest
    names = {_p(op).get("name") for op in ops}
    if not names & {"dark_subtract", "flat_field"}:
        lines.append(NO_DARKFLAT)
    if ops:
        frames = (record or {}).get("frames")
        lines.append("Per image: " + "; ".join(
            f"frame {f['frame']} ({f['name']}): saturated {f['saturated_pixels']}, masked {f['masked_pixels']}"
            for f in frames) + "." if frames else f"Per image: {NOT_RECORDED}.")
    lines += _saturation(record, saturation_exclusion)
    if lens:
        lines.append(lens + ". Tables and figures marked \"corrected\" are in lens-corrected full-frame pixels; all "
                     "others in recorded full-frame pixels.")
    lines += [f"Warning: {w}" for w in (record or {}).get("warnings", []) if not str(w).startswith(_SKIP)]
    return TITLE + "\n\n" + "\n".join(lines)
