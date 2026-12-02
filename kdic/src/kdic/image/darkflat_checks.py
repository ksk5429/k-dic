"""Dark and flat frames against the images: the checks, the exposure and ISO waiver, the record entries, the op
parameters and the report lines (spec 003 Story 3; FR-009, FR-010, FR-012 with D-75d, FR-032; contract §3, §3.1,
§4, §4.6, §5, §6; lane PREP builder B).

Provenance: written by lane PREP builder B from spec 003 and its contract (specification level); no third-party
code. The preprocessor (`kdic.image.preprocess`) calls these in its all-checks-first pass and gathers the
refusals into one `PreprocessRefused` (FR-005); the arithmetic is `kdic.image.darkflat`.

- Dark frames must equal the images in kind (a7 II RAW mosaic or grey image), size, value type, bits per sample,
  exposure time and ISO; flat frames in kind, size, bits per sample and ISO; the flat's dark frames must equal the
  flat frames in kind, size, value type, bits per sample, exposure time and ISO. Every comparison is an exact
  equality of the recorded values (CHK010) against every distinct value of the other set, so images that differ
  among themselves refuse every dark. Without images (the record of a configuration alone) the dark frames are
  compared with the first of them in kind, size, value type and bits, and the flat frames with the dark frames, on
  the same fields (T087, PREP-W9).
- On both routes the recorded exposure times and ISO of each set (dark frames, flat frames, the flat's dark frames)
  are compared every frame with every other, so the outcome and its words do not depend on the order of the files,
  and the ops state a value only when every frame that records it agrees (lead ruling 30 (a); FR-009, FR-012).
- A missing exposure time or ISO (a TIFF records neither) is refused unless `checks.waive_exposure_iso` is set
  (D-75d); the waiver covers missing values only, so recorded values that differ are still refused; the op's
  `metadata_check` is "waived" when a value was missing and the waiver let it pass, else "checked".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from kdic.image.darkflat import POSITIONS, RECOMMENDED_FRAMES, MasterFlat, MasterFrame
from kdic.image.preprocess_errors import R_DARK, R_FLAT, Refusal
from kdic.io import raw_arw
from kdic.io.images import LoadedImage

WAIVED = "exposure and ISO of the dark and flat frames: not checked (waived)"
NOT_RECORDED = "not recorded"
_FIX_MISSING = ("use frames that record their exposure time and ISO (a7 II RAW files do), or set "
                "checks.waive_exposure_iso = true, which every report of the run then states")
_FIX_DARK = "take dark frames (lens cap on) with the images' camera, size, bit depth, exposure time and ISO"
_FIX_FLAT = "take flat frames at the images' size, bit depth and ISO"
_FIX_FLAT_DARK = "take the flat's dark frames at the flat frames' size, bit depth, exposure time and ISO"
_FIX_DARK_SET = "take all dark frames at the images' exposure time and ISO (lens cap on)"
_FIX_FLAT_SET = "take all flat frames at one exposure time, at the images' ISO"
_FIX_FLAT_DARK_SET = "take all the flat's dark frames at the flat frames' exposure time and ISO"
_LABELS = {"kind": "kind", "shape": "size", "dtype": "value type", "bits_per_sample": "bits per sample",
           "exposure_time_s": "exposure time", "iso": "ISO"}
_METADATA = ("exposure_time_s", "iso")
_SET_WORDS = {"exposure_time_s": "exposure times", "iso": "ISO values"}
_KIND_WORDS = {"arw": "an a7 II RAW mosaic", "image": "a grey image"}


@dataclass(frozen=True)
class FrameFacts:
    """What the checks compare, as recorded (contract §5 `calibration_inputs`)."""

    name: str
    kind: str                         # "arw" (the mosaic is corrected) or "image" (the grey image is corrected)
    shape: tuple[int, int]            # the corrected array: the mosaic for RAW, the grey image otherwise
    dtype: str
    bits_per_sample: int
    exposure_time_s: float | None
    iso: int | None


def _is_arw(image: LoadedImage) -> bool:
    return isinstance(image, raw_arw.ArwImage)


def frame_facts(image: LoadedImage) -> FrameFacts:
    info = image.info
    if _is_arw(image):
        arw = info.arw
        return FrameFacts(info.name, "arw", tuple(int(s) for s in image.native.shape), info.dtype,
                          int(info.bits_per_sample), arw.exposure_time_s, arw.iso)
    return FrameFacts(info.name, "image", tuple(int(s) for s in info.shape), info.dtype, int(info.bits_per_sample),
                      None, None)


def calibration_values(image: LoadedImage) -> np.ndarray:
    """The values dark and flat correction act on: the colour-filter mosaic (float64) of an a7 II RAW frame, which
    is corrected per photosite before the grey conversion (FR-011), else the grey image."""
    if _is_arw(image):
        return np.asarray(image.native, dtype=np.float64)
    return np.asarray(image.data, dtype=np.float64)


def flat_saturated(frames: Sequence[LoadedImage], *, data_bits: int | None = None) -> np.ndarray | None:
    """Photosites (RAW) or pixels saturated in any flat frame (FR-010), each frame by its own level: the reader's
    per-position thresholds for RAW (`ArwMetadata.saturation_threshold_dn`), 2^b - 1 for integer images (b the
    declared data bits, else the container's); None when the frames are float images (no saturation level)."""
    out = None
    for img in frames:
        if _is_arw(img):
            thr = img.info.arw.saturation_threshold_dn                         # by position R, G1, G2, B
            by_colour = {raw_arw._RGGB_PATTERN[r][k]: thr[2 * r + k] for r in (0, 1) for k in (0, 1)}
            flags = raw_arw.saturation_mask(img.native, raw_arw._RGGB_PATTERN,
                                            tuple(by_colour[c] for c in range(4)))
        elif np.issubdtype(np.dtype(img.info.dtype), np.integer):
            bits = data_bits if data_bits is not None else img.info.bits_per_sample
            flags = np.asarray(img.data) >= float(2 ** bits - 1)
        else:
            return None
        out = flags if out is None else (out | flags)
    return out


def _show(field: str, value) -> str:
    if value is None:
        return NOT_RECORDED
    if field == "shape":
        return f"{value[0]} x {value[1]}"
    if field == "kind":
        return _KIND_WORDS.get(value, str(value))
    if field == "exposure_time_s":
        return f"{value:g} s"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _listing(field: str, values) -> str:
    distinct = sorted(set(values), key=lambda v: (str(type(v)), v))
    return ", ".join(_show(field, v) for v in distinct)


def _owner(label: str) -> tuple[str, str]:
    """The possessive and the verb of a set's label: "the images'" and "are", "the first dark frame's" and "is"."""
    plural = label.endswith("s")
    return (f"{label}'" if plural else f"{label}'s"), ("are" if plural else "is")


def _compare(rule, role, frames, against_label, against, strict, metadata, waive, fix, out) -> bool:
    """Append a refusal per differing value; return True when a missing value was let through by the waiver. A
    recorded exposure time or ISO is compared with every recorded value of `against`; only the missing ones are
    waived (FR-012: recorded values that differ are still refused; PREP-W11)."""
    owner, verb = _owner(against_label)
    waived = False
    for f in frames:
        for field in strict + metadata:
            value, others = getattr(f, field), [getattr(a, field) for a in against]
            if field in metadata and (value is None or any(o is None for o in others)):
                if value is None and not waive:
                    word = "no exposure time" if field == "exposure_time_s" else "no ISO"
                    out.append((rule, f"{role} {f.name} records {word}", _FIX_MISSING))
                waived |= waive
                if value is None:
                    continue
                others = [o for o in others if o is not None]
            if any(o != value for o in others):
                if field == "kind":
                    cause = (f"{role} {f.name} is {_show(field, value)}; {against_label} {verb} "
                             f"{_listing(field, others)}")
                else:
                    cause = (f"{role} {f.name}: {_LABELS[field]} {_show(field, value)} differs from "
                             f"{owner} {_listing(field, others)}")
                out.append((rule, cause, fix))
    return waived


def _missing_in(rule, label, frames, fields, waive, out) -> None:
    """One refusal per missing field of a set the frames are compared with (the images, or the flat frames)."""
    if waive:
        return
    for field in fields:
        names = [f.name for f in frames if getattr(f, field) is None]
        if names:
            shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
            word = "exposure time" if field == "exposure_time_s" else "ISO"
            out.append((rule, f"{label} record no {word} ({shown})", _FIX_MISSING))


def _set_disagreements(rule, label, frames, fix, out) -> None:
    """One refusal per field whose recorded values differ among the frames of one set, every frame against every
    other: each value with the files (sorted) that record it, so neither the outcome nor its words depend on the order
    of the files; a value not recorded is not compared, which is the waiver's concern (lead ruling 30 (a), FR-012)."""
    for field in _METADATA:
        names: dict = {}
        for f in frames:
            if getattr(f, field) is not None:
                names.setdefault(getattr(f, field), []).append(f.name)
        if len(names) > 1:
            listing = "; ".join(f"{_show(field, v)} ({', '.join(sorted(n))})" for v, n in sorted(names.items()))
            out.append((rule, f"{label} record different {_SET_WORDS[field]}: {listing}", fix))


def recorded_value(frames: Sequence[FrameFacts], field: str):
    """The value of `field` that every frame recording it records, None when no frame records it; a set whose
    recorded values differ is refused by the checks first, so an op never states one frame's value for the set."""
    values = {getattr(f, field) for f in frames} - {None}
    if len(values) > 1:
        raise ValueError(f"the frames record different {_SET_WORDS[field]}; the checks refuse them first")
    return next(iter(values), None)


def check_dark_frames(darks: Sequence[FrameFacts], images: Sequence[FrameFacts], *,
                      waive: bool) -> tuple[list[Refusal], str]:
    """Refusals (rule `preprocessing dark frames`) and the op's `metadata_check` ("checked" or "waived")."""
    out: list[Refusal] = []
    _missing_in(R_DARK, "the images", images, ("exposure_time_s", "iso"), waive, out)
    waived = _compare(R_DARK, "dark frame", darks, "the images", images, ("kind", "shape", "dtype",
                      "bits_per_sample"), ("exposure_time_s", "iso"), waive, _FIX_DARK, out)
    _set_disagreements(R_DARK, "the dark frames", darks, _FIX_DARK_SET, out)
    return out, "waived" if waived else "checked"


def check_dark_set(darks: Sequence[FrameFacts], *, waive: bool) -> tuple[list[Refusal], str]:
    """The dark frames of a configuration alone, which has no images to compare them with (contract §1.3): kind,
    size, value type and bits against the first dark frame, as `check_dark_frames` compares them with the images; a
    missing exposure time or ISO as there; recorded exposure times and ISO every frame against every other (lead
    ruling 30 (a)). A set that no series can match is refused naming the files and the values (FR-009; T087,
    PREP-W9). Returns the refusals and the op's `metadata_check`."""
    out: list[Refusal] = []
    _compare(R_DARK, "dark frame", darks, "the first dark frame", darks[:1], ("kind", "shape", "dtype",
             "bits_per_sample"), (), waive, _FIX_DARK, out)
    waived = False
    for f in darks:
        for field in _METADATA:
            if getattr(f, field) is None:
                if not waive:
                    word = "no exposure time" if field == "exposure_time_s" else "no ISO"
                    out.append((R_DARK, f"dark frame {f.name} records {word}", _FIX_MISSING))
                waived |= waive
    _set_disagreements(R_DARK, "the dark frames", darks, _FIX_DARK_SET, out)
    return out, "waived" if waived else "checked"


def check_flats_against_darks(flats: Sequence[FrameFacts], darks: Sequence[FrameFacts], *,
                              waive: bool) -> list[Refusal]:
    """Flat frames against the dark frames of a configuration alone: both must equal the images in kind, size, bits
    per sample and ISO, so flat frames that differ from the dark frames there match no series (T087, PREP-W9)."""
    out: list[Refusal] = []
    _compare(R_FLAT, "flat frame", flats, "the dark frames", darks, ("kind", "shape", "bits_per_sample"), ("iso",),
             waive, _FIX_FLAT, out)
    return out


def check_flat_frames(flats: Sequence[FrameFacts], flat_darks: Sequence[FrameFacts], images: Sequence[FrameFacts],
                      *, waive: bool) -> tuple[list[Refusal], str]:
    """Refusals (rule `preprocessing flat frames`) and the op's `metadata_check` ("checked" or "waived")."""
    out: list[Refusal] = []
    _missing_in(R_FLAT, "the images", images, ("iso",), waive, out)
    _missing_in(R_FLAT, "the flat frames", flats, ("exposure_time_s",), waive, out)
    waived = _compare(R_FLAT, "flat frame", flats, "the images", images, ("kind", "shape", "bits_per_sample"),
                      ("iso",), waive, _FIX_FLAT, out)
    waived |= _compare(R_FLAT, "flat dark frame", flat_darks, "the flat frames", flats, ("kind", "shape", "dtype",
                       "bits_per_sample"), ("exposure_time_s", "iso"), waive, _FIX_FLAT_DARK, out)
    _set_disagreements(R_FLAT, "the flat frames", flats, _FIX_FLAT_SET, out)
    _set_disagreements(R_FLAT, "the flat's dark frames", flat_darks, _FIX_FLAT_DARK_SET, out)
    return out, "waived" if waived else "checked"


def calibration_entry(role: str, path: str, sha256: str, facts: FrameFacts) -> dict:
    """One `calibration_inputs` entry of the record (contract §5); a missing value is null (D-75d)."""
    return {"role": role, "path": path, "sha256": sha256, "shape": list(facts.shape), "dtype": facts.dtype,
            "bits_per_sample": facts.bits_per_sample, "exposure_time_s": facts.exposure_time_s, "iso": facts.iso}


def _scalar(value):
    return NOT_RECORDED if value is None else value


def dark_op_params(dark: MasterFrame, sha256s: Sequence[str], *, raw: bool, metadata_check: str,
                   exposure_s: float | None, iso: int | None) -> dict:
    """The params of the `preprocess` op `dark_subtract` (contract §4, order 2): scalars only."""
    return {"name": "dark_subtract", "frames": int(dark.frames), "sha256": ",".join(sha256s),
            "exposure_s": _scalar(exposure_s), "iso": _scalar(iso), "metadata_check": metadata_check,
            "replaces": "black_level_subtracted" if raw else "none"}


def flat_op_params(flat: MasterFlat, sha256s: Sequence[str], dark_sha256s: Sequence[str], *, raw: bool,
                   metadata_check: str, iso: int | None) -> dict:
    """The params of the `preprocess` op `flat_field` (contract §4, order 3): scalars only."""
    norm = "whole-flat mean of valid pixels"
    return {"name": "flat_field", "frames": int(flat.frames), "sha256": ",".join(sha256s),
            "dark_frames": int(flat.dark_frames), "dark_sha256": ",".join(dark_sha256s), "iso": _scalar(iso),
            "normalisation": f"per colour-filter position, {norm}" if raw else norm,
            "metadata_check": metadata_check}


def _short(joined: str) -> str:
    return ", ".join(s[:4] + "…" for s in str(joined).split(",") if s)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _checked(p: Mapping, with_exposure: bool) -> str:
    if p.get("metadata_check") == "waived":
        return WAIVED
    exposure = f"exposure {p['exposure_s']} s and " if with_exposure else ""
    return f"{exposure}ISO {p['iso']} checked"


def dark_line(params: Mapping) -> str:
    """The report line of a `dark_subtract` op, from its params alone (so every report has it, D-75d)."""
    p = dict(params)
    line = (f"Dark subtraction: mean of {_plural(int(p['frames']), 'dark frame')} (sha256 {_short(p['sha256'])}); "
            f"{_checked(p, True)}")
    if p.get("replaces") == "black_level_subtracted":
        line += "; the measured dark replaces the RAW black level from the file's metadata"
    return line + "."


def flat_line(params: Mapping) -> str:
    """The report line of a `flat_field` op, from its params alone."""
    p = dict(params)
    return (f"Flat-field correction: divided by the master flat (mean of {_plural(int(p['frames']), 'flat frame')}, "
            f"sha256 {_short(p['sha256'])}, minus the mean of {_plural(int(p['dark_frames']), 'dark frame')}, "
            f"sha256 {_short(p['dark_sha256'])}) and multiplied by its {p['normalisation']}; "
            f"{_checked(p, False)}.")


def _noise_text(entry: Mapping, unit: str) -> tuple[str, str]:
    spatial = f"spatial standard deviation {entry['spatial_std']:.4g} {unit}"
    if entry.get("own_noise") is None:
        return spatial, f"its own noise: {entry.get('own_noise_note', 'not estimable from one frame')}"
    return spatial, f"its own noise {entry['own_noise']:.4g} {unit}"


def master_lines(master_frames: Mapping) -> list[str]:
    """The report lines of the record's `master_frames` (FR-032; contract §6)."""
    lines = []
    dark = master_frames.get("dark")
    if dark:
        spatial, own = _noise_text(dark, "DN")
        text = (f"Master dark: {spatial}; {own} ({_plural(int(dark['frames']), 'frame')}), the same in every "
                "corrected image, so it does not average out and the static noise floor cannot show it.")
        if dark.get("warning"):
            text += (" Warning: the master dark's own noise is not smaller than the dark pattern it removes; "
                     f"{dark['warning']}.")
        if int(dark["frames"]) < RECOMMENDED_FRAMES:
            text += f" K-DIC recommends at least {RECOMMENDED_FRAMES} dark frames."
        lines.append(text)
    flat = master_frames.get("flat")
    if flat:
        spatial, own = _noise_text(flat, "of its mean")
        positions = flat.get("positions", ["all"])
        where = " per colour-filter position (" + ", ".join(positions) + ")" if positions != ["all"] else ""
        text = (f"Master flat{where}: {spatial}; {own} ({_plural(int(flat['frames']), 'flat frame')}, "
                f"{_plural(int(flat['dark_frames']), 'dark frame')}), the same in every corrected image; "
                f"{_plural(int(flat.get('invalid_pixels', 0)), 'flat pixel')} at or below its dark or saturated, "
                "masked.")
        if int(flat["frames"]) < RECOMMENDED_FRAMES:
            text += f" K-DIC recommends at least {RECOMMENDED_FRAMES} flat frames."
        lines.append(text)
        if flat.get("noise_factor_range"):
            lines.append(noise_factor_line(*flat["noise_factor_range"]))
    return lines


def noise_factor_line(lo: float, hi: float) -> str:
    return (f"Flat-field division scales each pixel's noise by a factor between {lo:.4g} and {hi:.4g}; the "
            "predicted uncertainty is approximate.")


__all__ = ["FrameFacts", "NOT_RECORDED", "POSITIONS", "WAIVED", "calibration_entry", "calibration_values",
           "check_dark_frames", "check_dark_set", "check_flat_frames", "check_flats_against_darks", "dark_line",
           "dark_op_params", "flat_line", "flat_op_params", "flat_saturated", "frame_facts", "master_lines", "noise_factor_line",
           "recorded_value"]
