"""Refusals and warnings of the image preprocessor (spec 003 FR-005, FR-029, FR-031; contract §1.3, §3.1).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. `kdic.image.preprocess` re-exports every name here (contract §1.1).

Each refusal is the sentence "<rule id>: <cause>; fix: <fix>", the form the facade's `refusal_from_engine` parses
by rule id. One `PreprocessRefused` holds every refusal found, so a configuration is refused in full, before any
image is processed (FR-005).
"""
from __future__ import annotations

from kdic.image.prefilter import PrefilterWarning
from kdic.io.images import MixedBitDepthError

R_CONFIG = "preprocessing config"
R_FILE = "preprocessing calibration file"
R_RAW = "preprocessing RAW grey"
R_BITS = "preprocessing bit depth"
R_SATURATION = "preprocessing saturation"
R_DARK = "preprocessing dark frames"
R_FLAT = "preprocessing flat frames"
R_CROP = "preprocessing crop"
R_MASK = "preprocessing mask"
R_DISTORTION = "preprocessing distortion"
R_LOWPASS = "preprocessing low-pass"
R_CUT = "preprocessing not in this build"
R_REPLAY = "preprocessing replay"
R_EXPORT = "preprocessing export"
R_SETTINGS = "preprocessing settings"     # fix round 1 (T070, PREP-W3): settings of another preparation
RULE_IDS = (R_CONFIG, R_FILE, R_RAW, R_BITS, R_SATURATION, R_DARK, R_FLAT, R_CROP, R_MASK, R_DISTORTION,
            R_LOWPASS, R_CUT, R_REPLAY, R_EXPORT, R_SETTINGS)

Refusal = tuple[str, str, str]          # (rule id, cause, fix)


def sentence(rule: str, cause: str, fix: str) -> str:
    return f"{rule}: {cause}; fix: {fix}"


class PreprocessRefused(ValueError):
    """Every refusal of one configuration and series, as (rule id, cause, fix); str() gives one sentence per line."""

    def __init__(self, refusals) -> None:
        items = tuple((str(r), str(c), str(f)) for r, c, f in refusals)
        if not items:
            raise ValueError("a PreprocessRefused needs at least one refusal")
        unknown = sorted({r for r, _, _ in items} - set(RULE_IDS))
        if unknown:
            raise ValueError(f"unknown preprocessing rule ids {unknown}")
        self.refusals = items
        super().__init__("\n".join(sentence(*r) for r in items))

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r for r, _, _ in self.refusals))


class MixedDepthRefused(PreprocessRefused, MixedBitDepthError):
    """A series that mixes bit depths while preprocessing is on (FR-007; rule `preprocessing bit depth`, F11)."""


class SmoothingWarning(PrefilterWarning):
    """The Gaussian low-pass of the preprocessor is on: smoothing biases DIC results (FR-019; contract §1.3)."""


class PreprocessWarning(UserWarning):
    """A report-only fact of the preprocessor (saturated pixels kept, unused container bits, a noisy master dark)."""


def raise_refusals(refusals) -> None:
    """Raise one exception holding every refusal: `MixedDepthRefused` when one of them is the bit-depth mix."""
    items = list(refusals)
    if not items:
        return
    mixed = any(r == R_BITS and "mixes bit depths" in c for r, c, _ in items)
    raise (MixedDepthRefused if mixed else PreprocessRefused)(items)
