"""The robust-matching profile: unit RQ5's options turned on for images with a poor pattern and uneven light (D-166,
D-166e: "robust and reliable results generation instead of accuracy with poor result").

Provenance: written by the RQ5 builder from the author's direction D-166 to D-166e (53 DECISIONS.md) and the unit's
own measurements (kdic/tests/test_rq5_adaptive_subset.py, test_rq5_match_prefilter.py); no third-party code.

`profile(settings)` returns the settings with
- `Subset.adaptive`: subsets grow per point from the settings' size S in steps of 10 px up to min(3 S, S + 40) px
  (odd), until the predicted translation uncertainty is at most 0.05 px; a point below the acceptance at every size
  is kept with flag KEPT_LOW_QUALITY (`kdic.core.adaptive_subset`);
- the "highpass" match prefilter of sigma = S / 3 px (rounded; `kdic.image.match_prefilter`), against light that
  changes inside a subset.
A value the caller already set is kept: settings that hold an `AdaptiveSubset`, or any match prefilter, keep theirs.
The "gaussian" match prefilter (against noise) is not part of the profile: a smoothed run has no predicted sigma
without a noise model of images prepared alike, so it stays the user's explicit choice. Every number is [prop]. The
defaults of `AnalysisSettings` are untouched: a run that does not call `profile` is the run it was.
"""
from __future__ import annotations

import dataclasses

from kdic.image import match_prefilter
from kdic.settings import AdaptiveSubset, AnalysisSettings, ImageOp

GROWTH_PX = 40                 # the largest subset is at most this much above the settings' size [prop]
GROWTH_FACTOR = 3              # ... and at most this many times it [prop]
HIGHPASS_SIGMA_FRACTION = 3    # the high-pass blur's sigma is the subset size over this [prop]


def max_size(size: int) -> int:
    """The profile's largest subset for the settings' size: min(3 S, S + 40) px, odd."""
    top = min(GROWTH_FACTOR * size, size + GROWTH_PX)
    return top if top % 2 else top - 1


def highpass_sigma(size: int) -> float:
    """The profile's high-pass sigma for the settings' size: S / 3 px, rounded to a whole pixel (at least 1)."""
    return float(max(1, round(size / HIGHPASS_SIGMA_FRACTION)))


def profile(settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` with adaptive subsets and the high-pass match prefilter on (module docstring)."""
    subset, ops = settings.subset, tuple(settings.image_filtering)
    if subset.adaptive is None:
        subset = dataclasses.replace(subset, adaptive=AdaptiveSubset(max_size(subset.size)))
    if not match_prefilter.ops(settings):
        ops += (ImageOp.match_prefilter(match_prefilter.HIGHPASS, highpass_sigma(subset.size)),)
    if subset == settings.subset and ops == tuple(settings.image_filtering):
        return settings
    return dataclasses.replace(settings, subset=subset, image_filtering=ops)
