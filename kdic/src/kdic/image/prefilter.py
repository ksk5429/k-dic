"""Optional Gaussian pre-filter, always reported, with the optical low-pass flag (KR-006; ARCH 3 `image/prefilter.py`).

Provenance: written from KR-006, GPG2 5.2.2, Tip 5.3 and Caution 5.2 and GPG1 Rec. 5.1 as KR-006 quotes them
(specification level); no third-party DIC code.

- The filter is off by default (`AnalysisSettings.image_filtering` holds no `gaussian` op). When on, it is the
  sampled Gaussian w_k = exp(-k^2 / (2 sigma^2)), k = -r..r, r = (size - 1) / 2, normalised to unit sum and
  applied separably (rows, then columns) with the whole-sample mirror boundary that the B-spline uses (KR-030).
- Its state and the optical low-pass record (`optical_lowpass`: yes, no, unknown) appear in every settings table
  (GPG row A2, `report/gpg_tables.py`); `filter_state` gives both for a report.
- A digital pre-filter on top of a physical optical low-pass filter warns (GPG1 Rec. 5.1, E1p:3003-3005, via
  GDR:313-317): "If a physical anti-aliasing filter was used during image acquisition, digital pre-filtering is
  not recommended."
- The image preprocessor's Gaussian low-pass (spec 003 FR-019, FR-020) is recorded as the `preprocess` op
  `gaussian_lowpass` and applied by the preprocessor, never here; the pre-filter state and the optical low-pass
  warning count it as a pre-filter, and `withhold_predicted_sigma` is the preprocessor's side of plan C7 (lead
  ruling 2): a smoothed run reports no predicted uncertainty, because that prediction assumes unfiltered pixel
  noise.
"""
from __future__ import annotations

import math
import warnings
from typing import Iterable, Mapping

import numpy as np
from scipy import ndimage

from kdic.settings import AnalysisSettings, ImageOp

LOWPASS_OP = "gaussian_lowpass"                      # the preprocessor's op name (spec 003 contract §4, order 8)
SIGMA_ARRAYS = ("sigma_u", "sigma_v", "cov_uv")
SIGMA_NOT_VALID = "not valid for smoothed images"    # spec 003 FR-019
# lead rulings 176 (g) R-2 and 190 (c)(1): S5's single-image estimate is not a noise model of smoothed images (its
# Laplacian residual misses what the filter removed), so a smoothed run given no noise model has no noise estimate and
# takes KR-011's fallback (fixed ZNCC >= 0.9, flagged); FR-019: the noise-referenced rule needs a model of static
# images prepared alike
NO_SINGLE_IMAGE_ESTIMATE = ("the single-image estimator assumes unfiltered pixel noise and this run's images are "
                            "smoothed ({ops}); give a noise model measured from static images prepared alike (spec "
                            "003 FR-019, FR-025) for the noise-referenced rule")


class PrefilterWarning(UserWarning):
    """A digital pre-filter is applied on top of a physical optical low-pass filter (KR-006)."""


def gaussian_kernel(sigma: float, size: int) -> np.ndarray:
    """The normalised 1-D kernel of `size` (odd, >= 3) taps."""
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"gaussian sigma must be a finite number > 0, got {sigma!r}")
    if isinstance(size, bool) or not isinstance(size, int) or size < 3 or size % 2 == 0:
        raise ValueError(f"gaussian size must be an odd int >= 3, got {size!r}")
    r = size // 2
    k = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / float(sigma)) ** 2)
    return w / w.sum()


def gaussian_prefilter(image, sigma: float, size: int) -> np.ndarray:
    """Separable Gaussian of the image (float64), whole-sample mirror boundary; the input is not modified."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"the pre-filter takes a 2-D grey image, got shape {img.shape}")
    w = gaussian_kernel(sigma, size)
    out = ndimage.correlate1d(img, w, axis=0, mode="mirror", output=np.float64)
    return ndimage.correlate1d(out, w, axis=1, mode="mirror", output=np.float64)


def apply_image_filtering(image, ops: Iterable[ImageOp]) -> np.ndarray:
    """Apply the `gaussian` ops of GPG row A2 in order. Reader conversions and crops are applied by
    `kdic.io.images` when the image is read and checked, so they are records here, not operations."""
    out = np.array(image, dtype=np.float64, copy=True)
    for op in ops:
        if op.kind == "gaussian":
            p = dict(op.params)
            out = gaussian_prefilter(out, p["sigma"], p["size"])
    return out


def _smoothing(op: ImageOp) -> bool:
    if op.kind == "match_prefilter":      # unit RQ5: the engine's own Gaussian (`kdic.image.match_prefilter`)
        return dict(op.params).get("name") == "gaussian"
    return op.kind == "gaussian" or (op.kind == "preprocess" and dict(op.params).get("name") == LOWPASS_OP)


def _gaussians(settings: AnalysisSettings) -> tuple[ImageOp, ...]:
    return tuple(op for op in settings.image_filtering if _smoothing(op))


def smoothing_ops(settings: AnalysisSettings) -> tuple[ImageOp, ...]:
    """Every pre-filter of GPG row A2: the `gaussian` ops and the preprocessor's `gaussian_lowpass` op."""
    return _gaussians(settings)


def withhold_predicted_sigma(arrays: Mapping, settings: AnalysisSettings) -> tuple[dict, str | None]:
    """A new mapping without the predicted-uncertainty arrays when the settings smooth the images, and the
    `sigma_definition` text that says why (plan C7, lead ruling 2; spec 003 FR-019); unchanged, and None, otherwise.
    The engine's output step calls this and names the acceptance rule it used beside it."""
    ops = smoothing_ops(settings)
    if not ops:
        return dict(arrays), None
    note = (f"withheld: the predicted uncertainty is {SIGMA_NOT_VALID} ({'; '.join(op.describe() for op in ops)}); "
            "it assumes unfiltered pixel noise, so only a noise floor measured from static images with the same "
            "preprocessing applies (spec 003 FR-019)")
    return {k: v for k, v in arrays.items() if k not in SIGMA_ARRAYS}, note


def prefilter_warnings(settings: AnalysisSettings) -> tuple[str, ...]:
    ops = _gaussians(settings)
    if ops and settings.optical_lowpass == "yes":
        names = "; ".join(op.describe() for op in ops)
        return (f"a digital pre-filter ({names}) is applied on top of the camera's physical optical low-pass "
                "filter; GPG1 Rec. 5.1: 'If a physical anti-aliasing filter was used during image acquisition, "
                "digital pre-filtering is not recommended.' (E1p:3003-3005; KR-006)",)
    return ()


def check_prefilter(settings: AnalysisSettings) -> None:
    """Emit every pre-filter warning as a `PrefilterWarning`."""
    for message in prefilter_warnings(settings):
        warnings.warn(message, PrefilterWarning, stacklevel=2)


def filter_state(settings: AnalysisSettings) -> dict:
    """The pre-filter state for a report: the Gaussian ops ("none" when off) and the optical low-pass record."""
    ops = _gaussians(settings)
    return {"prefilter": "; ".join(op.describe() for op in ops) or "none",
            "optical_lowpass": settings.optical_lowpass,
            "digital_on_optical": bool(ops) and settings.optical_lowpass == "yes"}
