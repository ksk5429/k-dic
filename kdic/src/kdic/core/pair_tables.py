"""The whole-frame products of an image pair, once per image in a run (TRAIN8 unit X6-PERF; results unchanged).

Provenance: written by the X6-PERF builder (12 Nov 2026), moved out of `core.screen.ImagePair.build` so that the
module stays within KR-155's line cap; no third-party code.

`tables_and_coeffs` makes what `ImagePair.build` made in its own body: the reference tables f, f_x, f_y of the
reference image's B-spline ("correct" tap rule) and the current image's B-spline coefficients padded by the tap
reach with S5's whole-sample mirror. `fill` is None, or `pair_prep.build`'s ((clip_ref, clip_cur), filled): a side
with a clip map is prefiltered as filled(image, clip) (clipped pixels filled, D-166e), so a clipped pair is
prefiltered once instead of twice. Inside a run's `image.frame_cache.scope` each product of an image (and clip map)
is made once and shared read-only (the key is the sha256 of the bytes and the settings); outside a scope every call
computes it, as before.
"""
from __future__ import annotations

import numpy as np

from kdic.core.subset import ReferenceTables
from kdic.image import frame_cache
from kdic.image.bspline import BSplineImage


def _padded(coeffs: np.ndarray, reach: int) -> np.ndarray:
    return np.ascontiguousarray(np.pad(coeffs, reach, mode="reflect"))        # = S5's whole-sample mirror


def tables_and_coeffs(rf: np.ndarray, cf: np.ndarray, degree: int, tap_rule: str, reach: int, fill=None):
    """(ReferenceTables of rf, padded coefficients of cf): `ImagePair.build`'s products (module docstring)."""
    (clip_r, clip_c), filled = ((None, None), None) if fill is None else fill
    tables = frame_cache.cached("reference_tables", (rf, clip_r, int(degree)), lambda: ReferenceTables.from_spline(
        BSplineImage.from_image(rf if clip_r is None else filled(rf, clip_r), degree, "correct")),
        keep=frame_cache.REFERENCES)
    coeffs = frame_cache.cached("current_coeffs", (cf, clip_c, int(degree), tap_rule, reach), lambda: _padded(
        BSplineImage.from_image(cf if clip_c is None else filled(cf, clip_c), degree, tap_rule).coeffs, reach))
    return tables, coeffs
