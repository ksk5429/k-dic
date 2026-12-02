"""The pixel preparation of `screen.ImagePair.build` and `screen.prescreen`'s rule for truncated subsets (KR-012 (d),
KR-027, KR-091).

Provenance: `_full_scale`, `_filled`, `_dilated` and `_truncated_support` were moved here unchanged from
`core/screen.py` by unit T9-INT1 (KR-155: screen.py had grown to 431 lines with T9-EDGE's truncated subsets); their
provenance is screen.py's (KR-012 (d) the full scale of the FLAT threshold, KR-027 the support rule, KR-091 and
D-166e's share rule for truncated subsets, unit T9-EDGE). No third-party code. `core/screen.py` imports all four
back, so every caller reads them there as before (`screen._full_scale`, `screen._filled`, `screen._dilated`).

- `_full_scale`: the caller's full scale, or the integer dtype's maximum; refuses float images without one.
- `_filled`: the image as float64 with each non-finite pixel replaced by the mean of the finite ones.
- `_dilated`: the bad-pixel map dilated by the interpolation reach (uint8, read-only).
- `_truncated_support`: `prescreen`'s rule for a pair holding `ref_out` (robust only, unit T9-EDGE).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from kdic.status import Status


def _full_scale(images, full_scale) -> float:
    if full_scale is not None:
        fs = float(full_scale)
        if not (math.isfinite(fs) and fs > 0):
            raise ValueError(f"full_scale must be a positive number of grey levels, got {full_scale!r}")
        return fs
    dtypes = {np.asarray(a).dtype for a in images}
    if len(dtypes) == 1:
        dtype = dtypes.pop()
        if np.issubdtype(dtype, np.integer):
            return float(np.iinfo(dtype).max)
    raise ValueError("give full_scale (grey levels) for float images: the FLAT threshold is per bit depth (KR-012 (d))")


def _filled(image) -> tuple[np.ndarray, np.ndarray]:
    a = np.array(image, dtype=np.float64)
    bad = ~np.isfinite(a)
    if bad.all():
        raise ValueError("the image holds no finite pixel")
    if bad.any():
        a[bad] = float(np.mean(a[~bad]))
    return a, bad


def _dilated(bad: np.ndarray, reach: int) -> np.ndarray:
    if not bad.any():
        out = np.zeros(bad.shape, np.uint8)
    else:
        out = ndimage.binary_dilation(bad, structure=np.ones((2 * reach + 1,) * 2, bool)).astype(np.uint8)
    out.setflags(write=False)
    return out


def _truncated_support(geometry, xs, ys, shape, roi, out, inside, status) -> np.ndarray:
    """`prescreen`'s rule for a pair with `ref_out` (its docstring): `inside` (the subsets inside the image) less the
    centres outside `roi`; MASKED written into `status` where too few pixels are off `out`."""
    from kdic.core import pixel_mask           # noqa: PLC0415  (pixel_mask imports core/screen.py)
    from kdic.core.subset import kept_share   # noqa: PLC0415
    inside = np.array(inside, copy=True)
    idx = np.flatnonzero(inside)
    if roi is not None and idx.size:
        inside[idx] = np.asarray(roi, dtype=bool)[ys[idx].astype(np.int64), xs[idx].astype(np.int64)]
        idx = np.flatnonzero(inside)
    if idx.size:
        few = kept_share(geometry, xs[idx], ys[idx], shape, ~out) < pixel_mask.MIN_USABLE_SHARE
        status[idx[few]] = Status.MASKED
    return inside
