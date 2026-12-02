"""The smooth fill of clipped pixels before the B-spline prefilter (D-166e, unit RQ2).

Provenance: `fill_clipped` was moved here unchanged from `core/pixel_mask.py` by unit RQ-MERGE2 (KR-155:
pixel_mask.py had grown to 406 lines); written by the RQ2 builder from D-166e (author, 2026-11-11; specification
level); no third-party code. `core/pixel_mask.py` imports it back, so `pixel_mask.fill_clipped` is this function
(caller: `core.pair_prep.prepare_pair`).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def fill_clipped(image: np.ndarray, clip: np.ndarray | None, sigma: float = 2.0) -> np.ndarray:
    """`image` (float64) with the pixels of `clip` replaced by the normalised Gaussian average of the unclipped pixels
    around them (sigma px, doubled until every clipped pixel has unclipped neighbours with weight > 1e-3; the mean of
    the unclipped pixels when none is left), so the clipping step does not ring through the B-spline prefilter into the
    kept pixels (D-166e; `core.pair_prep.prepare_pair`). The same array when `clip` is None or empty."""
    if clip is None or not np.any(clip):
        return image
    clip = np.asarray(clip, dtype=bool)
    out = np.array(image, dtype=np.float64)
    keep = (~clip).astype(np.float64)
    known = np.where(clip, 0.0, out)
    todo = clip.copy()
    while todo.any():
        if not keep.any() or sigma > 4.0 * max(out.shape):
            out[todo] = float(out[~clip].mean()) if keep.any() else 0.0
            break
        w = ndimage.gaussian_filter(keep, sigma, mode="mirror")
        v = ndimage.gaussian_filter(known, sigma, mode="mirror")
        good = todo & (w > 1e-3)
        out[good] = v[good] / w[good]
        todo &= ~good
        sigma *= 2.0
    return out
