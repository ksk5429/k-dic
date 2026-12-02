# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Display levels of an image view from the image's own data (lead ruling 61 (b)): the grey scale runs from the
0.5th to the 99.5th percentile of the image's finite values, so a 14-bit ARW whose data lie below a third of its full
scale is seen, not black. Only the drawing changes: the image's values are never touched (FR-007)."""
from __future__ import annotations

import numpy as np

PERCENTILES = (0.5, 99.5)


def display_levels(arr) -> tuple[float, float]:
    """(low, high) of the grey scale: the percentiles of the finite values, widened to their range when they meet,
    and to one grey level above a flat image."""
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0, 1.0
    lo, hi = (float(v) for v in np.percentile(a, PERCENTILES))
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max())
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def levels_text(levels: tuple[float, float]) -> str:
    lo, hi = levels
    return (f"Display levels from this image's data: {lo:.0f} to {hi:.0f} (its 0.5th to 99.5th percentile); the "
            "analysis reads the native values, unchanged.")
