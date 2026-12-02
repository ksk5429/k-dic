"""Connected clusters of a mask (X2-GLARE): how the clipped cells of an image hang together, as scattered spots
or as patches. Cells touch along an edge (4-connectivity). numpy only (kdic_acquire imports no scipy).

Method: each row's runs of True cells are the nodes; a run joins every run of the next row it overlaps. The joined
runs are merged by passing the smallest label along the joins and shortening the label chains until nothing
changes. Every pass lowers a label or ends, so it always ends; a cluster ends with the label of its first run.
"""
from __future__ import annotations

import numpy as np

PATCH_MIN_CELLS = 50  # [prop] a cluster of this many cells or more is a patch, a smaller one a spot (R8-DATA's cut)


def sizes(mask) -> np.ndarray:
    """The size in cells of every cluster of True cells, largest first (an empty array for an empty mask)."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"a mask is two-dimensional, got {m.shape}")
    rows, width = m.shape
    edge = np.zeros((rows, width + 2), dtype=np.int8)
    edge[:, 1:-1] = m
    step = np.diff(edge, axis=1)
    row, start = np.nonzero(step == 1)
    end = np.nonzero(step == -1)[1]  # one past the run's last cell; the same row-major order as the starts
    n = start.size
    if not n:
        return np.zeros(0, dtype=np.int64)
    span = width + 1
    key_start, key_end = row * span + start, row * span + end
    below = (row + 1) * span
    first = np.searchsorted(key_end, below + start, side="right")  # next row's runs that end after this start
    stop = np.searchsorted(key_start, below + end, side="left")    # and start before this end
    count = np.maximum(stop - first, 0)
    a = np.repeat(np.arange(n), count)
    b = np.repeat(first, count) + (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count))
    label = _merge(n, a, b)
    total = np.bincount(label, weights=end - start, minlength=n)
    return np.sort(total[total > 0].astype(np.int64))[::-1]


def _merge(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    label = np.arange(n)
    while True:
        la, lb = label[a], label[b]
        low = np.minimum(la, lb)
        new = label.copy()
        for target in (a, b, la, lb):
            np.minimum.at(new, target, low)
        while True:
            shorter = new[new]
            if np.array_equal(shorter, new):
                break
            new = shorter
        if np.array_equal(new, label):
            return label
        label = new


def describe(mask, patch_min: int = PATCH_MIN_CELLS) -> dict:
    """The clusters of a mask in numbers: how many, the largest, and the share of the True cells that lie in
    patches (clusters of ``patch_min`` cells or more); ``kind`` is "none", "patches", "scattered spots" or "spots
    and patches" (patches hold between a quarter and three quarters of the cells)."""
    s = sizes(mask)
    cells = int(s.sum())
    if not cells:
        return {"n": 0, "cells": 0, "largest_cells": 0, "n_patches": 0, "share_in_patches": 0.0,
                "patch_min_cells": patch_min, "kind": "none"}
    in_patches = float(s[s >= patch_min].sum() / cells)
    kind = "patches" if in_patches >= 0.75 else "scattered spots" if in_patches <= 0.25 else "spots and patches"
    return {"n": int(s.size), "cells": cells, "largest_cells": int(s[0]), "n_patches": int((s >= patch_min).sum()),
            "share_in_patches": in_patches, "patch_min_cells": patch_min, "kind": kind}
