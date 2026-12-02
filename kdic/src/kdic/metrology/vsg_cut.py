"""The VSG study's line cut: samples every 1 px along a polyline, bilinear in the strain lattice (KR-204 step 4; plan
S8 track B, B8).

Provenance: written by the S8 track B builder in vsg_study.py from KR-204 (the cut, its mask trimming and its
refusal, KR-204 (c), Caution 5.4); moved here unchanged by lane VSG-CONTRACT, which adds the cut's start on the line
(`cut_samples`, start_px, lead ruling 105 (g) G-3) and keeps vsg_study.py within KR-155's 400 lines. No oracle or
third-party code. `kdic.metrology.vsg_study` re-exports `cut_profile` and `cut_samples`.
"""
from __future__ import annotations

import numpy as np


def _samples(vertices):
    pts = np.asarray(vertices, dtype=float)
    out, dist, start = [pts[:1]], [np.zeros(1)], 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        length = float(np.hypot(*(b - a)))
        t = np.arange(1.0, np.floor(length) + 1.0) / length if length > 0 else np.zeros(0)
        out.append(a + t[:, None] * (b - a))
        dist.append(start + t * length)
        start += length
    return np.concatenate(out), np.concatenate(dist)


def cut_profile(vertices, values, node_ok, node_blocked, x0, y0, step):
    """(distance, x, y, value) of `cut_samples`, without the start."""
    return cut_samples(vertices, values, node_ok, node_blocked, x0, y0, step)[:4]


def cut_samples(vertices, values, node_ok, node_blocked, x0, y0, step):
    """(distance, x, y, value, start) every 1 px along the polyline; a value is bilinear in the lattice nodes with
    nonzero weight (NaN if one is NaN). A sample touching a node without a point (a mask) or a blocked point
    (DISCONTINUITY, MASKED) is a mask sample: masks at the ends are trimmed, one between kept samples refuses the cut.
    distance starts at 0 at the first kept sample; start is that sample's arc length from the polyline's first vertex
    (start_px, lead ruling 105 (g) G-3), so start + distance is the distance along the line."""
    xy, dist = _samples(vertices)
    fx, fy = (xy[:, 0] - x0) / step, (xy[:, 1] - y0) / step
    ny, nx = node_ok.shape
    vals, masked = np.full(len(xy), np.nan), np.zeros(len(xy), bool)
    for k, (gx, gy) in enumerate(zip(fx, fy)):
        i0, j0 = int(np.floor(gy)), int(np.floor(gx))
        ty, tx = gy - i0, gx - j0
        acc = 0.0
        for i, wy in ((i0, 1 - ty), (i0 + 1, ty)):
            for j, wx in ((j0, 1 - tx), (j0 + 1, tx)):
                if wy * wx == 0:
                    continue
                if not (0 <= i < ny and 0 <= j < nx) or not node_ok[i, j] or node_blocked[i, j]:
                    masked[k] = True
                    continue
                acc += wy * wx * values[i, j]
        vals[k] = np.nan if masked[k] else acc
    keep = np.flatnonzero(~masked)
    if keep.size == 0:
        raise ValueError("the line cut lies on no strain point (KR-204 step 4); fix: draw it across the ROI")
    lo, hi = keep[0], keep[-1]
    if masked[lo:hi + 1].any():
        raise ValueError("the line cut crosses a mask or DISCONTINUITY points (KR-204 (c); Caution 5.4); fix: draw "
                         "the cut on one side of the crack or hole, ending at its edge")
    s = slice(lo, hi + 1)
    return dist[s] - dist[lo], xy[s, 0], xy[s, 1], vals[s], float(dist[lo])
