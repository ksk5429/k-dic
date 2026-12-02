"""The frames of the robust fields that hold a displacement and no strain, with the reason in words, and the lines a
command prints about the frames whose strain is not on the asked window (TRAIN8 fix unit FIX-STRAIN2; lead
decision D6; review FIX-STRAINR, W1 and W2).

Provenance: written by the FIX-STRAIN2 builder from the lead's decisions of 12 Nov 2026 ("a frame with fewer than 5
usable points, or with all its points on one line, has a displacement and no strain: say so in one printed line and
in fields.json (frame, reason); no change of the minimum"; "fields.json states the window actually used") and
D-166 ("give results (displacement fields or strain fields) even if raw data are bad or imperfect"); no oracle or
third-party code.

A strain plane needs `min_points` usable points (measured, not an OUTLIER) that do not all lie on one line, inside
one node's window. The robust fields try the asked window, then wider ones (`robust_fields.WIDEN_RULE`); a frame
that still has no strain at any node is named here, never left silent. The minimum itself is not changed.
"""
from __future__ import annotations

import numpy as np

from kdic.metrology import strain_robust as sr


def _reason(nodes: np.ndarray, n_measured: int, min_points: int, widest: int) -> str:
    n = int(nodes.shape[0])
    left = n_measured - n
    out = f" ({left} OUTLIER or excluded point(s) left out)" if left > 0 else ""
    if n < min_points:
        return f"{n} usable point(s){out}, fewer than the {min_points} a strain plane needs"
    if np.linalg.matrix_rank(np.column_stack([nodes, np.ones(n)])) < 3:
        return f"all {n} usable points{out} lie on one line, so no strain plane can be fitted"
    return (f"no node's window, up to {widest} x {widest} nodes, holds {min_points} usable points off one line "
            "without crossing a barrier")


def frames_without_strain(measured, weight, status, frame_index, *, min_points: int, widest: int) -> list[dict]:
    """[{"frame": image index, "reason": text}] for every frame with a measured point and no strain at any node.
    measured (F, P) bool; weight and status: the strain's (F, ny, nx) grids of fit weight and strain status."""
    gaps = []
    for k in range(np.shape(status)[0]):
        if not np.asarray(measured[k]).any() or (np.asarray(status[k]) == sr.STRAIN_OK).any():
            continue
        nodes = np.argwhere(np.asarray(weight[k]) > 0).astype(float)
        gaps.append({"frame": int(frame_index[k]),
                     "reason": _reason(nodes, int(np.count_nonzero(measured[k])), int(min_points), int(widest))})
    return gaps


def lines(strain: dict) -> list[str]:
    """The lines (without a command's prefix) about the frames of a computed strain document that were fitted on a
    wider window or hold no strain; [] when there are none."""
    if strain.get("state") != "computed":
        return []
    out = []
    widened = strain.get("widened") or ()
    if widened:
        out.append("strain of image(s) fitted on a wider window than asked, every value flagged STRAIN_INCOMPLETE: "
                   + "; ".join(f"image {w['frame']} on {w['window_points']} x {w['window_points']} nodes "
                               f"(VSG {w['vsg']['px']:g} px)" for w in widened))
    gaps = strain.get("no_strain") or ()
    if gaps:
        out.append("no strain on image(s) that hold a displacement: "
                   + "; ".join(f"image {g['frame']} ({g['reason']})" for g in gaps)
                   + "; the displacement of these images is in the folder")
    return out
