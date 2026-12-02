# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The exposure check's region in the window (ACQ-GUI a; X2-GLARE): the specimen's box [x, y, width, height] in
analysis pixels that `kdic_acquire.exposure` judges in place of the whole frame.

The Acquire tab takes the Analyse tab's region of interest when one is set (a rectangle as drawn; a polygon by the
box around its corners), else the box typed on the plan step; without either the whole frame is judged and the
sentence says so. Qt-free; the Analyse tab is read through a callable that the window hands in, so this package
never imports the Analyse screen."""
from __future__ import annotations

import math
import re
from typing import Any

from kdic_gui.acquire.texts import refuse

ANALYSE_SCREEN = "screen_analyse"  # the Analyse tab's widget name (screens.analyse.views.workspace)
FROM_ANALYSE = "the Analyse tab's region of interest"
FROM_BOX = "the box typed on this step"
WHOLE_FRAME = ("the whole frame (no region given: background and grips count). Draw a region of interest on the "
               "Analyse tab, or type a box here")
BOX_FIX = ("Type the box as four whole numbers x, y, width, height in pixels, for example 100, 200, 300, 200; or leave "
           "it empty.")


def roi_box(roi: Any) -> tuple[int, int, int, int] | None:
    """The Analyse tab's ROI (`screens.analyse.model.roi.RoiShape`, or None) as the exposure check's box."""
    if roi is None:
        return None
    if getattr(roi, "kind", None) == "rectangle" and getattr(roi, "rect", None):
        x, y, w, h = (int(v) for v in roi.rect)
        return (x, y, w, h) if w >= 1 and h >= 1 else None
    vertices = tuple(getattr(roi, "vertices", ()) or ())
    if len(vertices) < 3:
        return None
    xs, ys = [float(v[0]) for v in vertices], [float(v[1]) for v in vertices]
    x0, y0 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    x1, y1 = math.ceil(max(xs)), math.ceil(max(ys))
    return (x0, y0, x1 - x0, y1 - y0) if x1 - x0 >= 1 and y1 - y0 >= 1 else None


def parse_box(text: str) -> tuple[int, int, int, int] | None:
    """The typed box 'x, y, width, height' (whole pixels; x, y from 0, width and height from 1); None when empty."""
    raw = text.strip()
    if not raw:
        return None
    parts = [p.strip() for p in re.split(r"[,\s]+", raw) if p.strip()]
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        raise refuse("R-FORM", f"the exposure check region entry '{text}' cannot be read", fix=BOX_FIX,
                     field="exposure check region")
    x, y, w, h = (int(p) for p in parts)
    if w < 1 or h < 1:
        raise refuse("R-FORM", f"the exposure check region entry '{text}' has a width or height of 0", fix=BOX_FIX,
                     field="exposure check region")
    return x, y, w, h


def choose(analyse: tuple[int, int, int, int] | None, box_text: str) -> tuple[tuple[int, int, int, int] | None, str]:
    """The region judged and where it comes from: the Analyse tab's ROI, else the typed box, else none."""
    box = parse_box(box_text)
    if analyse is not None:
        return analyse, FROM_ANALYSE + (" (the box typed here is not used while the Analyse tab has one)"
                                         if box is not None else "")
    return (box, FROM_BOX) if box is not None else (None, WHOLE_FRAME)


def words(region: tuple[int, int, int, int] | None, source: str) -> str:
    """The plan step's line: which region the exposure check of each image judges."""
    if region is None:
        return f"Exposure check region: {source}."
    x, y, w, h = region
    return f"Exposure check region: x {x}, y {y}, {w} x {h} px, {source}."
