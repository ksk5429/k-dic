# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The ROI (data-model §3; FR-014; spike C7).

Image coordinates, 0-based, with integer values at pixel centres (KR-100). A rectangle is snapped to whole pixels;
a polygon keeps its vertices. The mask shown on screen is rasterised here from the vertices (pixel centres, even-odd
rule), never from pyqtgraph's `getArraySlice`. Where results can exist is the engine's answer
(`kdic.preview_points`): a subset counts only if all its pixels lie inside the image and the ROI.

Holes (RQ7a item 3): a rectangle or a polygon may leave polygons out. The engine of this build refuses hole masks
(`settings.masks`), so an ROI with holes goes to it as a mask ROI: the image `mask_of` rasterises, written as a file
(`views.roi_mask`), with `kdic.ROI.mask(sha256)` in the settings. A subset that touches a hole then has no full
support, and its point leaves the analysis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model import refusals as R


@dataclass(frozen=True)
class RoiShape:
    kind: str                                          # "rectangle" or "polygon"
    rect: tuple[int, int, int, int] | None = None      # x0, y0, width, height in px
    vertices: tuple[tuple[float, float], ...] = ()
    holes: tuple[tuple[tuple[float, float], ...], ...] = ()   # polygons left out of the region (RQ7a item 3)

    @classmethod
    def rectangle(cls, x0: float, y0: float, width: float, height: float, *,
                  shape: tuple[int, int] | None = None) -> RoiShape:
        """Snapped to whole pixels and clipped to the image (left and top at 0; right and bottom at `shape`, rows x
        columns, when given): the region analysed is the drawn region inside the image, never shifted (audit GA-5)."""
        w, h = int(round(width)), int(round(height))
        if w < 1 or h < 1:
            raise ValueError("a rectangle ROI needs a width and a height of at least 1 px")
        x, y = int(round(x0)), int(round(y0))
        x1, y1 = x + w, y + h
        if shape is not None:
            x1, y1 = min(x1, int(shape[1])), min(y1, int(shape[0]))
        x, y = max(0, x), max(0, y)
        if x1 - x < 1 or y1 - y < 1:
            raise ValueError("the rectangle lies outside the image")
        return cls("rectangle", rect=(x, y, x1 - x, y1 - y))

    @classmethod
    def polygon(cls, vertices) -> RoiShape:
        pts = tuple((float(x), float(y)) for x, y in vertices)
        if len(pts) < 3:
            raise ValueError("a polygon ROI needs at least three vertices")
        return cls("polygon", vertices=pts)

    def with_hole(self, vertices) -> RoiShape:
        """This region with one more polygon left out of it (a rectangle takes holes as a polygon does)."""
        hole = tuple((float(x), float(y)) for x, y in vertices)
        if len(hole) < 3:
            raise ValueError("a hole needs at least three vertices")
        return RoiShape(self.kind, self.rect, self.vertices, (*self.holes, hole))

    def without_holes(self) -> RoiShape:
        return RoiShape(self.kind, self.rect, self.vertices)

    def bounds(self) -> tuple[float, float, float, float]:
        """x and y of the outer shape's first and last pixel centres (a polygon: of its vertices)."""
        if self.kind == "rectangle":
            x0, y0, w, h = self.rect
            return float(x0), float(y0), float(x0 + w - 1), float(y0 + h - 1)
        xs, ys = [v[0] for v in self.vertices], [v[1] for v in self.vertices]
        return min(xs), min(ys), max(xs), max(ys)

    def to_kdic(self, engine):
        """The outer shape as `kdic.ROI` (a region with holes runs as a mask ROI instead: `views.roi_mask`)."""
        if self.kind == "rectangle":
            return engine.ROI.rectangle(*self.rect)
        return engine.ROI.polygon(self.vertices)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "rect": list(self.rect) if self.rect else None,
                "vertices": [list(v) for v in self.vertices], "holes": [[list(v) for v in h] for h in self.holes]}

    @classmethod
    def from_dict(cls, d: dict) -> RoiShape:
        roi = cls.rectangle(*d["rect"]) if d["kind"] == "rectangle" else cls.polygon(d["vertices"])
        for hole in d.get("holes") or ():
            roi = roi.with_hole(hole)
        return roi

    def describe(self) -> str:
        holes = f", {len(self.holes)} hole(s)" if self.holes else ""
        if self.kind == "rectangle":
            x0, y0, w, h = self.rect
            return f"rectangle x {x0}-{x0 + w - 1}, y {y0}-{y0 + h - 1} ({w} x {h} px){holes}"
        return f"polygon with {len(self.vertices)} vertices{holes}"


def mask_of(roi: RoiShape, shape: tuple[int, int]) -> np.ndarray:
    """Pixels whose centre lies inside the ROI and in none of its holes (rows = y, columns = x): the overlay on
    screen, and the mask image of an ROI with holes."""
    h, w = shape
    if roi.kind == "rectangle":
        x0, y0, rw, rh = roi.rect
        inside = np.zeros((h, w), bool)
        inside[y0:y0 + rh, x0:x0 + rw] = True
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        inside = _even_odd(roi.vertices, xx, yy)
    for hole in roi.holes:                  # each hole inside its own bounding box only
        xs, ys = [v[0] for v in hole], [v[1] for v in hole]
        x0, x1 = max(int(np.floor(min(xs))), 0), min(int(np.ceil(max(xs))) + 1, w)
        y0, y1 = max(int(np.floor(min(ys))), 0), min(int(np.ceil(max(ys))) + 1, h)
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            inside[y0:y1, x0:x1] &= ~_even_odd(hole, xx, yy)
    return inside


def _even_odd(vertices, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    inside = np.zeros(xx.shape, bool)
    vx = [v[0] for v in vertices]
    vy = [v[1] for v in vertices]
    j = len(vx) - 1
    for i in range(len(vx)):
        if vy[i] != vy[j]:
            crosses = (vy[i] > yy) != (vy[j] > yy)
            x_at = (vx[j] - vx[i]) * (yy - vy[i]) / (vy[j] - vy[i]) + vx[i]
            inside ^= crosses & (xx < x_at)
        j = i
    return inside


@dataclass(frozen=True)
class Preview:
    xs: np.ndarray
    ys: np.ndarray
    n_points: int
    largest_subset: int | None
    refusal: R.ShownRefusal | None


def preview(engine, shape: tuple[int, int], settings, roi_mask_image=None) -> Preview:
    """Where results can exist for these settings (the engine's `preview_points`); `roi_mask_image`: the mask of a
    mask ROI (an ROI with holes), as a bool array."""
    mask = {} if roi_mask_image is None else {"roi_mask_image": roi_mask_image}
    try:
        p = engine.preview_points(tuple(shape), settings, **mask)
    except EngineUnavailable as exc:
        empty = np.zeros(0)
        return Preview(empty, empty, 0, None, R.unavailable(exc))
    refusal = R.from_engine(p.refusal) if p.refusal is not None else None
    return Preview(np.asarray(p.xs), np.asarray(p.ys), int(p.n_points), p.largest_subset, refusal)
