# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 2, the region of interest (T065; FR-014; spike C7): a rectangle or a polygon on the reference image, the
points where results can exist for the chosen subset and step (the engine's preview), and the too-small refusal.
"Add hole" (RQ7a item 3) leaves a polygon out of either shape: it is drawn round, in the middle of the ROI (the whole
image first, when there is no ROI yet), and a subset that touches it is not used (`model.roi`, `views.roi_mask`).

The ROI is read from the pyqtgraph item's position, size and vertices, never from `getArraySlice`; the mask overlay
is rasterised by the model from those vertices. The image keeps its native values; it is drawn with display levels
from its own data (lead ruling 61 (b)), and the point markers scale with the image, so they never hide it.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from kdic_gui.screens.analyse.model import glare
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.display import display_levels, levels_text
from kdic_gui.screens.analyse.model.roi import RoiShape, mask_of, preview
from kdic_gui.screens.analyse.model.scale import ScaleRefused
from kdic_gui.screens.analyse.model.settings_form import SettingsRefused
from kdic_gui.screens.analyse.views.common import RefusalBox, note


class RoiView(QWidget):
    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        self._item = None
        self._count = 0
        self._bright = None                 # the reference image's bright pixels (model.glare), for the ROI's share
        layout = QVBoxLayout(self)
        buttons = QHBoxLayout()
        rect_btn, poly_btn, prev_btn = QPushButton("Rectangle"), QPushButton("Polygon"), QPushButton("Show points")
        hole_btn = self.hole_button = QPushButton("Add hole")
        hole_btn.setObjectName("add_hole")
        rect_btn.clicked.connect(self._default_rectangle)
        poly_btn.clicked.connect(self._default_polygon)
        hole_btn.clicked.connect(self._default_hole)
        prev_btn.clicked.connect(self.update_preview)
        self._holes: list = []
        for b in (rect_btn, poly_btn, hole_btn, prev_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        layout.addWidget(note("Drag the shape or its handles; a polygon's corners move one by one. A subset is used "
                              "only if all its pixels lie inside the image and the ROI. A hole (red) is left out of "
                              "the ROI: a point whose subset touches it is not used; drag its corners like the ROI's."))
        self.status = note("No ROI yet: the whole image is used.", "roi_status")
        layout.addWidget(self.status)
        self.refusals = RefusalBox("roi_refusals")
        layout.addWidget(self.refusals)
        self.levels_text = note("", "roi_levels")
        layout.addWidget(self.levels_text)
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.overlay = pg.ImageItem(axisOrder="row-major")
        # markers in image pixels, a third of the step across: they cover under a tenth of the image (ruling 61 (b))
        self.points = pg.ScatterPlotItem(size=1, pxMode=False, brush=pg.mkBrush(0, 200, 255, 150), pen=None)
        for item in (self.image, self.overlay, self.points):
            self.plot.addItem(item)
        layout.addWidget(self.plot, 1)
        screen.series_changed.connect(self._show_reference)
        screen.settings_changed.connect(self.update_preview)

    # ---------------------------------------------------------------- image
    def _show_reference(self) -> None:
        s = self.screen.session.series
        if s is None:
            return
        arr = s.frame_array(s.reference)
        self._bright = glare.bright_map(s.info.series.images[s.reference], s.reference_frame())
        levels = display_levels(arr)
        self.image.setImage(arr, levels=levels)
        self.levels_text.setText(levels_text(levels))
        self.update_preview()

    # ---------------------------------------------------------------- shapes
    def _shape(self) -> tuple[int, int] | None:
        s = self.screen.session.series
        return s.shape if s is not None else None

    def _default_rectangle(self) -> None:
        h, w = self._shape() or (100, 100)
        self.set_rectangle(w // 8, h // 8, 3 * w // 4, 3 * h // 4)

    def _default_polygon(self) -> None:
        h, w = self._shape() or (100, 100)
        self.set_polygon([(w * 0.2, h * 0.2), (w * 0.8, h * 0.2), (w * 0.8, h * 0.8), (w * 0.2, h * 0.8)])

    def _default_hole(self) -> None:
        """A round hole (12 corners) in the middle of the ROI, an eighth of its smaller side in radius; with no ROI
        yet, the whole image becomes the ROI first."""
        if self.screen.session.roi is None:
            h, w = self._shape() or (100, 100)
            self.set_rectangle(0, 0, w, h)
        x0, y0, x1, y1 = self.screen.session.roi.bounds()
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(min(x1 - x0, y1 - y0) / 8, 2.0)
        self.add_hole([(cx + r * math.cos(k * math.pi / 6), cy + r * math.sin(k * math.pi / 6)) for k in range(12)])

    def _replace_item(self, item) -> None:
        for hole in self._holes:
            self.plot.removeItem(hole)
        self._holes = []
        if self._item is not None:
            self.plot.removeItem(self._item)
        self._item = item
        self.plot.addItem(item)
        item.sigRegionChangeFinished.connect(self._item_moved)

    def set_rectangle(self, x0, y0, width, height) -> None:
        self._replace_item(pg.RectROI((x0, y0), (width, height), pen=pg.mkPen("y", width=2)))
        self._set_roi(RoiShape.rectangle(x0, y0, width, height))

    def set_polygon(self, vertices) -> None:
        self._replace_item(pg.PolyLineROI([list(v) for v in vertices], closed=True, pen=pg.mkPen("y", width=2)))
        self._set_roi(RoiShape.polygon(vertices))

    def restore(self, section: dict) -> None:
        """A project's saved ROI drawn again (LR1.0 P7); ValueError for a section that is not an ROI."""
        roi = RoiShape.from_dict(section)
        if roi.kind == "rectangle":
            self.set_rectangle(*roi.rect)
        else:
            self.set_polygon(roi.vertices)
        for hole in roi.holes:
            self.add_hole(hole)

    def clear(self) -> None:
        """No ROI, the whole image (a project saved without one; Open project...); nothing is written."""
        for item in [*self._holes, self._item]:
            if item is not None:
                self.plot.removeItem(item)
        self._holes, self._item = [], None
        self.screen.session.roi = None
        self.overlay.clear()
        self.status.setText("No ROI yet: the whole image is used.")
        self.update_preview()

    def add_hole(self, vertices) -> bool:
        """A polygon left out of the ROI, rectangle or polygon (RQ7a item 3); refused in words without an ROI or
        with fewer than three corners."""
        roi = self.screen.session.roi
        try:
            if roi is None:
                raise ValueError("there is no ROI yet to leave a hole out of")
            new = roi.with_hole(vertices)
        except ValueError as exc:
            self.refusals.show_refusals([R.own("a hole is a polygon of at least three corners left out of the ROI",
                                               f"{exc}.", "Draw the region with Rectangle or Polygon, or press Add "
                                               "hole (it starts from the whole image).", "Add the hole again.", "ROI")])
            return False
        item = pg.PolyLineROI([list(v) for v in vertices], closed=True, pen=pg.mkPen("r", width=2))
        self._holes.append(item)
        self.plot.addItem(item)
        item.sigRegionChangeFinished.connect(lambda _item: self._item_moved(self._item))
        self._set_roi(new)
        return True

    @staticmethod
    def _vertices(item) -> list[tuple[float, float]]:
        pos = item.pos()
        return [(pos.x() + h.pos().x(), pos.y() + h.pos().y()) for h in item.getHandles()]

    def _item_moved(self, item) -> None:
        if isinstance(item, pg.PolyLineROI):
            new = RoiShape.polygon(self._vertices(item))
        else:
            pos, size = item.pos(), item.size()
            try:                                         # clipped to the image (audit GA-5)
                new = RoiShape.rectangle(pos.x(), pos.y(), size.x(), size.y(), shape=self._shape())
            except ValueError as exc:
                self.refusals.show_refusals([R.own("the ROI is the region inside the image that the shape covers",
                                                   f"{exc}.", "Drag the rectangle back over the image.",
                                                   "The ROI in use stays as it was.", "ROI")])
                return
        for hole in self._holes:                         # read from the items (C7), never from getArraySlice
            new = new.with_hole(self._vertices(hole))
        self._set_roi(new)

    def _set_roi(self, roi: RoiShape) -> None:
        self.screen.session.roi = roi
        self.screen.projects.write_roi()             # the project's ROI section, with the images open (P7 W1b)
        self.update_preview()

    def mask_pixels(self) -> int:
        roi, shape = self.screen.session.roi, self._shape()
        return int(mask_of(roi, shape).sum()) if roi is not None and shape else 0

    # ---------------------------------------------------------------- preview
    def preview_count(self) -> int:
        return self._count

    def update_preview(self) -> None:
        shape = self._shape()
        if shape is None:
            return
        roi = self.screen.session.roi
        mask = self.screen.roi_mask()                    # an ROI with holes: its mask image, made once
        if roi is not None:
            m = mask_of(roi, shape) if mask is None else mask.array
            rgba = np.zeros((*shape, 4), np.uint8)
            rgba[~m] = (0, 0, 0, 110)
            self.overlay.setImage(rgba, levels=(0, 255))   # its own alpha; auto levels drew 110 as opaque
        try:
            settings = self.screen.current_settings()
        except (SettingsRefused, ScaleRefused) as exc:
            self.refusals.show_refusals(getattr(exc, "refusals", None) or [exc.refusal])
            return
        p = preview(self.screen.engine, shape, settings, None if mask is None else mask.array)
        self._count = p.n_points
        self.points.setData(p.xs, p.ys, size=float(settings.points.spacing) / 3.0)
        where = roi.describe() if roi is not None else "the whole image"
        bright = glare.roi_text(glare.roi_share(self._bright, m if roi is not None else None))
        self.status.setText(f"ROI: {where}. {p.n_points} points where results can exist (subset "
                            f"{settings.subset.size} px, step {settings.points.spacing} px)."
                            + (f" {bright}" if bright else ""))
        self.refusals.show_refusals([p.refusal] if p.refusal is not None else [])
