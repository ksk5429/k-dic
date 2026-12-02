# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 3's known-width scale helper (RQ7a item 1; FR-015, D-166c, D-166d): the image scale from something of known
size in the picture, such as the specimen's own width (a 20 mm plate, a 6 mm neck).

The member clicks the two edges on the reference image (Ctrl + wheel zooms, a drag moves; a plain wheel scrolls the
step as everywhere else) or types the width in px, types the same width in mm, and optionally how well each is known.
Scale = width in px / width in mm, with the source "two marked points a known distance apart" and the words "known
width W mm over P px" kept beside it (`ScaleInput.from_width`). The helper only measures a distance between two
clicked points: it finds no edge by itself, and a nominal (drawing) width is the member's statement, which the words
record.
"""
from __future__ import annotations

import math
from typing import Callable

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QGroupBox, QLineEdit, QPushButton

from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.display import display_levels
from kdic_gui.screens.analyse.model.scale import ScaleInput, ScaleRefused
from kdic_gui.screens.analyse.views.common import note

RULE = "a known-width scale needs the width as it appears in the image (px) and the same width in mm"
START = "Click the two edges of the known width on the image (Ctrl + wheel: zoom, drag: move), or type the width in px."


class _Plot(pg.PlotWidget):
    """The helper's image: it zooms on Ctrl + wheel only, so that a plain wheel over it still scrolls step 3."""

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
        else:
            event.ignore()


def _number(text: str) -> float | None:
    text = text.strip().replace(",", ".")
    return float(text) if text else None


class KnownWidthPanel(QGroupBox):
    def __init__(self, screen, accept: Callable[[ScaleInput], None], refusals) -> None:
        super().__init__("Or: scale from a known width (for example the specimen's width)")
        self.screen, self._accept, self._refusals = screen, accept, refusals
        self._points: list[tuple[float, float]] = []
        self._clicked = ""                  # the width the two clicks gave, as written into the px box
        form = QFormLayout(self)
        self.plot = _Plot()
        self.plot.setObjectName("width_plot")
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setFixedHeight(300)       # the width boxes stay in view below it
        self.image = pg.ImageItem(axisOrder="row-major")
        self.line = pg.PlotDataItem(pen=pg.mkPen("y", width=2), symbol="+", symbolSize=14, symbolPen=pg.mkPen("y"))
        for item in (self.image, self.line):
            self.plot.addItem(item)
        self.plot.scene().sigMouseClicked.connect(self._mouse)
        form.addRow(self.plot)
        self.status = note(START, "width_status")
        form.addRow(self.status)
        self.width_px, self.width_mm, self.u_mm, self.u_px = QLineEdit(), QLineEdit(), QLineEdit(), QLineEdit()
        self.width_px.setPlaceholderText("from the two clicks, or typed")
        self.width_mm.setPlaceholderText("for example 20")
        for box in (self.u_mm, self.u_px):
            box.setPlaceholderText("not known")
        form.addRow("Width on the image [px]", self.width_px)
        form.addRow("Known width [mm]", self.width_mm)
        form.addRow("Standard uncertainty of the known width [mm]", self.u_mm)
        form.addRow("Standard uncertainty of the width on the image [px]", self.u_px)
        button = QPushButton("Apply known-width scale")
        button.setObjectName("apply_width_scale")
        button.clicked.connect(lambda: self.apply(self.width_px.text(), self.width_mm.text(), self.u_mm.text(),
                                                  self.u_px.text()))
        form.addRow(button)
        screen.series_changed.connect(self._show_reference)

    # ---------------------------------------------------------------- the image and the two clicks
    def _show_reference(self) -> None:
        s = self.screen.session.series
        if s is None:
            return
        arr = s.frame_array(s.reference)
        shown = self.screen.roi_view.image          # step 2 drew this reference just before: its levels are reused
        same = shown.image is not None and shown.image.shape == arr.shape and shown.levels is not None
        self.image.setImage(arr, levels=tuple(shown.levels) if same else display_levels(arr))
        self._points, self._clicked = [], ""
        self.line.setData([], [])
        self.status.setText(START)

    def image_shown(self) -> bool:
        return self.image.image is not None

    def _mouse(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = self.plot.getViewBox().mapSceneToView(event.scenePos())
        self.click(float(pos.x()), float(pos.y()))

    def click(self, x: float, y: float) -> None:
        """One click on the image (image coordinates, px): the first or the second edge point; a third starts again."""
        if len(self._points) == 2:
            self._points = []
        self._points.append((float(x), float(y)))
        self.line.setData([p[0] for p in self._points], [p[1] for p in self._points])
        if len(self._points) == 1:
            self._clicked = ""
            self.width_px.setText("")
            self.status.setText(f"The first edge point is ({x:g}, {y:g}) px: now click the second edge point.")
            return
        (x1, y1), (x2, y2) = self._points
        self._clicked = f"{math.hypot(x2 - x1, y2 - y1):g}"
        self.width_px.setText(self._clicked)
        self.status.setText(f"Width {self._clicked} px between ({x1:g}, {y1:g}) and ({x2:g}, {y2:g}) px. Type the "
                            "same width in mm and press Apply.")

    # ---------------------------------------------------------------- apply
    def _refuse(self, cause: str, fix: str) -> bool:
        self._refusals.show_refusals([R.own(RULE, cause, fix, "Apply again.", "scale")])
        return False

    def apply(self, width_px: str, width_mm: str, u_mm: str = "", u_px: str = "") -> bool:
        if self.screen.refuse_if_busy(self._refusals, "A new scale"):
            return False
        values = []
        for name, text, needed in (("Width on the image [px]", width_px, True), ("Known width [mm]", width_mm, True),
                                   ("Standard uncertainty of the known width [mm]", u_mm, False),
                                   ("Standard uncertainty of the width on the image [px]", u_px, False)):
            try:
                value = _number(text)
            except ValueError:
                return self._refuse(f"{name} {text!r} is not a number.", "Type a number such as 360.5.")
            if value is None and needed:
                return self._refuse(f"{name} is empty.", "Click the two edges on the image or type the width in px, "
                                    "and type the known width in mm.")
            values.append(value)
        points = tuple(self._points) if len(self._points) == 2 and width_px.strip() == self._clicked else None
        try:
            scale = ScaleInput.from_width(values[0], values[1], u_width_mm=values[2], u_width_px=values[3],
                                          points=points)
            scale.to_kdic(self.screen.engine)
        except ScaleRefused as exc:
            self._refusals.show_refusals([exc.refusal])
            return False
        except ValueError as exc:
            return self._refuse(f"{exc}.", "Give a width greater than zero in px and in mm (an uncertainty of zero "
                                "or more).")
        self._accept(scale)
        return True
