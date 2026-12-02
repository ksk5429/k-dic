# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The line cut (T099; FR-022, deferrable item 3): the result's own values at the points a drawn line crosses,
against the distance along it; a failed point is a gap in the curve, never a value. Distance and values are in the
results view's units (LR1.0 P4). Until a cut is drawn the empty plot says how to draw one (lead ruling 114 (c), the
line-cut hint)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from kdic_gui.screens.analyse.model.fields import line_cut
from kdic_gui.screens.analyse.model.units import Units

HINT = "Shift-click two points on the field: the line cut between them is drawn here."


class LineCutPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(120)
        self.plot.setLabel("bottom", "distance along the line [px]")
        self.curve = self.plot.plot([], [], pen=pg.mkPen("c", width=2), symbol="o", symbolSize=5, connect="finite")
        self.hint = pg.TextItem(HINT, color="#888888", anchor=(0.5, 0.5))
        self.hint.setPos(0.5, 0.5)
        self.plot.addItem(self.hint)
        layout.addWidget(self.plot)

    def hint_shown(self) -> bool:
        return self.hint.isVisible()

    def clear(self) -> None:
        """No cut drawn (a new run's results): the empty plot and its hint again (lead ruling 133 (a)(3))."""
        self.curve.setData([], [])
        self.plot.setLabel("left", None)        # no quantity: the label hidden, as before any cut
        self.plot.setLabel("bottom", "distance along the line [px]")
        self.hint.setVisible(True)
        view = self.plot.getPlotItem().getViewBox()
        view.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)     # the hint centred, as in the empty plot
        view.enableAutoRange()                                      # the next cut fits its own points

    def show_cut(self, fields, key: str, k: int, p0, p1, units: Units = Units()) -> str:
        cut = line_cut(fields, key, k, p0, p1, units=units)
        title = fields.title(key, units)
        self.plot.setLabel("left", title)
        self.plot.setLabel("bottom", f"distance along the line [{cut.distance_unit}]")
        self.curve.setData(cut.distance, cut.values)
        self.hint.setVisible(False)
        gaps = int(np.isnan(cut.values).sum())
        return (f"Line cut of {title} from ({p0[0]:g}, {p0[1]:g}) to ({p1[0]:g}, {p1[1]:g}) px: {len(cut.index)} "
                f"points, {gaps} gap(s) at failed points (no value there); distance in {cut.distance_unit}.")
