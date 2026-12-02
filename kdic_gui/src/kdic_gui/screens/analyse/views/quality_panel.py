# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 5's quality panel (RQ7b; D-166, D-167: a doubtful point is kept with a flag, and nothing doubtful is shown
as good). It holds the run's one-line verdict, the choice of how the flagged points are marked on the map (ringed,
in one colour, or not marked) and for which flag, the shown image's kept, flagged and lost points in words, and a
chart of every image's points: kept without a flag, kept with a flag, lost, stacked in that order from the bottom.
The numbers are the engine's (`model.quality`); marking a point changes no value.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QVBoxLayout, QWidget

from kdic_gui.screens.analyse.model.quality import ANY, NO_FLAGS, Quality, flag_label, verdict
from kdic_gui.screens.analyse.views.common import note

RINGED, ONE_COLOUR, NOT_MARKED = "ringed", "in one colour (magenta)", "not marked"
STYLES = (RINGED, ONE_COLOUR, NOT_MARKED)
KEPT_COLOUR, FLAGGED_COLOUR, LOST_COLOUR = "#0072B2", "#E69F00", "#999999"
CHART_CAPTION = ("Points of each image, from the bottom of its bar: kept without a warning mark (blue), kept with a "
                 "warning mark (orange), lost (grey). The line marks the image shown.")
NO_RUN = "Verdict: no run is shown yet."
MAX_TICKS = 12          # image numbers named along the chart at most (whole images only)


class QualityPanel(QWidget):
    changed = Signal()                      # the marking style or the flag changed: the map is drawn again

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.quality: Quality | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.verdict = note(NO_RUN, "results_verdict")
        self.verdict.setStyleSheet("font-weight:bold;")
        layout.addWidget(self.verdict)
        row = QHBoxLayout()
        self.style_box, self.flag_box = QComboBox(), QComboBox()
        self.style_box.setObjectName("quality_style_box")
        self.flag_box.setObjectName("quality_flag_box")
        self.style_box.addItems(STYLES)
        self.flag_box.addItem(ANY, None)
        for box in (self.style_box, self.flag_box):
            box.activated.connect(lambda _i: self.changed.emit())
        self.text = note("", "quality_text")
        for w in (note("Points with a warning mark (kept, but doubtful) are:"), self.style_box, note("Flag:"),
                  self.flag_box):
            row.addWidget(w)
        row.addWidget(self.text, 1)
        layout.addLayout(row)
        self.chart = pg.PlotWidget()
        self.chart.setObjectName("quality_chart")
        self.chart.setFixedHeight(120)
        self.chart.setMouseEnabled(x=False, y=False)
        self.chart.setLabel("bottom", "image (in the run's order)")
        self.chart.setLabel("left", "points")
        self._bars: list = []
        self._line = pg.InfiniteLine(angle=90, pen=pg.mkPen("k", width=1))
        self.chart.addItem(self._line)
        layout.addWidget(self.chart)
        self.chart_caption = note(CHART_CAPTION, "quality_chart_text")
        layout.addWidget(self.chart_caption)
        self._rows: list[tuple[int, int, int]] = []
        self._ticks: list[int] = []

    # ---------------------------------------------------------------- a run is shown
    def show_run(self, quality: Quality, images: list[str]) -> None:
        self.quality = quality
        self.verdict.setText("Verdict: " + verdict(quality, images))
        self.flag_box.blockSignals(True)
        self.flag_box.clear()
        self.flag_box.addItem(ANY, None)
        for name in quality.present():
            self.flag_box.addItem(flag_label(name), name)
        self.flag_box.blockSignals(False)
        clean, flagged, lost = quality.counts()
        self._rows = [(int(a), int(b), int(c)) for a, b, c in zip(clean, flagged, lost)]
        for bar in self._bars:
            self.chart.removeItem(bar)
        x = np.arange(1, quality.n_frames + 1)
        base = np.zeros(quality.n_frames)
        self._bars = []
        for height, colour in ((clean, KEPT_COLOUR), (flagged, FLAGGED_COLOUR), (lost, LOST_COLOUR)):
            bar = pg.BarGraphItem(x=x, y0=base, height=height, width=0.8, brush=colour, pen=None)
            self.chart.addItem(bar)
            self._bars.append(bar)
            base = base + height
        self._ticks = list(range(1, quality.n_frames + 1, max(1, math.ceil(quality.n_frames / MAX_TICKS))))
        self.chart.getAxis("bottom").setTicks([[(t, str(t)) for t in self._ticks]])     # an image is a whole number
        self.chart.setXRange(0.4, quality.n_frames + 0.6, padding=0)
        self.chart.setYRange(0, max(1, quality.n_points), padding=0)

    # ---------------------------------------------------------------- the shown image
    def style(self) -> str:
        return self.style_box.currentText()

    def flag(self) -> str | None:
        """The flag whose points are marked (None: any flag)."""
        return self.flag_box.currentData()

    def marked(self, k: int) -> np.ndarray:
        """The kept points of image k to mark: those with the chosen flag; none when the style is "not marked"."""
        if self.quality is None or self.style() == NOT_MARKED:
            return np.zeros(0 if self.quality is None else self.quality.n_points, dtype=bool)
        return self.quality.flagged(k, self.flag())

    def show_frame(self, k: int) -> None:
        if self.quality is None:
            return
        self._line.setValue(k + 1)
        text = self.quality.frame_text(k, self.flag()) if self.quality.has_flags else \
            f"{self.quality.frame_text(k)} {NO_FLAGS}"
        if self.style() == NOT_MARKED and int(self.quality.flagged(k).sum()):
            text += " The flagged points are not marked on the map now; their values are still doubtful."
        self.text.setText(text)

    def chart_ticks(self) -> list[int]:
        """The image numbers named along the chart: whole, evenly spaced, MAX_TICKS at most, from image 1."""
        return list(self._ticks)

    def chart_rows(self) -> list[tuple[int, int, int]]:
        """Per image: (kept without a flag, kept with a flag, lost), as the chart's bars are stacked."""
        return list(self._rows)
