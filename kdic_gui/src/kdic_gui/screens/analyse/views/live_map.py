# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 4's small live map (RQ7b; D-166): the latest finished image as the engine reported it.

Each kept point is a small square, coloured by the size of its displacement (or, chosen in the box, by its state);
a kept point that carries a warning mark of the register (`kdic.flag_words`; an information bit is no mark) has a
white ring around it; a lost point is a grey cross (T8-FLAGS item 6). So a marked point differs from a good one,
and a lost one from both, by its shape and not by colour alone. The values are the
engine's (px), shown in mm when the run has an image scale; the map is a display, the result is in step 5. On a
large grid one point in n is drawn, and the caption says so, so that one map never holds the window's thread long
(SC-010). For the same reason the displacement size is drawn in COLOUR_STEPS colours of the map, not in all 256:
pyqtgraph renders one symbol per distinct colour, and the first map of a run with 256 took 91 to 142 ms on the
window's thread.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QVBoxLayout, QWidget

from kdic_gui.screens.analyse import backend  # the register through the only door (lead ruling 251 (b)1)
from kdic_gui.screens.analyse.model import colour as C
from kdic_gui.screens.analyse.views.common import note
from kdic_gui.screens.analyse.views.field_view import entry_brushes

MAX_POINTS = 2000                       # points drawn at most; above it one point in n is shown
COLOUR_STEPS = 16                       # colours of the map used for the displacement size (module docstring)
MODES = ("displacement size", "kept, marked, lost")
KEPT_COLOUR, FLAGGED_COLOUR, LOST_COLOUR = "#0072B2", "#E69F00", "#777777"
EMPTY = "Live map: the latest finished image appears here while the run goes."


class LiveMap(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.mode_box = QComboBox()
        self.mode_box.setObjectName("live_map_mode")
        self.mode_box.addItems(MODES)
        self.mode_box.activated.connect(lambda _i: self.redraw())
        row.addWidget(note("Live map shows:"))
        row.addWidget(self.mode_box)
        row.addStretch(1)
        layout.addLayout(row)
        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.setFixedSize(340, 260)
        self.plot = self.canvas.addPlot()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.hideAxis("bottom")
        self.plot.hideAxis("left")
        self.kept = pg.ScatterPlotItem(size=5, pen=None, symbol="s")
        self.rings = pg.ScatterPlotItem(size=9, symbol="o", pen=pg.mkPen("w", width=1.2), brush=None)
        self.lost = pg.ScatterPlotItem(size=5, symbol="x", pen=pg.mkPen(LOST_COLOUR, width=1),
                                       brush=pg.mkBrush(LOST_COLOUR))
        for item in (self.kept, self.rings, self.lost):
            self.plot.addItem(item)
        layout.addWidget(self.canvas)
        self.caption = note(EMPTY, "live_map_text")
        layout.addWidget(self.caption)
        self._xs = self._ys = None
        self._scale = None
        self._last = None                       # (report, image name, of how many)
        self._drawn = (0, 0, 0)
        self._state_brushes = (pg.mkBrush(KEPT_COLOUR), pg.mkBrush(FLAGGED_COLOUR))    # two brushes, not one per point

    def begin(self, xs, ys, scale=None) -> None:
        """A run starts: where its points are (the check's preview), and its image scale if it has one."""
        self._xs = None if xs is None else np.asarray(xs, dtype=float)
        self._ys = None if ys is None else np.asarray(ys, dtype=float)
        self._scale, self._last, self._drawn = scale, None, (0, 0, 0)
        for item in (self.kept, self.rings, self.lost):
            item.clear()
        self.caption.setText(EMPTY)

    def show_report(self, report, name: str, n_frames: int) -> None:
        self._last = (report, name, n_frames)
        self.redraw()

    def drawn_counts(self) -> tuple[int, int, int]:
        """(kept, ringed as marked, lost) points drawn on the map now."""
        return self._drawn

    def _size(self, report, pick) -> tuple[np.ndarray, str]:
        """The displacement size of the picked points, in mm with a scale, else in the engine's px."""
        u, v = report.u[pick], report.v[pick]
        if self._scale is not None and getattr(self._scale, "given", False):
            return np.hypot(u / self._scale.px_per_mm("x"), v / self._scale.px_per_mm("y")), "mm"
        return np.hypot(u, v), "px"

    def redraw(self) -> None:
        if self._last is None:
            return
        report, name, n_frames = self._last
        head = f"Live map, image {report.frame} of {n_frames} ({name})"
        if self._xs is None or self._xs.size != report.n_points:
            n = 0 if self._xs is None else self._xs.size
            for item in (self.kept, self.rings, self.lost):
                item.clear()
            self._drawn = (0, 0, 0)
            self.caption.setText(f"{head}: not drawn, because the engine reports {report.n_points} points and the "
                                 f"preview of step 2 has {n}. The counts beside it are the engine's.")
            return
        every = max(1, math.ceil(report.n_points / MAX_POINTS))
        pick = np.arange(0, report.n_points, every)
        kept = np.asarray(report.status)[pick] == 0
        flagged = backend.flag_register().marked(np.asarray(report.flags)[pick], kept)       # a warning mark only
        xs, ys = self._xs[pick], self._ys[pick]
        if self.mode_box.currentText() == MODES[0]:
            size, unit = self._size(report, pick)
            ok = kept & np.isfinite(size)
            lo, hi = (float(size[ok].min()), float(size[ok].max())) if ok.any() else (0.0, 1.0)
            brushes = entry_brushes(C.MAGNITUDE_MAP)
            step = np.rint(np.clip((size[ok] - lo) / ((hi - lo) or 1.0), 0.0, 1.0) * (COLOUR_STEPS - 1))
            entry = np.rint(step * (len(brushes) - 1) / (COLOUR_STEPS - 1)).astype(int)
            self.kept.setData(xs[ok], ys[ok], brush=[brushes[i] for i in entry])
            what = (f"colour: displacement size, {lo:.3g} to {hi:.3g} {unit} (dark to light, in {COLOUR_STEPS} "
                    "steps)" if ok.any()
                    else "no kept point to colour")
        else:
            self.kept.setData(xs[kept], ys[kept], brush=[self._state_brushes[int(f)] for f in flagged[kept]])
            what = "blue: kept; orange: kept with a warning mark"
        self.rings.setData(xs[flagged], ys[flagged])
        self.lost.setData(xs[~kept], ys[~kept])
        self._drawn = (int(kept.sum()), int(flagged.sum()), int((~kept).sum()))
        thinned = "" if every == 1 else f" One point in {every} is drawn ({pick.size} of {report.n_points})."
        self.caption.setText(f"{head}: {what}; a ring: a warning mark; a grey cross: lost.{thinned}")
