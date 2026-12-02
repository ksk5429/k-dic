# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""A field over the reference image (T041; FR-020, FR-022): the reference at native values, the points coloured by
the quantity with a labelled colour scale (quantity and unit), a scale bar in px (and mm with a scale, from the x
scale; a second, vertical bar from the y scale when the two scales differ, LR1.0 P3), and failed
points in their own layer of crosses, so they differ from valid ones by more than colour and are never drawn as
values. The map and the limits are the caller's (LR1.0 P5, `model/colour.py`); points beyond the limits take the end
colours and are counted. Colour mapping is display only; every number is the engine's. Kept points that carry a flag
get their own layer of marks (RQ7b, D-166): a ring around each (white on black, so that it shows on a dark and on a
light image and on either colour map), or the points in one colour, as the caller chooses; a mark changes no value."""
from __future__ import annotations

import functools

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QVBoxLayout, QWidget

from kdic_gui.screens.analyse.model import colour as C
from kdic_gui.screens.analyse.model.display import display_levels


@functools.cache
def colour_map(name: str) -> pg.ColorMap:
    """A map of this build (vik, batlow) as a pyqtgraph ColorMap, its 256 entries at full precision."""
    return pg.ColorMap(None, [QColor.fromRgbF(*rgb) for rgb in C.table(name)], name=name)


@functools.cache
def entry_brushes(name: str) -> tuple:
    """One brush per entry of the map. Points take the nearest entry, so pyqtgraph renders at most 256 symbols
    instead of one per point (SC-010: 0.6-1.0 s on the GUI thread for 13 924 points with a brush per colour)."""
    return tuple(pg.mkBrush(QColor.fromRgbF(*rgb)) for rgb in C.table(name))


class _VerticalScaleBar(pg.ScaleBar):
    """pyqtgraph's ScaleBar stood upright: `size` image px along y (LR1.0 P3; spec 004 FR-022's second bar), drawn
    upward from its anchor whichever way the view's y runs. Its width is its own `bar_width`, not pyqtgraph's private
    `_width` (GAUGE item 1)."""

    def __init__(self, size: float, width: int = 5, **kwargs) -> None:
        super().__init__(size, width=width, **kwargs)
        self.bar_width = width

    def updateBar(self) -> None:  # noqa: N802 - pyqtgraph's name
        view = self.parentItem()
        if view is None:
            return
        p1 = view.mapFromViewToItem(self, QPointF(0, 0))
        p2 = view.mapFromViewToItem(self, QPointF(0, self.size))
        h = abs((p2 - p1).y())
        self.bar.setRect(QRectF(0, -h, self.bar_width, h))
        self.text.setAnchor((0, 0.5))
        self.text.setPos(self.bar_width + 4, -h / 2)


MARK_RING, MARK_COLOUR, MARK_OFF = "ring", "colour", "off"
MARK_MAGENTA = "#D100D1"


def _bar_length(extent: float) -> float:
    return float(max(1, round(extent / 5, -1) or round(extent / 5)))


class FieldView(QWidget):
    clicked = Signal(float, float)        # image coordinates (px)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.canvas = pg.GraphicsLayoutWidget()
        layout.addWidget(self.canvas)
        self.plot = self.canvas.addPlot()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setLabel("bottom", "x [px]")
        self.plot.setLabel("left", "y [px]")
        self.image = pg.ImageItem(axisOrder="row-major")
        self.valid = pg.ScatterPlotItem(size=7, pen=None, symbol="s")
        self.failed = pg.ScatterPlotItem(size=8, symbol="x", pen=pg.mkPen("r", width=1.5), brush=pg.mkBrush("r"))
        self.marks_halo = pg.ScatterPlotItem()          # the dark edge under a ring, so it shows on a light image
        self.marks = pg.ScatterPlotItem()               # kept points that carry a flag (show_marks)
        for item in (self.image, self.valid, self.marks_halo, self.marks, self.failed):
            self.plot.addItem(item)
        self._mark_style, self._n_marked = MARK_OFF, 0
        self._mark_slices = None             # (generation, x, y, layers, slice size) while marks are to come
        self._mark_generation = 0
        self._cmap_name = C.MAGNITUDE_MAP
        self.bar = pg.ColorBarItem(values=(0, 1), colorMap=colour_map(self._cmap_name), interactive=False)
        self.canvas.addItem(self.bar)
        self._n_saturated = 0
        self._levels = (0.0, 1.0)
        self._title = ""
        self._bar_text = ""
        self._vbar_text = ""
        self._n_failed = 0
        self.scale_bar = None
        self.vertical_bar = None
        self._slices = None                  # (generation, x, y, brushes, slice size) while points are to come
        self._generation = 0
        self.plot.scene().sigMouseClicked.connect(self._mouse)

    def set_reference(self, array: np.ndarray, full_scale: int | None) -> None:
        """The run's reference under its points, with display levels from its own data (lead ruling 61 (b)), not
        0 to `full_scale` (kept for the caller; the values themselves are never changed)."""
        self.image.setImage(np.asarray(array), levels=display_levels(array))

    def show_field(self, x, y, values, failed, title: str, scale=None, *, levels=None,
                   cmap_name: str = C.MAGNITUDE_MAP, slice_points: int | None = None) -> None:
        """`levels`: the colour limits in the values' units (None: this image's valid range). `slice_points`: the
        valid points go in slices of this many, the first now and one per turn of the event loop after it, so that no
        slice holds the GUI thread long (SC-010: one call took 45-70 ms for 13 924 points); `drawn()` says when the
        last is in. A newer field drops the slices left of an older one."""
        x, y, values, failed = (np.asarray(a) for a in (x, y, values, failed))
        ok = ~failed & np.isfinite(values)
        lo, hi = (float(v) for v in (levels if levels is not None else C.span(values[ok], "per-frame")))
        cmap = colour_map(cmap_name)
        brushes = entry_brushes(cmap_name)
        entry = np.rint(np.clip((values[ok] - lo) / (hi - lo), 0.0, 1.0) * (len(brushes) - 1)).astype(int)
        self._draw_valid(x[ok], y[ok], [brushes[i] for i in entry], slice_points)
        self.failed.setData(x[failed], y[failed])
        self._n_failed = int(failed.sum())
        self._n_saturated = C.saturated(values, failed, (lo, hi))
        self._cmap_name, self._levels = cmap_name, (lo, hi)
        self.bar.setColorMap(cmap)
        self.bar.setLevels((lo, hi))
        self.bar.axis.setLabel(title)
        self._title = title
        self._place_scale_bars(x, y, scale)

    def show_marks(self, x, y, style: str, slice_points: int | None = None) -> None:
        """Mark the kept points at (x, y) that carry a flag: MARK_RING draws a ring around each (white over a black
        edge; the value's colour stays inside), MARK_COLOUR draws them in magenta over their value's colour, MARK_OFF
        draws nothing. `slice_points`: as in `show_field`, the marks go in slices of this many, one per turn of the
        event loop (with every kept point of 13 924 flagged, both ring layers in one call held the GUI thread 62-78
        ms); `drawn()` waits for them too. A newer call drops the slices left of an older one."""
        if style not in (MARK_RING, MARK_COLOUR, MARK_OFF):
            raise ValueError(f"mark style {style!r} is not one of ring, colour, off")
        x, y = np.asarray(x), np.asarray(y)
        self._mark_generation += 1
        self._mark_slices = None
        self.marks_halo.clear()
        self.marks.clear()
        self._mark_style, self._n_marked = style, 0 if style == MARK_OFF else int(x.size)
        if style == MARK_OFF or x.size == 0:
            return
        if style == MARK_RING:
            layers = ((self.marks_halo, {"symbol": "o", "size": 12, "pen": pg.mkPen("k", width=3.5), "brush": None}),
                      (self.marks, {"symbol": "o", "size": 12, "pen": pg.mkPen("w", width=1.5), "brush": None}))
        else:
            layers = ((self.marks, {"symbol": "s", "size": 7, "pen": None, "brush": pg.mkBrush(MARK_MAGENTA)}),)
        n = x.size if slice_points is None else slice_points
        for item, look in layers:
            item.setData(x[:n], y[:n], **look)          # the look becomes the layer's own; later slices take it
        if n < x.size:
            self._mark_slices = (self._mark_generation, x, y, tuple(item for item, _ in layers), n)
            self._later_marks(n)

    def _later_marks(self, start: int) -> None:
        generation = self._mark_generation
        QTimer.singleShot(0, self, lambda: self._next_marks(generation, start))

    def _next_marks(self, generation: int, start: int) -> None:
        if self._mark_slices is None or self._mark_slices[0] != generation:
            return                           # a newer call replaced these marks
        _, x, y, items, size = self._mark_slices
        end = start + size
        for item in items:
            item.addPoints(x=x[start:end], y=y[start:end])
        if end < x.size:
            self._later_marks(end)
        else:
            self._mark_slices = None

    def _draw_valid(self, x, y, brushes: list, slice_points: int | None) -> None:
        self._generation += 1
        self._slices = None
        if slice_points is None or len(x) <= slice_points:
            self.valid.setData(x, y, brush=brushes)
            return
        self.valid.setData(x[:slice_points], y[:slice_points], brush=brushes[:slice_points])
        self._slices = (self._generation, x, y, brushes, slice_points)
        self._later(slice_points)

    def _later(self, start: int) -> None:
        generation = self._generation
        QTimer.singleShot(0, self, lambda: self._next_slice(generation, start))

    def _next_slice(self, generation: int, start: int) -> None:
        if self._slices is None or self._slices[0] != generation:
            return                           # a newer field replaced this one
        _, x, y, brushes, size = self._slices
        end = start + size
        self.valid.addPoints(x[start:end], y[start:end], brush=brushes[start:end])
        if end < len(x):
            self._later(end)
        else:
            self._slices = None

    def drawn(self) -> bool:
        """Every valid point of the last field, and every mark of the last marks, is in (no slice left to draw)."""
        return self._slices is None and self._mark_slices is None

    @staticmethod
    def _drop(item) -> None:
        if item is not None and item.scene() is not None:
            item.scene().removeItem(item)

    def _place_scale_bars(self, x, y, scale) -> None:
        """A horizontal bar from the x scale; a second, vertical one from the y scale when the scales differ."""
        given = scale is not None and scale.given
        for item in (self.scale_bar, self.vertical_bar):
            self._drop(item)
        self.vertical_bar, self._vbar_text = None, ""
        length = _bar_length(float(np.ptp(x)) if np.size(x) else 100.0)
        self.scale_bar = pg.ScaleBar(size=length, suffix="px")
        self.scale_bar.setParentItem(self.plot.getViewBox())
        self.scale_bar.anchor((1, 1), (1, 1), offset=(-20, -20))
        text = f"{length:g} px"
        if given:
            text += f" = {length / scale.px_per_mm('x'):.3g} mm" + (" (x scale)" if scale.anisotropic else "")
        self.scale_bar.text.setText(text)
        self._bar_text = text
        if given and scale.anisotropic:
            v_length = _bar_length(float(np.ptp(y)) if np.size(y) else 100.0)
            self.vertical_bar = _VerticalScaleBar(size=v_length, suffix="px")
            self.vertical_bar.setParentItem(self.plot.getViewBox())
            self.vertical_bar.anchor((0, 1), (0, 1), offset=(20, -20))
            self._vbar_text = f"{v_length:g} px = {v_length / scale.px_per_mm('y'):.3g} mm (y scale)"
            self.vertical_bar.text.setText(self._vbar_text)

    def _mouse(self, event) -> None:
        pos = self.plot.getViewBox().mapSceneToView(event.scenePos())
        self.clicked.emit(float(pos.x()), float(pos.y()))

    # ---------------------------------------------------------------- read back (tests, smoke)
    def colorbar_title(self) -> str:
        return self._title

    def levels(self) -> tuple[float, float]:
        return self._levels

    def colour_map_name(self) -> str:
        return self._cmap_name

    def saturated_count(self) -> int:
        """Valid points beyond the limits, drawn in the end colours."""
        return self._n_saturated

    def failed_count(self) -> int:
        return self._n_failed

    def marked_count(self) -> int:
        """Flagged kept points marked on the map now (0 when the marks are off)."""
        return self._n_marked

    def mark_style(self) -> str:
        return self._mark_style

    def scale_bar_text(self) -> str:
        return self._bar_text

    def vertical_bar_text(self) -> str:
        """The y-scale bar's text; empty when the two scales agree or there is no scale."""
        return self._vbar_text
