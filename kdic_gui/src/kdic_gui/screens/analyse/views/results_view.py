# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 5, results (T068; FR-020, FR-022, FR-023): the quantity (u, v, strain components, status, ZNCC, sigma), the
series slider, the point probe with status and reason, the strain caption (measure, method, VSG), the uncertainty
caption (predicted or measured), the crack and jump limitation, the labels, and the line cut (deferrable item 3).
The units selector (LR1.0 P4) sets the units of the colour bar, the probe, the line cut and the exports: px, mm or µm
for lengths (mm and µm only for a run with an image scale), 1, % or µε for strain. A run with an image scale is shown
in mm at once, px beside it in the probe (RQ7a item 1, D-166c); a unit the member chooses is kept for the next runs.
The colour row (LR1.0 P5) sets
the limits (per-frame, series-wide, symmetric about 0, manual); the map follows the quantity (vik signed, batlow).
The quality panel (RQ7b, D-166) gives the run's one-line verdict, marks the kept points that carry a flag on the map
(ringed, in one colour, or not marked; any flag or one), charts every image's kept, flagged and lost points, and
the probe names a point's flags: nothing doubtful is shown as good."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QSlider, QVBoxLayout, QWidget

import kdic_gui
from kdic_gui.screens.analyse.model import colour as C
from kdic_gui.screens.analyse.model import frames
from kdic_gui.screens.analyse import backend
from kdic_gui.screens.analyse.model.fields import LIMITATION, Fields, strain_marked, strain_words, valid_points
from kdic_gui.screens.analyse.model.quality import Quality
from kdic_gui.screens.analyse.model.scale import ScaleInput
from kdic_gui.screens.analyse.model.units import LENGTH_UNITS, STRAIN_UNITS, Units, UnitsRefused, allowed_lengths
from kdic_gui.screens.analyse.views.colour_row import ColourRow
from kdic_gui.screens.analyse.views.common import label_line, note
from kdic_gui.screens.analyse.views.field_view import MARK_COLOUR, MARK_OFF, MARK_RING, FieldView
from kdic_gui.screens.analyse.views.line_cut import LineCutPanel
from kdic_gui.screens.analyse.views.quality_panel import NOT_MARKED, ONE_COLOUR, RINGED, QualityPanel

CUT_TEXT = "Line cut: shift-click two points on the field."
SLICE_POINTS = 1000     # points drawn per turn of the event loop: 9-17 ms each, so a run's end keeps SC-010 (r2)
MARKS = {RINGED: MARK_RING, ONE_COLOUR: MARK_COLOUR, NOT_MARKED: MARK_OFF}


def _units_text(units: Units, scale: ScaleInput) -> str:
    if not scale.given:
        return "Units: no image scale in this run, so lengths are in px only (mm and µm need a scale, step 3)."
    if units.length == "px":
        return "Units: lengths in px (the engine's own); strain in " + units.strain + "."
    return (f"Units: lengths in {units.length}: x, u and sigma_u by Scale x {scale.px_per_mm('x'):g} px/mm, y, v and "
            f"sigma_v by Scale y {scale.px_per_mm('y'):g} px/mm (scale from: {scale.origin()}); strain in "
            f"{units.strain}. The probe also gives px; the engine's files keep px and 1.")


class ResultsView(QWidget):
    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        self.fields: Fields | None = None
        self.scale = ScaleInput()          # the shown run's own scale (review round 1, RB1)
        self.units = Units()
        self._chosen_length: str | None = None      # the length unit the member chose (None: mm with a scale)
        layout = QVBoxLayout(self)
        self.labels = label_line(kdic_gui.LABEL)
        layout.addWidget(self.labels)
        line = QHBoxLayout()
        self.quantity_box = QComboBox()
        self.quantity_box.setObjectName("quantity_box")
        self.quantity_box.currentIndexChanged.connect(self.redraw)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("series_slider")
        self.slider.valueChanged.connect(self.redraw)
        self.frame_label = note("", "frame_label")
        for w in (note("Quantity:"), self.quantity_box, note("Image:"), self.slider):
            line.addWidget(w)
        layout.addLayout(line)
        layout.addLayout(self._units_row())
        self.colour = ColourRow()
        self.colour_mode_box, self.colour_text = self.colour.mode_box, self.colour.text
        self.low_edit, self.high_edit = self.colour.low_edit, self.colour.high_edit
        self.colour_mode_box.activated.connect(lambda _i: self.set_colour_mode(self.colour_mode_box.currentText()))
        for trigger in (self.colour.apply_button.clicked, self.low_edit.returnPressed, self.high_edit.returnPressed):
            trigger.connect(lambda *_: self.set_manual_limits(self.low_edit.text(), self.high_edit.text()))
        layout.addLayout(self.colour.layout)
        self.quality = QualityPanel()                       # verdict, flag marks, per-image chart (RQ7b)
        self.quality.changed.connect(self.redraw)
        layout.addWidget(self.quality)
        layout.addWidget(self.frame_label)
        self.field = FieldView()
        self.field.clicked.connect(self._clicked)
        layout.addWidget(self.field, 1)
        self.probe = note("Click a point to probe it.", "probe_text")
        self.strain_caption = note("", "strain_caption")
        self.uncertainty_caption = note("", "uncertainty_caption")
        self.limitation = note(LIMITATION, "limitation")
        for w in (self.probe, self.strain_caption, self.uncertainty_caption, self.limitation):
            layout.addWidget(w)
        self.cut_panel = LineCutPanel()
        self.cut_text = note(CUT_TEXT, "cut_text")
        layout.addWidget(self.cut_text)
        layout.addWidget(self.cut_panel)
        self._cut_start = None
        self._last_probe = None
        self._last_cut = None
        screen.run_finished.connect(self.show_outcome)

    def _units_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.length_box, self.strain_box = QComboBox(), QComboBox()
        self.length_box.setObjectName("length_unit_box")
        self.strain_box.setObjectName("strain_unit_box")
        self.length_box.addItems(LENGTH_UNITS)
        self.strain_box.addItems(STRAIN_UNITS)
        for box in (self.length_box, self.strain_box):
            box.activated.connect(lambda _i: self.set_units(self.length_box.currentText(),
                                                            self.strain_box.currentText()))
        self.units_text = note(_units_text(self.units, self.scale), "units_text")
        for w in (note("Lengths in:"), self.length_box, note("Strain in:"), self.strain_box):
            row.addWidget(w)
        row.addWidget(self.units_text, 1)
        return row

    # ---------------------------------------------------------------- units (LR1.0 P4)
    def _sync_unit_boxes(self) -> None:
        allowed = allowed_lengths(self.scale)
        model = self.length_box.model()
        for i, unit in enumerate(LENGTH_UNITS):
            model.item(i).setEnabled(unit in allowed)
        for box, unit in ((self.length_box, self.units.length), (self.strain_box, self.units.strain)):
            box.blockSignals(True)
            box.setCurrentText(unit)
            box.blockSignals(False)
        self.units_text.setText(_units_text(self.units, self.scale))

    def set_units(self, length: str, strain: str) -> bool:
        """Show the results in these units; refused (False, said in words) when a unit needs a scale the run lacks."""
        units = Units(length, strain)
        try:
            units.factor("length", "x", self.scale)
        except UnitsRefused as exc:
            self._sync_unit_boxes()
            self.units_text.setText(f"Units: {exc}.")
            return False
        if length != self.units.length:     # a change of the length unit is the member's choice; of strain alone, not
            self._chosen_length = length
        self.units = units
        self._sync_unit_boxes()
        self._retitle()
        self.redraw()
        if self.fields is not None:
            self.uncertainty_caption.setText(self.fields.uncertainty_caption(self.units))
        if self._last_probe is not None:
            self.probe_at(*self._last_probe)
        if self._last_cut is not None:
            self.line_cut(*self._last_cut)
        return True

    # ---------------------------------------------------------------- colour limits (LR1.0 P5)
    def set_colour_mode(self, mode: str) -> bool:
        """The current quantity's limit mode; manual starts from the limits shown until others are typed."""
        if self.fields is None or mode not in C.MODES:
            return False
        key = self.quantity_box.currentData()
        if mode == "manual" and key not in self.colour.manual:
            self.colour.manual[key] = (self.field.levels(), self.units)
        self.colour.modes[key] = mode
        self.redraw()
        return True

    def set_manual_limits(self, low, high) -> bool:
        """Manual limits typed in the shown units; refused (False, said in words) unless both are numbers, low < high."""
        if self.fields is None:
            return False
        try:
            limits = C.check_manual(low, high)
        except C.LimitsRefused as exc:
            self.colour_text.setText(f"Colour limits not changed: {exc}.")
            return False
        key = self.quantity_box.currentData()
        self.colour.manual[key] = (limits, self.units)
        self.colour.modes[key] = "manual"
        self.redraw()
        return True

    def colour_lines(self) -> dict[str, str]:
        """The maps, modes and limits of every quantity, for the export's metadata."""
        return {} if self.fields is None else self.colour.metadata(self.fields, self.units, self.slider.value())

    def _retitle(self) -> None:
        if self.fields is None:
            return
        for i in range(self.quantity_box.count()):
            self.quantity_box.setItemText(i, self.fields.title(self.quantity_box.itemData(i), self.units))

    # ---------------------------------------------------------------- a finished run
    def show_outcome(self, outcome) -> None:
        if outcome.state != "complete" or outcome.result is None:
            return
        shown = outcome.display            # taken when the run started: never the session's current images
        self.scale = shown.scale if shown is not None else ScaleInput()
        engine = self.screen.engine
        self.fields = Fields(outcome.result, strain=outcome.strain, floor=outcome.floor, scale=self.scale,
                             status_text=engine.status_text)
        self.quality.show_run(Quality(outcome.result, frames.flag_names(engine), engine.status_text),
                              [name for name, _k, _n in valid_points(outcome.result)])
        want = self._chosen_length or ("mm" if self.scale.given else "px")      # D-166c: mm at once with a scale
        self.units = Units(want if want in allowed_lengths(self.scale) else "px", self.units.strain)
        self._sync_unit_boxes()
        self.colour.reset()
        self._last_probe = self._last_cut = self._cut_start = None
        self.cut_panel.clear()              # never the previous run's cut over this one (lead ruling 133 (a)(3))
        self.cut_text.setText(CUT_TEXT)
        build = self.screen.context.label      # read at start: kdic.release's LABEL reads record.json (TRAIN6 landing)
        label = outcome.scope_label            # read on the engine worker at the run's end (unit SCOPE-WIN)
        if label is None:                      # not read: the reason when it raised (lead ruling of 26 Nov, q1)
            label = f"{build}; {outcome.scope_unread}" if outcome.scope_unread else build
        extra = [x for x in outcome.spec.labels if x not in (build, label)]    # the label once (lead ruling 61 (b))
        self.labels.setText(label + (f". Labels: {', '.join(extra)}." if extra else ""))
        if shown is not None:
            self.field.set_reference(shown.reference_image, shown.full_scale)
        else:
            self.field.image.clear()
        self.quantity_box.blockSignals(True)
        self.quantity_box.clear()
        for q in self.fields.quantities():
            self.quantity_box.addItem(self.fields.title(q.key, self.units), q.key)
        self.quantity_box.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.fields.n_frames - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.strain_caption.setText(self.fields.strain_caption())
        self.uncertainty_caption.setText(self.fields.uncertainty_caption(self.units))
        self.redraw()
        self.screen.show_step(self)

    def redraw(self) -> None:
        f = self.fields
        if f is None or self.quantity_box.currentIndex() < 0:
            return
        k, key = self.slider.value(), self.quantity_box.currentData()
        self.frame_label.setText(f"Image {k + 1} of {f.n_frames}: {f.frame_label(k)}. Failed points are red "
                                 "crosses and carry no value.")
        levels = self.colour.levels(f, key, k, self.units)
        self.field.show_field(f.x, f.y, f.shown(key, k, self.units), f.failed(k), f.title(key, self.units),
                              self.scale, levels=levels, cmap_name=C.map_for(key), slice_points=SLICE_POINTS)
        marked = self._marked(k, key)
        self.field.show_marks(f.x[marked], f.y[marked], MARKS[self.quality.style()], slice_points=SLICE_POINTS)
        self.quality.show_frame(k)
        q = f.quantity(key)
        self.colour.show(key, levels, self.units.unit(q.kind, q.unit), self.field.saturated_count())

    def _marked(self, k: int, key: str):
        """The points drawn with a mark: the quality panel's choice and, with a strain quantity shown, the strain values
        that carry the chosen warning mark in the strain's own flags (T9-PLSREAD; D-167e)."""
        marked, own = self.quality.marked(k), self.fields.strain_flags(key, k)
        if own is None or self.quality.quality is None or self.quality.style() == NOT_MARKED:
            return marked
        return marked | strain_marked(own, backend.flag_register(), self.quality.flag())

    def _clicked(self, x: float, y: float) -> None:
        from PySide6.QtWidgets import QApplication  # noqa: PLC0415
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            if self._cut_start is None:
                self._cut_start = (x, y)
                self.cut_text.setText(f"Line cut: from ({x:.0f}, {y:.0f}) px; shift-click the end point.")
            else:
                start, self._cut_start = self._cut_start, None
                self.line_cut(start, (x, y))
        else:
            self.probe_at(x, y)

    def line_cut(self, p0, p1) -> str:
        if self.fields is None:
            return ""
        self._last_cut = (p0, p1)
        try:
            text = self.cut_panel.show_cut(self.fields, self.quantity_box.currentData(), self.slider.value(), p0, p1,
                                           self.units)
        except ValueError as exc:
            text = f"Line cut not drawn: {exc}."
        self.cut_text.setText(text)
        return text

    def probe_at(self, x: float, y: float) -> str:
        if self.fields is None:
            return ""
        self._last_probe = (x, y)
        k = self.slider.value()
        p = self.fields.probe(k, x, y, self.units)
        flags = self.quality.quality.point_flags(k, p["index"]) if self.quality.quality is not None else []
        said = "" if not flags else (f", kept with a flag: {', '.join(flags)} (a doubtful value)"
                                     if p["status"] == "converged" else f"; flags there: {', '.join(flags)}")
        said += strain_words(self.fields.strain_flags(self.quantity_box.currentData(), k), p["index"],
                             backend.flag_register())                  # T9-PLSREAD: a strain quantity shown
        text = f"Point {p['index']} at {p['position']}: {p['status']}{said}. " + "; ".join(
            f"{k} = {v}" for k, v in p["values"].items())
        self.probe.setText(text)
        return text
