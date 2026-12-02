# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 3, the run plan and the settings check: the block's planned settings and programme, the checklist of what the
cable cannot read, the plan-against-camera table row by row, the cost before start, and the override rules (spec 001
FR-011, FR-013, FR-014, FR-018, FR-019, FR-021; Story 2 scenario 2). No exposure is ever set over the cable."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
    QWidget,
)

from kdic_gui.acquire.overrides import OVERRIDE_LABEL, explain, request_override
from kdic_gui.acquire.plan_form import PROGRAMMES, PlanForm
from kdic_gui.acquire.port import AcquireRefused
from kdic_gui.acquire.session import gate_table
from kdic_gui.acquire.views.common import RefusalBox, fill_table, read_only_table, wrapped

FIELDS = (  # (form field, label, hint)
    ("purpose", "Purpose (names the record folder)", "e.g. practice"),
    ("quality", "Quality", "RAW"), ("raw_type", "RAW file type", "uncompressed"), ("drive", "Drive mode", "single"),
    ("aspect", "Aspect ratio", "3:2"), ("focus_mode", "Focus mode", "MF"),
    ("shutter", "Shutter (set on the body)", "e.g. 1/20 or 0.8"), ("f_number", "Aperture (set on the body)", "f/8"),
    ("iso", "ISO (set on the body)", "100"),
    ("n_reference", "Reference images", "5"), ("holds", "Static series: images per hold (comma list)", "5, 5"),
    ("steps", "Load steps: step names (comma list)", "10 N, 20 N"), ("n_images", "Load steps: images per step", "5"),
    ("every_s", "Timed series: one photo every (s, start to start, counted from your go)", "e.g. 14.6"),
    ("timed_photos", "Timed series: photos after the go", "e.g. 35"),
    ("timed_duration_s", "Timed series: or the duration (s), in place of the photos", "e.g. 511"),
    ("machine_speed", "Timed series: the speed you set on the testing machine (mm/min; no default)",
     "e.g. 2; empty: no stroke at each photo"),
    ("camera_wait_s", "Wait for a camera that stops answering (s; 0: do not wait)", "empty: 120"),
    ("interval_s", "Interval between images (s)", "0"), ("operator_initials", "Operator initials (optional)", ""),
    ("exposure_box", "Exposure check region x, y, width, height (px; when the Analyse tab has no region of interest)",
     "e.g. 100, 200, 300, 200; empty: whole frame"),
)
PROGRAMME_NAMES = {"static_series": "Static series (reference images, then holds)",
                   "load_steps": "Load steps (per step: hold, N images, DAQ marks)",
                   "timed": "Timed series (reference images at rest; your go with the machine's Start; then one "
                            "photo every N s)"}


class PlanView(QWidget):
    checked = Signal(bool)

    def __init__(self, session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("acquire_plan")
        self.session = session
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        form_box = QGroupBox("Block plan")
        form = QFormLayout(form_box)
        self.programme = QComboBox()
        self.programme.setObjectName("programme")
        for key in PROGRAMMES:
            self.programme.addItem(PROGRAMME_NAMES[key], key)
        self.programme.activated.connect(lambda _i: self.invalidate())
        form.addRow("Programme", self.programme)
        defaults = PlanForm()
        self.edits: dict[str, QLineEdit] = {}
        for name, title, hint in FIELDS:
            edit = QLineEdit(getattr(defaults, name))
            edit.setObjectName(f"plan_{name}")
            edit.setPlaceholderText(hint)
            edit.textEdited.connect(lambda _t: self.invalidate())
            self.edits[name] = edit
            form.addRow(title, edit)
        top.addWidget(form_box, 1)
        side = QVBoxLayout()
        top.addLayout(side, 1)
        self.checklist_box = QGroupBox("Set on the body (the cable cannot read these; the first image proves them)")
        self.checklist_layout = QVBoxLayout(self.checklist_box)
        self.ticks: dict[str, QCheckBox] = {}
        side.addWidget(self.checklist_box)
        self.check_button = QPushButton("Check (plan against the camera, row by row)")
        self.check_button.setObjectName("check_settings")
        self.check_button.clicked.connect(self.check)
        side.addWidget(self.check_button)
        self.refusal_box = RefusalBox(self)
        side.addWidget(self.refusal_box)
        self.cost = wrapped("", "cost")
        side.addWidget(self.cost)
        self.region_text = wrapped("", "exposure_region")  # ACQ-GUI a: the region the exposure check judges
        side.addWidget(self.region_text)
        override_box = QGroupBox("Overrides")
        ob = QVBoxLayout(override_box)
        self.override_text = wrapped(explain(()), "override_text")
        ob.addWidget(self.override_text)
        self.override_button = QPushButton("Override the failed block acceptance check (P10)...")
        self.override_button.setObjectName("override_p10")
        self.override_button.setEnabled(False)
        self.override_button.clicked.connect(self._ask_override)
        ob.addWidget(self.override_button)
        side.addWidget(override_box)
        side.addStretch(1)
        layout.addWidget(wrapped("Settings check:", "gate_title"))
        self.gate = read_only_table("gate_table", self)
        layout.addWidget(self.gate)
        self._show_region()

    # ---- form ----------------------------------------------------------------------------------------------------
    def form(self) -> PlanForm:
        values = {name: edit.text() for name, edit in self.edits.items()}
        return PlanForm(programme=self.programme.currentData(), **values)

    def set_form(self, **values) -> None:
        for name, value in values.items():
            if name == "programme":
                self.programme.setCurrentIndex(self.programme.findData(value))
            else:
                self.edits[name].setText(str(value))
        self.invalidate()

    def refresh(self) -> None:
        """Rebuild the checklist for the chosen camera."""
        for box in self.ticks.values():
            self.checklist_layout.removeWidget(box)
            box.deleteLater()
        self.ticks = {}
        try:
            items = self.session.checklist()
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            items = ()
        for item in items:
            box = QCheckBox(f"{item.text}  ({item.menu_path})")
            box.setObjectName(f"tick_{item.item_id}")
            box.setChecked(item.item_id in self.session.ticks)
            box.toggled.connect(lambda on, i=item.item_id: self._tick(i, on))
            self.ticks[item.item_id] = box
            self.checklist_layout.addWidget(box)
        self.invalidate()

    def _tick(self, item_id: str, on: bool) -> None:
        self.session.tick(item_id, on)
        self.invalidate()

    def tick_all(self) -> None:
        for box in self.ticks.values():
            box.setChecked(True)

    def invalidate(self) -> None:
        """Any change to the plan or the ticks needs a new check before Acquire."""
        self._show_region()
        if self.session.report is not None:
            self.session.report = None
            self.cost.setText("The plan changed: press Check again before Acquire.")
            self.checked.emit(False)

    # ---- check and overrides -------------------------------------------------------------------------------------
    def _show_region(self) -> None:
        try:
            self.region_text.setText(self.session.region_text(self.form()))
        except AcquireRefused:
            self.region_text.setText("Exposure check region: the box typed cannot be read (see the refusal).")

    def check(self) -> bool:
        self._show_region()
        try:
            report = self.session.check(self.form())
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            self._show_rows(self.session.last_rows)
            self.cost.setText("")
            self.checked.emit(False)
            return False
        self.refusal_box.clear_refusal()
        self._show_rows(report.rows)
        note = getattr(report, "camera_note", None)  # PriorityMode 0 not answered OK (audit GA-06)
        self.cost.setText("Cost before start:\n" + "\n".join(self.session.cost_lines() + ([note] if note else [])))
        self.override_text.setText(explain(report.overridable))
        self.override_button.setEnabled("P10" in report.overridable and "P10" not in self.session.overrides)
        self.checked.emit(True)
        return True

    def _show_rows(self, rows) -> None:
        fill_table(self.gate, ["Setting", "Plan", "Camera (read back)", "Status", "Rule if it fails"],
                   gate_table(rows))

    def override(self, check_id: str, confirmed: bool) -> bool:
        overridable = self.session.report.overridable if self.session.report else ()
        try:
            self.session.add_override(request_override(check_id, overridable, confirmed=confirmed))
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            return False
        self.override_button.setEnabled(False)
        self.override_text.setText(f"{check_id} overridden: every image of this block is labelled "
                                   f"\"{OVERRIDE_LABEL}\". Press Check again.")
        self.invalidate()
        return True

    def _ask_override(self) -> None:
        answer = QMessageBox.question(
            self, "Override P10", f"Override the failed block acceptance check P10? Every image of this block will be "
            f"labelled \"{OVERRIDE_LABEL}\". The settings read-back and the per-file check still apply.")
        self.override("P10", answer == QMessageBox.StandardButton.Yes)
