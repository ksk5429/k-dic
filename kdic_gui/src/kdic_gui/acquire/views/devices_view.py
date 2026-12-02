# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 2, the devices: one camera and one DAQ (or 'none'), each with its capability card; models not in this build
named as such; a read-only "Test each device" (spec 001 FR-006 to FR-010, Story 3 scenarios 1 and 4)."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from kdic_gui.acquire.port import AcquireRefused
from kdic_gui.acquire.texts import NO_DAQ
from kdic_gui.acquire.views.common import RefusalBox, fill_table, read_only_table, wrapped

PLACEHOLDER = {"camera": "(choose a camera)", "daq": f"none ({NO_DAQ})"}


class DevicesView(QWidget):
    devices_changed = Signal()

    def __init__(self, session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("acquire_devices")
        self.session = session
        self._card_id: str | None = None  # the device whose card is shown
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.combos: dict[str, QComboBox] = {}
        for kind, title in (("camera", "Camera"), ("daq", "DAQ")):
            combo = QComboBox()
            combo.setObjectName(f"choose_{kind}")
            combo.activated.connect(lambda _i, k=kind: self.select(k, self.combos[k].currentData() or None))
            self.combos[kind] = combo
            form.addRow(title, combo)
        layout.addLayout(form)
        self.refusal_box = RefusalBox(self)
        layout.addWidget(self.refusal_box)
        self.card_title = wrapped("", "card_title")
        layout.addWidget(self.card_title)
        self.card = read_only_table("capability_card", self)
        layout.addWidget(self.card)
        self.not_in_build = wrapped("", "not_in_build")
        layout.addWidget(self.not_in_build)
        self.relist_button = QPushButton("List the devices again (after connecting or switching on a device)")
        self.relist_button.setObjectName("relist_devices")
        self.relist_button.clicked.connect(self.relist)
        layout.addWidget(self.relist_button)
        self.test_button = QPushButton("Test each device (read-only: no image, no output)")
        self.test_button.setObjectName("test_devices")
        self.test_button.clicked.connect(self.test_devices)
        layout.addWidget(self.test_button)
        self.test_result = QPlainTextEdit()
        self.test_result.setObjectName("test_result")
        self.test_result.setReadOnly(True)
        self.test_result.setMaximumHeight(110)
        layout.addWidget(self.test_result)

    # ---- filling -------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        """Read the devices again and list them (when the mode changes, and by 'List the devices again'): a device
        connected or switched on since the last list shows as ready (audit GA-07)."""
        self.refusal_box.clear_refusal()
        self.test_result.clear()
        try:
            self.session.relist()
        except AcquireRefused as exc:
            for combo in self.combos.values():
                combo.clear()
            self.refusal_box.show_refusal(exc.refusal)
            self.not_in_build.setText("")
            return
        self._fill()

    def relist(self) -> None:
        """The operator's 'List the devices again' (logged, FR-023)."""
        self.session.log("relist")
        self.refresh()

    def _fill(self) -> None:
        """The combos from the session's device list."""
        for kind, combo in self.combos.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(PLACEHOLDER[kind], "")
            for option in self.session.options(kind):
                origin = "simulated" if option.simulated else "real"
                state = "ready" if option.availability.state == "ready" else option.availability.state.replace("_", " ")
                combo.addItem(f"{option.label} ({origin}; {state})", option.backend_id)
            combo.blockSignals(False)
        self._sync()
        names = [self.session.not_in_build_text(n) for n in self.session.not_in_build()]
        self.not_in_build.setText("Other models: " + "; ".join(names) if names else "")

    def _sync(self) -> None:
        for kind, chosen in (("camera", self.session.camera), ("daq", self.session.daq)):
            combo = self.combos[kind]
            index = combo.findData(chosen or "")
            combo.blockSignals(True)
            combo.setCurrentIndex(max(index, 0))
            combo.blockSignals(False)

    # ---- actions -------------------------------------------------------------------------------------------------
    def select(self, kind: str, backend_id: str | None) -> bool:
        """Choose a device (None: no camera yet, or DAQ 'none'); a refusal is shown in words and the choice reverts."""
        if backend_id is not None:
            self.show_card(backend_id)
        try:
            if kind == "camera":
                if backend_id is None:
                    return False
                self.session.choose_camera(backend_id)
            else:
                self.session.choose_daq(backend_id)
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            self._fill()  # a choice may have read the devices again
            return False
        self.refusal_box.clear_refusal()
        self._fill()
        self.devices_changed.emit()
        return True

    def show_card(self, backend_id: str) -> None:
        self._card_id = backend_id
        option = self.session.option(backend_id)
        origin = "simulated" if option.simulated else "real device"
        self.card_title.setText(f"Capability card: {option.label} ({origin}). Availability: "
                                f"{self.session.availability_text(option)}. Every ability starts UNVERIFIED and is "
                                f"verified only by a raw_data record.")
        fill_table(self.card, ["Ability", "Status", "Evidence"], self.session.capability_rows(backend_id))

    def test_devices(self) -> bool:
        try:
            found = self.session.test_devices()
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            return False
        lines = [f"{bid}: " + ", ".join(f"{k} {v}" for k, v in ident.items()) for bid, ident in found.items()]
        self.test_result.setPlainText("\n".join(lines))
        self._fill()
        if self._card_id is not None:  # the card shown is read again: a real device's card is now filled (GA-08)
            self.show_card(self._card_id)
        return True
