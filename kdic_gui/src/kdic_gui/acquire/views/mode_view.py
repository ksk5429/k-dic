# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 1, the mode: Training (simulated camera and DAQ) or Lab hardware, offered first and switchable later
(spec 001 Story 1 scenario 1, FR-005, FR-006); below them this PC's Lab records folder line and its Set lab records
folder button, which show and set the folder by the core's `root show` and `root set` code with its refusals (D-105b;
ROOTS round 3: an installed copy without the kdic-acquire command sets its folder here)."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from kdic_gui.acquire.port import AcquireRefused
from kdic_gui.acquire.texts import MODE_BANNERS, MODE_NAMES, OR_COMMAND, ROOT_BUTTON, mode_banner, route
from kdic_gui.acquire.views.common import RefusalBox, wrapped

INTRO = ("Choose how to acquire. Training uses a simulated camera and DAQ, touches no hardware and writes its records "
         "to a training folder, never into the lab records folder. Lab hardware uses the real camera and DAQ and "
         "writes write-once records into this PC's lab records folder (named by the acquisition core; set once per "
         f"PC with {ROOT_BUTTON} below{OR_COMMAND}). You can switch later; switching clears the device choice.")
ROOT_TITLE = "This PC's lab records folder (Lab hardware only; Training never uses it):"


class ModeView(QWidget):
    mode_chosen = Signal(str)
    root_changed = Signal()

    def __init__(self, session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("acquire_mode")
        self.session = session
        layout = QVBoxLayout(self)
        layout.addWidget(wrapped(route(INTRO, session.backend), "mode_intro"))
        row = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        for mode in session.mode_choices():
            button = QPushButton(MODE_NAMES[mode])
            button.setObjectName(f"mode_{mode}")
            button.setCheckable(True)
            button.clicked.connect(lambda _=False, m=mode: self.choose(m))
            self.buttons[mode] = button
            row.addWidget(button)
        layout.addLayout(row)
        self.state = wrapped(MODE_BANNERS[None], "mode_state")
        layout.addWidget(self.state)
        layout.addWidget(wrapped(ROOT_TITLE, "mode_root_title"))
        self.root_line = wrapped("", "mode_root_line")
        layout.addWidget(self.root_line)
        self.root_button = QPushButton(ROOT_BUTTON)
        self.root_button.setObjectName("mode_set_root")
        self.root_button.clicked.connect(lambda _=False: self.set_root(self.pick_folder()))
        layout.addWidget(self.root_button)
        self.root_done = wrapped("", "mode_root_done")
        layout.addWidget(self.root_done)
        self.refusal_box = RefusalBox(self)
        layout.addWidget(self.refusal_box)
        layout.addStretch(1)
        self.pick_folder = self._pick_folder
        self.show_root()

    def _pick_folder(self) -> str | None:
        folder = QFileDialog.getExistingDirectory(self, ROOT_BUTTON)
        return folder or None

    def show_root(self) -> None:
        """The Lab records folder line: the core's root show lines, or its refusal in words (no core in this build)."""
        try:
            lines, _usable = self.session.backend.lab_root_lines()
        except AcquireRefused as exc:
            r = exc.refusal
            self.root_line.setText(f"REFUSED {r.rule_id}: {r.cause} Fix: {r.fix}")
            self.root_button.setEnabled(False)
            return
        self.root_line.setText("\n".join(lines))

    def set_root(self, folder: str | None) -> bool:
        """Set this PC's lab records folder to `folder` by the core's root set (None: the choice was cancelled)."""
        if folder is None:
            return False
        try:
            done = self.session.backend.set_lab_root(folder)
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            return False
        self.refusal_box.clear_refusal()
        self.root_done.setText("\n".join(done))
        self.show_root()
        if self.session.mode is not None:
            self.state.setText(f"Mode: {MODE_NAMES[self.session.mode]}. "
                               f"{mode_banner(self.session.mode, self.session.backend)}")
        self.root_changed.emit()
        return True

    def choose(self, mode: str) -> bool:
        try:
            self.session.choose_mode(mode)
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            return False
        self.refusal_box.clear_refusal()
        for m, button in self.buttons.items():
            button.setChecked(m == mode)
        self.state.setText(f"Mode: {MODE_NAMES[mode]}. {mode_banner(mode, self.session.backend)}")
        self.mode_chosen.emit(mode)
        return True
