# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 6, the record: sealed ("checksums OK", the folder, the file count, a checked copy to a second disk, Analyse
this record) or incomplete (never shown as complete; each image received, safely saved or lost; the recovery checksum
list written over the files present), or damaged, naming the files (spec 001 FR-029 to FR-032, Story 2 scenarios 3
and 4; contract gui_shell_and_worker.md §2)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from kdic_gui.acquire.port import AcquireRefused
from kdic_gui.acquire.record_model import analyse_this_record, handoff_request, summarise
from kdic_gui.acquire.texts import ANALYSE, NO_ANALYSIS
from kdic_gui.acquire.views.common import RefusalBox, fill_table, read_only_table, wrapped

# "Image notes": each image's own labels, e.g. the power-gate statement (lead ruling 87 (c) GR2-3)
COLUMNS = ["Image", "Received from the camera", "Safely on disk", "Status", "Reason", "Image notes"]


class RecordView(QWidget):
    def __init__(self, backend, label: str, request: Callable | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("acquire_record")
        self.backend, self.label = backend, label
        self._request = request
        self.summary = None
        layout = QVBoxLayout(self)
        self.headline = wrapped("No record yet. A run ends here; Open a record shows any record folder.", "headline")
        self.headline.setStyleSheet("font-weight:bold;")
        layout.addWidget(self.headline)
        self.details = wrapped("", "record_details")
        layout.addWidget(self.details)
        row = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        for name, text, slot in (("open_record", "Open a record...", self._ask_open),
                                 ("open_folder", "Open folder", self.open_folder),
                                 ("copy_path", "Copy path", self.copy_path),
                                 ("copy_second", "Copy to second disk (checksum-checked)...", self._ask_copy),
                                 ("analyse", ANALYSE, self.analyse)):
            button = QPushButton(text)
            button.setObjectName(name)
            button.clicked.connect(slot)
            self.buttons[name] = button
            row.addWidget(button)
        self.analyse_button = self.buttons["analyse"]
        layout.addLayout(row)
        self.refusal_box = RefusalBox(self)
        layout.addWidget(self.refusal_box)
        self.message = wrapped("", "record_message")
        layout.addWidget(self.message)
        self.images = read_only_table("record_images", self)
        layout.addWidget(self.images, 1)
        self.recovery = QPlainTextEdit()
        self.recovery.setObjectName("recovery_list")
        self.recovery.setReadOnly(True)
        self.recovery.setMaximumHeight(140)
        layout.addWidget(self.recovery)
        self._enable()

    def request(self) -> Callable | None:
        return self._request if self._request is not None else handoff_request()

    def _enable(self) -> None:
        state = self.summary.status.state if self.summary else None
        for name in ("open_folder", "copy_path"):
            self.buttons[name].setEnabled(self.summary is not None)
        self.buttons["copy_second"].setEnabled(state == "sealed")
        self.analyse_button.setEnabled(state == "sealed")
        self.analyse_button.setText(ANALYSE if self.request() is not None else NO_ANALYSIS)

    def show_record(self, path) -> bool:
        self.refusal_box.clear_refusal()
        self.message.setText("")
        try:
            self.summary = summarise(self.backend, Path(path))
        except AcquireRefused as exc:
            self.summary = None
            self.refusal_box.show_refusal(exc.refusal)
            self.headline.setText(f"Not opened: {path} (the refusal below says why).")   # no earlier record stays
            # on the screen with its buttons (audit GACQ-4)
            self.details.setText("")
            fill_table(self.images, COLUMNS, [])
            self.recovery.setVisible(False)
            self._enable()
            return False
        s = self.summary
        self.headline.setText(s.headline)
        self.details.setText("\n".join([f"Label: {self.label}"] + s.detail_lines()))
        fill_table(self.images, COLUMNS, [(r.file_name, r.received, r.saved, r.words, r.reason or "",
                                           "; ".join(r.notes)) for r in s.images])
        self.recovery.setPlainText("\n".join(s.recovery_lines()))
        self.recovery.setVisible(bool(s.recovery_lines()))
        self._enable()
        return True

    def open_folder(self) -> None:
        if self.summary is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.summary.path)))

    def copy_path(self) -> None:
        if self.summary is not None:
            QGuiApplication.clipboard().setText(str(self.summary.path))
            self.message.setText(f"Path copied: {self.summary.path}")

    def copy_to(self, target_root) -> bool:
        try:
            result = self.backend.copy_record(self.summary.path, Path(target_root))
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            return False
        except OSError as exc:
            self.message.setText(f"The copy failed: {exc}. The original record is unchanged.")
            return False
        words = "checksums OK" if result.checksums_ok else "CHECKSUMS DIFFER: " + "; ".join(result.problems)
        self.message.setText(f"Copied to {result.target}: {result.n_files} files, {words}.")
        return result.checksums_ok

    def analyse(self) -> str:
        try:
            text = analyse_this_record(self.summary, self.request())
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            return exc.refusal.text()
        self.message.setText(text)
        if text == NO_ANALYSIS:
            self.analyse_button.setText(NO_ANALYSIS)
        return text

    def _ask_open(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open a record folder")
        if folder:
            self.show_record(folder)

    def _ask_copy(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Second disk: choose the folder to copy the record into")
        if folder:
            self.copy_to(folder)
