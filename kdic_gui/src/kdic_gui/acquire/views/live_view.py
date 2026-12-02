# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 4, live view (placeholder): the latest HDMI PREVIEW frame for aiming and focus, under a PREVIEW banner, and
the probe image's per-file check, with the probe drawn at full size (1:1) and kept for the next run's record (spec
001 FR-012, FR-015, FR-016; audit GA-09). A preview frame is never offered as an image:
"Use this preview as an image" only explains the refusal. Continuous live view, focus score and overlays arrive with
the HDMI backend; this placeholder pulls one frame per Refresh."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from kdic_gui.acquire.liveview import LivePreview, refuse_as_input
from kdic_gui.acquire.port import AcquireRefused
from kdic_gui.acquire.views.common import RefusalBox, wrapped


def _pixmap(pixels) -> QPixmap | None:
    """A grey 8-bit 2-D array as a pixmap (display only); anything else is not drawn."""
    shape, dtype = getattr(pixels, "shape", None), getattr(pixels, "dtype", None)
    if shape is None or len(shape) != 2 or str(dtype) != "uint8":
        return None
    h, w = shape
    image = QImage(bytes(pixels.tobytes()), w, h, w, QImage.Format.Format_Grayscale8)
    return QPixmap.fromImage(image.copy())


class LiveView(QWidget):
    def __init__(self, session, worker, form_source: Callable, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("acquire_live")
        self.session, self.worker, self.form_source = session, worker, form_source
        self.preview = LivePreview()
        layout = QVBoxLayout(self)
        self.banner = wrapped(self.preview.banner(), "preview_banner")
        self.banner.setStyleSheet("font-weight:bold; border:2px dashed #664d03; padding:4px;")
        layout.addWidget(self.banner)
        self.image = QLabel("Live view is off: choose a camera, then press Refresh.")
        self.image.setObjectName("live_image")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumSize(320, 240)
        layout.addWidget(self.image, 1)
        self.stamp = wrapped("", "live_stamp")
        layout.addWidget(self.stamp)
        row = QHBoxLayout()
        for name, text, slot in (("live_refresh", "Refresh", self.refresh),
                                 ("probe", "Take probe image (not part of the series)", self.take_probe),
                                 ("use_preview", "Use this preview as an image...", self.use_as_input)):
            button = QPushButton(text)
            button.setObjectName(name)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        self.refusal_box = RefusalBox(self)
        layout.addWidget(self.refusal_box)
        self.probe_result = wrapped("", "probe_result")
        layout.addWidget(self.probe_result)
        self.probe_view = QLabel("The probe image is shown here at full size (1:1; scroll to look at focus).")
        self.probe_view.setObjectName("probe_view")
        self.probe_view.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        probe_scroll = QScrollArea()  # the probe at full size, never scaled (audit GA-09; FR-016)
        probe_scroll.setObjectName("probe_scroll")
        probe_scroll.setWidget(self.probe_view)
        probe_scroll.setWidgetResizable(True)
        probe_scroll.setMinimumHeight(240)
        layout.addWidget(probe_scroll, 1)
        worker.probed.connect(self._probed)
        worker.probe_refused.connect(self._probe_refused)
        worker.probe_failed.connect(self._probe_failed)

    def refresh(self) -> bool:
        if self.session.camera is None:
            self.preview.stop("live view is off: choose a camera first")
            self.image.setText(self.preview.off_reason)
            return False
        try:
            self.session.ensure_idle("Live view")
            frame = self.session.backend.live_frame(self.session.camera)
        except AcquireRefused as exc:
            self.preview.stop(exc.refusal.cause)
            self.image.setText(f"Live view is off: {exc.refusal.cause}")
            self.refusal_box.show_refusal(exc.refusal)
            return False
        if frame is None:
            self.image.setText("No live-view frame yet.")
            return False
        self.preview.update(frame)
        pixmap = _pixmap(frame.pixels)
        if pixmap is None:
            self.image.setText("PREVIEW frame received (not drawn by this placeholder).")
        else:
            self.image.setPixmap(pixmap.scaled(self.image.size(), Qt.AspectRatioMode.KeepAspectRatio))
        self.stamp.setText(f"{frame.label} from {frame.source}, host clock {frame.t_host_ns} ns")
        return True

    def has_frame(self) -> bool:
        return self.preview.frame is not None

    def use_as_input(self) -> bool:
        """Always refused: a preview never becomes a measurement image or an analysis input (FR-012)."""
        try:
            refuse_as_input(self.preview.frame, "measurement image or analysis")
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
        return False

    def take_probe(self) -> bool:
        try:
            plan = self.session.plan(self.form_source())
        except AcquireRefused as exc:
            self.refusal_box.show_refusal(exc.refusal)
            return False
        self.session.log("probe")
        started = self.worker.probe(plan)
        self.probe_result.setText("Taking a probe image..." if started else "Busy: wait for the running job.")
        return started

    def _probe_refused(self, refusal) -> None:
        self.refusal_box.show_refusal(refusal)
        self.probe_result.setText("Probe image refused: no image was taken. A probe makes no record.")

    def _probe_failed(self, message: str) -> None:
        self.refusal_box.show_message(f"The probe image stopped with an error: {message}.")
        self.probe_result.setText(f"Probe image failed: {message}. A probe makes no record; check the camera's "
                                  f"connection, then take the probe again.")

    def _probed(self, result) -> None:
        self.refusal_box.clear_refusal()
        if result.passed:
            text = f"Probe image {result.file_name}: per-file check passed. It is not part of the series."
        else:
            text = (f"Probe image {result.file_name}: per-file check FAILED ({result.rule_id}): {result.cause}. It "
                    f"cannot be a measurement image.")
        if getattr(result, "kept", False):
            text += " It is kept in the next run's record (folder probe/), never as a measurement image."
        glare = (getattr(result, "details", None) or {}).get("exposure_check")  # X2-GLARE: seen before the series
        if glare:
            text += f"\nExposure {glare['status']}: {glare['advice']}"
        note = getattr(result, "camera_note", None)  # PriorityMode 0 not answered OK (audit GA-06)
        self.probe_result.setText(f"{text}\n{note}" if note else text)
        pixmap = _pixmap(getattr(result, "preview", None))
        if pixmap is None:
            self.probe_view.setText("This probe image cannot be drawn here; open it from the run's record.")
        else:
            self.probe_view.setPixmap(pixmap)  # full size, 1:1
