# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Acquire screen: the label and the mode on top, then six steps (Mode, Devices, Plan and check, Live view, Run,
Record). Steps open in order: Devices after a mode, Plan, Live view and Run after a camera."""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QScrollArea, QTabWidget, QVBoxLayout, QWidget

from kdic_gui.acquire.session import AcquireSession
from kdic_gui.acquire.texts import DEV_FAKE, NO_CORE, mode_banner
from kdic_gui.acquire.views.devices_view import DevicesView
from kdic_gui.acquire.views.live_view import LiveView
from kdic_gui.acquire.views.mode_view import ModeView
from kdic_gui.acquire.views.plan_view import PlanView
from kdic_gui.acquire.views.record_view import RecordView
from kdic_gui.acquire.views.run_view import RunView

STEP_TITLES = ("1 Mode", "2 Devices", "3 Plan and check", "4 Live view", "5 Run", "6 Record")


class AcquireScreen(QWidget):
    def __init__(self, context, backend, parent: QWidget | None = None, request=None, analyse_roi=None) -> None:
        super().__init__(parent)
        self.setObjectName("screen_acquire")
        self.context = context
        self.session = AcquireSession(backend, release_label=context.label)
        if analyse_roi is not None:  # ACQ-GUI a: the Analyse tab's region of interest, read when a plan is made
            self.session.analyse_roi = analyse_roi
        layout = QVBoxLayout(self)
        self.header = QLabel()
        self.header.setObjectName("acquire_header")
        self.header.setWordWrap(True)
        self.header.setStyleSheet("font-weight:bold; padding:4px;")
        layout.addWidget(self.header)
        self.steps = QTabWidget(self)
        self.steps.setObjectName("acquire_steps")
        layout.addWidget(self.steps)
        self.mode_view = ModeView(self.session)
        self.devices_view = DevicesView(self.session)
        self.plan_view = PlanView(self.session)
        self.run_view = RunView(self.session, self.plan_view.form)
        self.live_view = LiveView(self.session, self.run_view.worker, self.plan_view.form)
        self.record_view = RecordView(backend, context.label, request)
        self.views = (self.mode_view, self.devices_view, self.plan_view, self.live_view, self.run_view,
                      self.record_view)
        for title, view in zip(STEP_TITLES, self.views):
            scroll = QScrollArea()  # every step scrolls, so the screen fits 1366 x 768 at 150 % (spec 002 SC-010)
            scroll.setWidgetResizable(True)
            scroll.setWidget(view)
            self.steps.addTab(scroll, title)
        self.mode_view.mode_chosen.connect(self._mode_chosen)
        self.mode_view.root_changed.connect(self._root_changed)
        self.devices_view.devices_changed.connect(self._devices_changed)
        self.plan_view.checked.connect(lambda _ok: self.run_view.refresh())  # the banner's clock tie (audit GA-04)
        self.run_view.record_ready.connect(self._record_ready)
        self.run_view.worker.busy_changed.connect(self._lock)
        self._update()

    def _update(self) -> None:
        s = self.session
        parts = [self.context.label, mode_banner(s.mode, s.backend)]
        if getattr(s.backend, "dev_only", False):
            parts.append(DEV_FAKE)
        if getattr(s.backend, "core_missing", False):
            parts.append(NO_CORE)
        self.header.setText("  |  ".join(parts))
        for index, enabled in ((1, s.mode is not None), (2, s.camera is not None), (3, s.camera is not None),
                               (4, s.camera is not None)):
            self.steps.setTabEnabled(index, enabled)
        self.run_view.refresh()

    def _lock(self, busy: bool) -> None:
        """While a run or a probe goes, Mode, Devices, Plan and Live view are locked (review round 1, RG3)."""
        self.session.busy = busy
        for view in (self.mode_view, self.devices_view, self.plan_view, self.live_view):
            view.setEnabled(not busy)

    def _mode_chosen(self, _mode: str) -> None:
        self.devices_view.refresh()
        self.plan_view.refresh()
        self._update()
        self.show_step(self.devices_view)

    def _root_changed(self) -> None:
        """A new lab records folder: an earlier check named the old one, so the plan view asks for a new check."""
        self.plan_view.refresh()
        self._update()

    def _devices_changed(self) -> None:
        self.plan_view.refresh()
        self._update()

    def _record_ready(self, path) -> None:
        self.record_view.show_record(path)
        self.show_step(self.record_view)

    def show_step(self, view) -> None:
        self.steps.setCurrentIndex(self.views.index(view))

    def current_step(self):
        return self.views[self.steps.currentIndex()]

    def header_text(self) -> str:
        return self.header.text()

    def shutdown(self, timeout_s: float = 2.0) -> bool:
        """Stop a running acquisition (sealed after a complete step, else incomplete) and end the worker thread."""
        return self.run_view.shutdown(timeout_s)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        self.shutdown()
        super().closeEvent(event)
