# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The training project (T042; FR-004, FR-005, SC-002 as D-65a): open it with the suggested settings and ROI,
restore it, and after a training run the training check: per frame and per point the difference from the known
answer beside the predicted noise, "agrees" or "does not agree" by the frozen rule, labelled "training check: a
teaching aid, not a verification of K-DIC". Lead ruling 111 (b): Open and Restore run on the engine worker
(`model.training_open`); the window's thread shows the result."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from kdic_gui.screens.analyse.model import persist
from kdic_gui.screens.analyse.model import training as T
from kdic_gui.screens.analyse.model import training_open as TO
from kdic_gui.screens.analyse.model.project import ProjectRefused
from kdic_gui.screens.analyse.model.series import SeriesOpenRefused
from kdic_gui.screens.analyse.views.common import RefusalBox, note
from kdic_gui.screens.analyse.worker import Job

SUMMARY = ("Frame", "Converged", "Component", "Predicted n [px]", "Inside +-band", "Mean e [px]", "Std e [px]",
           "RMS e [px]", "Largest |e| [px]", "Frame verdict")
POINTS = ("x [px]", "y [px]", "e_u [px]", "e_v [px]", "u inside band", "v inside band")


class TrainingView(QWidget):
    opened = Signal(bool)           # Open training project or Restore has ended: True when the project is open

    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        self.tp = None
        self._job = None                # Open or Restore while the engine worker runs it (lead ruling 111 (b))
        self.last_restored: tuple | None = None
        screen.worker.finished.connect(self._job_done)
        screen.worker.failed.connect(self._job_failed)
        screen.worker.cancelled.connect(self._job_cancelled)
        self.outcome = None
        layout = QVBoxLayout(self)
        line = QHBoxLayout()
        open_btn, restore_btn = QPushButton("Open training project"), QPushButton("Restore training project")
        self.check_btn = QPushButton("Training check")
        self.check_btn.setEnabled(False)
        self._buttons, self._check_ready, self._locked = (open_btn, restore_btn, self.check_btn), False, False
        open_btn.clicked.connect(self.open_training)
        restore_btn.clicked.connect(self.restore)
        self.check_btn.clicked.connect(self.run_check)
        for b in (open_btn, restore_btn, self.check_btn):
            line.addWidget(b)
        line.addStretch(1)
        layout.addLayout(line)
        self.label = note("training check: a teaching aid, not a verification of K-DIC", "training_label")
        self.label.setStyleSheet("font-weight:bold;")
        layout.addWidget(self.label)
        self.status = note("Synthetic images with a known answer, made by K-DIC's training lane. Open the project, "
                           "run it with the suggested settings (step 4), then press Training check.", "training_status")
        layout.addWidget(self.status)
        self.reference_status = note("", "reference_run_status")
        layout.addWidget(self.reference_status)
        self.refusals = RefusalBox("training_refusals")
        layout.addWidget(self.refusals)
        self.verdict = note("", "training_verdict")
        self.verdict.setStyleSheet("font-size:14px; font-weight:bold;")
        layout.addWidget(self.verdict)
        self.summary = QTableWidget(0, len(SUMMARY))
        self.summary.setObjectName("training_summary")
        self.summary.setHorizontalHeaderLabels(SUMMARY)
        self.summary.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.summary, 1)
        pick = QHBoxLayout()
        self.frame_box = QComboBox()
        self.frame_box.currentIndexChanged.connect(self._fill_points)
        pick.addWidget(note("Per point, frame:"))
        pick.addWidget(self.frame_box)
        pick.addStretch(1)
        layout.addLayout(pick)
        self.points = QTableWidget(0, len(POINTS))
        self.points.setObjectName("training_points")
        self.points.setHorizontalHeaderLabels(POINTS)
        self.points.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.points, 1)
        self._report = None
        screen.run_finished.connect(self._run_finished)

    def buttons(self) -> tuple:
        return self._buttons

    def set_locked(self, locked: bool) -> None:
        """Locked while the engine worker runs a job (review round 1, RW1); the check opens after a complete run."""
        self._locked = locked
        self._buttons[0].setEnabled(not locked)
        self._buttons[1].setEnabled(not locked)
        self.check_btn.setEnabled(self._check_ready and not locked)

    # ---------------------------------------------------------------- open / restore (on the engine worker)
    def opening(self) -> bool:
        """Open training project or Restore goes: the engine worker makes, copies, reads and writes."""
        return self._job is not None

    def open_training(self) -> bool:
        """Start Open training project: False at once when refused (an engine job goes), else True; the end comes with
        `opened` (lead ruling 111 (b): the window's thread only shows the result)."""
        return self._start(False, "Opening the training project")

    def restore(self) -> bool:
        """Start Restore training project, as `open_training`; `last_restored` then names the images copied back."""
        return self._start(True, "Restoring the training project")

    def _start(self, restore: bool, what: str) -> bool:
        sc = self.screen
        if sc.refuse_if_busy(self.refusals, what):
            return False
        job = Job("open_training", TO.open_training, {
            "engine": sc.engine, "projects_root": sc.projects_root, "created_by": sc.created_by(),
            "known": sc.projects.known_paths(), "restore": restore}, "open_training")
        try:
            self._job = sc.worker.submit(job)
        except RuntimeError:                # the window closes (lead ruling 117 (a))
            return False
        self.status.setText(f"{what}: its images are copied, read and their checksums made...")
        sc.refresh_lock()
        return True

    def _job_done(self, handle, value) -> None:
        if handle is not self._job:
            return
        self._job = None
        persist.use_forms(value.forms)      # the paths compared were resolved by the worker
        try:
            self._show(value)
        finally:
            persist.use_forms({})
        self.screen.refresh_lock()
        self.opened.emit(True)

    def _show(self, value) -> None:
        sc = self.screen
        self.tp, self.last_restored = value.tp, value.restored
        sc.projects.training_opened(value.project, value.folder, value.sha256)   # no scale of other images (85 (b))
        sc.projects.say_recovered(value.project, value.recovered)               # lead ruling 133 (a)(2)
        sc.set_series(value.series)
        sc.series_view._fill()
        sc.set_settings_base(value.settings)
        with sc.projects.drawn():           # the suggested ROI is written by the worker with its images
            sc.roi_view.set_rectangle(*value.rect)
        self.refusals.clear_refusals()
        if value.restored is not None:
            self.status.setText("Restored: " + (", ".join(value.restored) if value.restored else "nothing had "
                                                "changed") + "; the suggested settings and ROI are set again.")
        else:
            self.status.setText(f"Training project open: {value.project.root}. Suggested settings and ROI set. "
                                + (f"Changed working images: {', '.join(value.changed)} (press Restore)."
                                   if value.changed else "The working images equal the shipped ones."))
        listed = sc.series_view.recovered_text.text()
        if listed:
            self.status.setText(f"{self.status.text()} {listed}")
        self.reference_status.setText(value.reference_status)

    def _job_failed(self, handle, reason: str) -> None:
        if handle is not self._job:
            return
        self._job = None
        exc = handle.error
        if isinstance(exc, (T.TrainingRefused, ProjectRefused)):
            self.refusals.show_refusals([exc.refusal])
        elif isinstance(exc, SeriesOpenRefused):
            self.refusals.show_refusals(exc.refusals)
        else:
            self.refusals.show_text(f"The training project could not be opened: {reason}.")
        self.status.setText("The training project is not open (the reasons are below).")
        self.screen.refresh_lock()
        self.opened.emit(False)

    def _job_cancelled(self, handle) -> None:
        if handle is self._job:
            self._job = None
            self.screen.refresh_lock()
            self.opened.emit(False)

    # ---------------------------------------------------------------- the check
    def _run_finished(self, outcome) -> None:
        proj = self.screen.session.project
        self.outcome = outcome
        self._check_ready = outcome.state == "complete" and proj is not None and proj.kind == "training"
        self.check_btn.setEnabled(self._check_ready and not self._locked)

    def run_check(self) -> dict | None:
        o = self.outcome
        if self.tp is None or o is None or o.state != "complete":
            return None
        if self.screen.refuse_if_busy(self.refusals, "The training check"):
            return None
        try:
            out = T.check(self.tp, o.result, o.spec.settings, [p.name for p in o.spec.images])
        except T.TrainingRefused as exc:
            self.refusals.show_refusals([exc.refusal])
            return None
        self.refusals.clear_refusals()
        if not out.applies:
            self.verdict.setText("The training check covers the suggested settings only; these differ: "
                                 + ", ".join(out.mismatches) + ". Open the training project again to reset them.")
            return None
        self._report = out.report
        self.verdict.setText(f"Training check: {out.report['verdict']} ({out.label}). "
                             f"Uncertainty: {out.report['uncertainty_label']}.")
        self._fill_summary(out.report)
        return out.report

    def _fill_summary(self, report: dict) -> None:
        rows = []
        for k, fr in report["frames"].items():
            conv = f"{fr['converged']} of {fr['points']} ({100 * fr['converged_fraction']:.1f} %)"
            for comp in ("u", "v"):
                c = fr[comp]
                rows.append((str(k), conv, comp, f"{c['n_px']:.4g}", f"{100 * c['fraction_inside']:.1f} %",
                             f"{c['mean_error_px']:.5f}", f"{c['std_error_px']:.5f}", f"{c['rms_error_px']:.5f}",
                             f"{c['max_abs_error_px']:.5f}", fr["verdict"] + ("" if not fr["reasons"] else
                                                                              ": " + "; ".join(fr["reasons"]))))
        self.summary.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                self.summary.setItem(r, c, QTableWidgetItem(text))
        self.frame_box.blockSignals(True)
        self.frame_box.clear()
        self.frame_box.addItems([str(k) for k in report["frames"]])
        self.frame_box.blockSignals(False)
        self._fill_points()

    def _fill_points(self) -> None:
        if self._report is None or self.frame_box.currentIndex() < 0:
            return
        fr = self._report["frames"][int(self.frame_box.currentText())]
        pp = fr["per_point"]
        cols = (pp["x"], pp["y"], pp["u_error_px"], pp["v_error_px"], pp["u_inside"], pp["v_inside"])
        self.points.setRowCount(len(pp["x"]))
        for r in range(len(pp["x"])):
            for c, arr in enumerate(cols):
                v = arr[r]
                text = ("yes" if v else "no") if c >= 4 else (f"{v:.1f}" if c < 2 else f"{v:.5f}")
                self.points.setItem(r, c, QTableWidgetItem(text))
