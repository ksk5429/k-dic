# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 6, export and report (T077, T078; FR-024 to FR-029): CSV, NPZ and HDF5 into the project (and a CSV in the
units shown on Results, its units recorded in its metadata, LR1.0 P4), the engine's GPG
report with its "N/A" and "not provided" reasons, Save report into the project, a refused report shown as a
refusal. "Re-create this run" (deferrable item 4) runs `kdic.replay_run` on the worker; `k-dic run --replay` stays.
"Make figures" (spec 004 Story 4, FR-045) runs `kdic.make_figures` on the worker into `<project>/figures/<run>/`.
Export and Save report run on the worker too (G06, SC-010): `exported` and `report_saved` give what they wrote, and
the one-job rule holds while they go. The verification status above the report follows FR-026 (D-109b)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

import kdic_gui
from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model import figures as F
from kdic_gui.screens.analyse.model import floor_record
from kdic_gui.screens.analyse.model import verification as V
from kdic_gui.screens.analyse.model.exports import FORMATS, report_and_save, write_exports
from kdic_gui.screens.analyse.views.common import RefusalBox, label_line, note
from kdic_gui.screens.analyse.views.export_notes import ExportNotes
from kdic_gui.screens.analyse.worker import Job

STATUS_READING = "Verification status: reading this build's verification record ..."


class ExportView(QWidget):
    exported = Signal(object)         # the written paths of one Export press (G06: on the worker)
    report_saved = Signal(object)     # the saved report's path

    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        layout = QVBoxLayout(self)
        layout.addWidget(label_line(kdic_gui.LABEL))
        line = QHBoxLayout()
        self.boxes = {fmt: QCheckBox(fmt.upper()) for fmt in FORMATS}
        self.shown_box = QCheckBox("CSV in the units shown on Results")
        for box in (*self.boxes.values(), self.shown_box):
            box.setChecked(True)
            line.addWidget(box)
        export_btn, save_btn = QPushButton("Export"), QPushButton("Save report")
        export_btn.clicked.connect(lambda: self.export(tuple(f for f, b in self.boxes.items() if b.isChecked()),
                                                       shown=self.shown_box.isChecked()))
        save_btn.clicked.connect(self.save_report)
        recreate_btn = QPushButton("Re-create this run")
        recreate_btn.clicked.connect(self.recreate)
        figures_btn = QPushButton("Make figures")
        figures_btn.setObjectName("make_figures")
        figures_btn.clicked.connect(self.make_figures)
        self._buttons = (export_btn, save_btn, recreate_btn, figures_btn)
        for b in self._buttons:
            line.addWidget(b)
        self.cancel_figures_btn = QPushButton("Cancel figures")
        self.cancel_figures_btn.setObjectName("cancel_figures")
        self.cancel_figures_btn.setEnabled(False)
        self.cancel_figures_btn.clicked.connect(self.cancel_figures)
        line.addWidget(self.cancel_figures_btn)
        line.addStretch(1)
        layout.addLayout(line)
        self.written = note("No export yet.", "written_files")
        layout.addWidget(self.written)
        self.refusals = RefusalBox("export_refusals")
        layout.addWidget(self.refusals)
        self.recreate_text = note("", "recreate_text")
        layout.addWidget(self.recreate_text)
        self.figures_text = note("", "figures_text")
        layout.addWidget(self.figures_text)
        self._replay = None
        self._figures = None
        self._export = self._saving = self._export_units = None
        screen.worker.finished.connect(self._replayed)
        screen.worker.failed.connect(self._replay_failed)
        screen.worker.cancelled.connect(self._replay_cancelled)
        screen.worker.finished.connect(self._figures_done)
        screen.worker.failed.connect(self._figures_failed)
        screen.worker.cancelled.connect(self._figures_cancelled)
        screen.worker.finished.connect(self._exported)
        screen.worker.finished.connect(self._report_saved)
        screen.worker.failed.connect(self._write_failed)
        screen.worker.cancelled.connect(self._write_cancelled)
        layout.addWidget(note("Re-create a run from its report with the command line: k-dic run --replay <run folder> "
                              "--out <new folder> (it checks every image's checksum first)."))
        self.verification = note("", "verification_status")       # FR-026 (D-109b), T073; set with a complete run
        layout.addWidget(self.verification)
        self.report = QPlainTextEdit()
        self.report.setObjectName("report_text")
        self.report.setReadOnly(True)
        layout.addWidget(self.report, 1)
        self._report: str | None = None
        self._status: str | None = None
        self._status_job = None
        self._complete = False
        self.notes = ExportNotes(self)      # the floor and units notes above the report (views/export_notes.py)
        screen.worker.finished.connect(self._status_read)
        screen.worker.failed.connect(self._status_failed)
        screen.run_finished.connect(self._outcome)

    def _outcome(self, outcome) -> None:
        self._report = outcome.report if outcome.state == "complete" else None
        if outcome.state != "complete":
            self.report.setPlainText(f"No report: the run is {outcome.state}.")
        elif outcome.report is None:
            self.report.setPlainText("No report: " + ("; ".join(outcome.notes) or "the engine gave none."))
        else:
            self.report.setPlainText(outcome.report)
        self._complete = outcome.state == "complete"
        if not self._complete:
            self.verification.setText("")
        elif self._status is not None:
            self.verification.setText(self._status)
        else:
            self.verification.setText(STATUS_READING)
            if self._status_job is None:
                try:
                    self._status_job = self.screen.worker.submit(Job("verification", V.status_text,
                                                                     {"engine": self.screen.engine}, "verification"))
                except RuntimeError as exc:     # the window closed during the run (lead ruling 117 (a))
                    self.verification.setText(f"Verification status: not read: {exc}.")

    # The build's verification status is read once per session on the worker: verify_show hashes the packages
    # (about 0.8 s), more than SC-010 allows the GUI thread (T056 on the real engine).
    def _status_read(self, handle, value) -> None:
        if handle is self._status_job:
            self._status_job, self._status = None, value
            self.verification.setText(value if self._complete else "")

    def _status_failed(self, handle, reason: str) -> None:
        if handle is self._status_job:
            self._status_job = None
            exc = handle.error
            self.verification.setText(f"Verification status: {exc if exc is not None else reason}.")

    def buttons(self) -> tuple:
        return self._buttons

    def set_locked(self, locked: bool) -> None:
        for b in self._buttons:
            b.setEnabled(not locked)

    def replaying(self) -> bool:
        return self._replay is not None

    def _done(self, what: str):
        if self.screen.refuse_if_busy(self.refusals, what):
            return None
        o = self.screen.session.outcome
        if o is None or o.state != "complete":
            self.refusals.show_refusals([R.own("export and report need a complete run",
                                               "there is no complete run in this session.",
                                               "Run the analysis to the end (step 4).", "Then export.")])
            return None
        return o

    def _shown_args(self, o) -> dict:
        """What the file in the shown units needs from Results (LR1.0 P4, P5), taken on the GUI thread: the fields,
        the units, the colour maps, modes and limits, and the run's labels and settings_id."""
        rv = self.screen.results_view
        if rv.fields is None:
            raise ValueError("no results are shown yet, so there are no shown units to export")
        return {"fields": rv.fields, "units": rv.units, "labels": o.spec.labels,
                "settings_id": o.spec.settings.settings_id, "extra": rv.colour_lines()}

    # ---------------------------------------------------------------- export and Save report, on the worker (G06)
    def exporting(self) -> bool:
        return self._export is not None or self._saving is not None

    def export(self, formats, *, shown: bool = False) -> bool:
        """Start the export on the engine worker; `exported` gives the written paths. False when refused."""
        o = self._done("Export")
        if o is None:
            return False
        try:
            self.screen.engine.get("export_result")
            shown_args = self._shown_args(o) if shown else None
        except EngineUnavailable as exc:
            self.refusals.show_refusals([R.unavailable(exc)])
            return False
        except ValueError as exc:
            self.refusals.show_refusals(R.from_exception(exc))
            return False
        self.refusals.clear_refusals()
        self._export_units = shown_args["units"] if shown else None
        self.written.setText(f"Exporting {o.run_dir.name} ...")
        self._export = self.screen.worker.submit(Job(
            "export", write_exports, {"engine": self.screen.engine, "project": self.screen.session.project,
                                      "outcome": o, "formats": tuple(formats), "shown": shown_args}, "export"))
        self.screen.refresh_lock()
        return True

    def _exported(self, handle, paths) -> None:
        if handle is not self._export:
            return
        self._export = None
        self.screen.refresh_lock()
        text = "Written: " + "; ".join(str(p) for p in paths)
        if self._export_units is not None:
            u = self._export_units
            text += (f". The last file is in the units shown on Results ({u.length}, {u.strain}); the engine's files "
                     "keep px and 1.")
        self.written.setText(text)
        self.exported.emit(paths)

    def report_text(self) -> str:
        return self._report or ""

    def save_report(self) -> bool:
        """Start Save report on the engine worker (the engine's report first when the run brought none);
        `report_saved` gives the file. False when refused."""
        o = self._done("Save report")
        if o is None:
            return False
        try:
            call = self.screen.engine.get("report_run") if self._report is None else None
        except EngineUnavailable as exc:
            self.refusals.show_refusals([R.unavailable(exc)])
            return False
        self.written.setText(f"Saving the report of {o.run_dir.name} ...")
        self._saving = self.screen.worker.submit(Job(
            "save_report", report_and_save, {"report_run": call, "project": self.screen.session.project,
                                             "run_dir": o.run_dir, "text": self._report,
                                             "floor": getattr(o, "floor_dir", None),
                                             "preamble": floor_record.note(o)}, "save_report"))
        self.screen.refresh_lock()
        return True

    def _report_saved(self, handle, value) -> None:
        if handle is not self._saving:
            return
        self._saving = None
        self.screen.refresh_lock()
        text, path = value
        if self._report is None:
            self._report = text
            self.report.setPlainText(text)
        self.written.setText(f"Report saved: {path}")
        self.report_saved.emit(path)

    def _write_failed(self, handle, reason: str) -> None:
        if handle is not self._export and handle is not self._saving:
            return
        what = "Export" if handle is self._export else "Save report"
        self._export = None if handle is self._export else self._export
        self._saving = None if handle is self._saving else self._saving
        self.screen.refresh_lock()
        exc = handle.error
        if isinstance(exc, EngineUnavailable):
            self.refusals.show_refusals([R.unavailable(exc)])
        elif isinstance(exc, (ValueError, OSError, self.screen.engine.exception("RefusedError"))):
            self.refusals.show_refusals(R.from_exception(exc))
        self.written.setText(f"{what} failed: {reason}")

    def _write_cancelled(self, handle) -> None:
        if handle is self._export or handle is self._saving:
            self._write_failed(handle, "cancelled before it started")

    # ---------------------------------------------------------------- re-create (deferrable item 4)
    def recreate(self) -> bool:
        o = self._done("Re-create this run")
        if o is None:
            return False
        try:
            call = self.screen.engine.get("replay_run")
        except EngineUnavailable as exc:
            self.refusals.show_refusals([R.unavailable(exc)])
            return False
        # the new folder's name is a listing of the project's runs: the worker's, as at the Run press (SC-010; lead
        # ruling 97 (d)(4)); the replay follows it on the worker
        self._replay_call, self._replay_from = call, o.run_dir
        self.recreate_text.setText(f"Re-creating {o.run_dir.name}: naming its new run folder...")
        self._replay = self.screen.worker.submit(Job("replay_folder", self.screen.session.project.new_run_dir, {},
                                                     "replay_folder"))
        self.screen.refresh_lock()
        return True

    def _replay_named(self, out) -> None:
        source = self._replay_from
        self.recreate_text.setText(f"Re-creating {source.name} into {out.name}: every image's checksum is checked "
                                   "first...")
        try:
            self._replay = self.screen.worker.submit(Job("replay", self._replay_call, {"run_dir": source, "out": out},
                                                         "replay"))
        except RuntimeError as exc:         # the worker is shut down (the window closes): nothing more runs
            self._replay_failed(self._replay, str(exc))

    def _replay_ended(self) -> None:
        self._replay = None
        self.screen.refresh_lock()

    def _replayed(self, handle, value) -> None:
        if handle is not self._replay:
            return
        if handle.job.kind == "replay_folder":
            self._replay_named(value)
            return
        self._replay_ended()
        if value.missing_or_changed:
            self.recreate_text.setText("Re-creation stopped: these images are missing or their checksum differs: "
                                       + ", ".join(value.missing_or_changed) + ".")
        elif value.identical:
            self.recreate_text.setText("Re-created: identical, the same numbers at 100 % of points.")
        else:
            self.recreate_text.setText("Re-created, but the numbers differ in: " + ", ".join(value.differing) + ".")

    def _replay_failed(self, handle, reason: str) -> None:
        if handle is self._replay:
            self._replay_ended()
            self.recreate_text.setText(f"Re-creation failed: {reason}")

    def _replay_cancelled(self, handle) -> None:
        if handle is self._replay:
            self._replay_ended()
            self.recreate_text.setText("Re-creation cancelled; its folder is not complete.")

    # ---------------------------------------------------------------- make figures (spec 004 Story 4, FR-045)
    def figuring(self) -> bool:
        return self._figures is not None

    def make_figures(self) -> bool:
        o = self._done("Make figures")
        if o is None:
            return False
        if self.screen.session.project is None:
            self.refusals.show_refusals([R.own("figures go into the project's figures folder",
                                               "no project is open in this session.", "Open or create a project.",
                                               "Then press Make figures again.")])
            return False
        floor = F.floor_refusal(o)
        if floor is not None:
            self.refusals.show_refusals([floor])
            self.figures_text.setText("No figures were written.")
            return False
        try:
            call = F.figures_call(self.screen.engine)
        except EngineUnavailable as exc:
            self.refusals.show_refusals([R.unavailable(exc)])
            return False
        self.refusals.clear_refusals()
        out = F.figures_dir(self.screen.session.project, o.run_dir)
        self._figures_run = o.run_dir
        units, self._figures_said = F.figure_units(o, self.screen.results_view.units.length)
        self.figures_text.setText(f"Making figures of {Path(o.run_dir).name} into figures/{out.name} ...")
        self._figures = self.screen.worker.submit(Job("figures", call, {"run_dir": o.run_dir, "out": out,
                                                                        "floor_run": None, "units": units}, "figures"))
        self.cancel_figures_btn.setEnabled(True)
        self.screen.refresh_lock()
        return True

    def cancel_figures(self) -> None:
        if self._figures is not None:
            self.screen.worker.cancel(self._figures)

    def _figures_ended(self) -> None:
        self._figures = None
        self.cancel_figures_btn.setEnabled(False)
        self.screen.refresh_lock()

    def _figures_done(self, handle, value) -> None:
        if handle is not self._figures:
            return
        self._figures_ended()
        if value.refused is not None:
            self.refusals.show_refusals(R.from_exception(value.refused))
            self.figures_text.setText("No figures were written.")
            return
        project = self.screen.session.project
        F.log_figures(project, self._figures_run, value.figure_set)
        self.figures_text.setText(F.written_text(project, value.figure_set) + self._figures_said)

    def _figures_failed(self, handle, reason: str) -> None:
        if handle is not self._figures:
            return
        self._figures_ended()
        if handle.cancel.is_set():
            self.figures_text.setText("Figures cancelled; the figures folder is not complete (it has no manifest).")
        else:
            self.figures_text.setText(f"Figures failed: {reason}")

    def _figures_cancelled(self, handle) -> None:
        if handle is self._figures:
            self._figures_ended()
            self.figures_text.setText("Figures cancelled; the figures folder is not complete (it has no manifest).")
