# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Analyse screen: header with the labels, the project bar and the steps (T030; FR-002, FR-003, FR-011).

It owns the session (project, series, ROI, scale, settings form, static images, last run), the one engine worker
and the run pipeline, and receives "Analyse this record" from Acquire (`kdic_gui.handoff`), then brings its own tab
forward through the main window's tab widget named "screens" (contract §2), also when the record is refused, so that
the refusal is seen (review round 1, RG4).

While the engine worker is busy (a run or a re-creation), the inputs (steps 1 to 3), export, report and the training
project are locked, in the widgets and in their entry points, so that no engine call starts on the GUI thread beside
the worker's (spike C4) and nothing a running job uses changes under it (review round 1, RB1, RW1); a record handed
off meanwhile opens when the job ends.
"""
from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QScrollArea, QTabWidget, QVBoxLayout, QWidget

import kdic_gui
from kdic_gui import handoff
from kdic_gui.screens.analyse import backend
from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model import e5, floor_record
from kdic_gui.screens.analyse.model.e5 import DEMO_LABEL
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.project import Project
from kdic_gui.screens.analyse.model.scale import ScaleInput
from kdic_gui.screens.analyse.model.settings_form import SettingsForm
from kdic_gui.screens.analyse.pipeline import RunPipeline
from kdic_gui.screens.analyse.views.common import note
from kdic_gui.screens.analyse.views import last_folder
from kdic_gui.screens.analyse.views.project_io import ProjectIO
from kdic_gui.screens.analyse.views.roi_mask import MaskCache
from kdic_gui.screens.analyse.worker import EngineWorker, Job

NO_PROJECT = "Project: none yet (opening images makes one)"
CLOSE_WAIT_S = 2.0      # the close waits at most this long for a running engine job (contract §3)

@dataclass
class Session:
    form: SettingsForm
    project: Project | None = None
    series: object = None
    roi: object = None
    scale: ScaleInput = field(default_factory=ScaleInput)
    statics: list[str] = field(default_factory=list)
    outcome: object = None
    training: object = None


def default_projects_root() -> Path:
    """KDIC_GUI_PROJECTS, else Documents\\K-DIC projects (nothing is written until a project is made)."""
    if os.environ.get("KDIC_GUI_PROJECTS"):
        return Path(os.environ["KDIC_GUI_PROJECTS"])
    docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    return Path(docs or Path.home()) / "K-DIC projects"


class AnalyseScreen(QWidget):
    series_changed = Signal()
    settings_changed = Signal()
    run_finished = Signal(object)
    _handoff_request = Signal(object)

    def __init__(self, context, *, engine=None, verifier=None, projects_root=None) -> None:
        super().__init__()
        self.setObjectName("screen_analyse")
        self.context = context
        self.engine = engine if engine is not None else backend.default_engine()
        self.verifier = verifier if verifier is not None else backend.default_verifier()
        self.projects_root = Path(projects_root) if projects_root else default_projects_root()
        self.session = Session(SettingsForm(self.engine))
        self.projects = ProjectIO(self)     # the scale and settings sections, Open project... (LR1.0 P7)
        self._masks = MaskCache()           # the mask image of an ROI with holes (RQ7a item 3)
        self.worker = EngineWorker(self)
        # the last folder (and the INI fallback's QSettings) read once on the worker (lead ruling 111 (b))
        self.worker.submit(Job("last_folder", last_folder.prefetch, {}, "last_folder"))
        self.pipeline = RunPipeline(self.engine, self.worker, self)
        self._pending_record: Path | None = None
        self._recording: tuple | None = None    # (job, outcome, project, prepared) while the run's record is written
        self._close_by: float | None = None     # the close's one 2 s budget ends (lead ruling 133 (a)(1))
        self.worker.finished.connect(self._recorded)
        self.worker.failed.connect(self._record_failed)
        self.worker.cancelled.connect(self._record_cancelled)
        self._build()
        self._handoff_request.connect(self._receive_record, Qt.ConnectionType.QueuedConnection)
        self._unsubscribe = handoff.subscribe(self._handoff_request.emit)

    # ---------------------------------------------------------------- layout
    def _build(self) -> None:
        from kdic_gui.screens.analyse.views.export_view import ExportView  # noqa: PLC0415
        from kdic_gui.screens.analyse.views.results_view import ResultsView  # noqa: PLC0415
        from kdic_gui.screens.analyse.views.roi_view import RoiView  # noqa: PLC0415
        from kdic_gui.screens.analyse.views.run_view import RunView  # noqa: PLC0415
        from kdic_gui.screens.analyse.views.series_view import SeriesView  # noqa: PLC0415
        from kdic_gui.screens.analyse.views.settings_view import SettingsView  # noqa: PLC0415
        from kdic_gui.screens.analyse.views.glare_note import GlareNote  # noqa: PLC0415
        from kdic_gui.screens.analyse.views.training_view import TrainingView  # noqa: PLC0415

        layout = QVBoxLayout(self)
        self.header = note(self._header_lines(), "analyse_header")
        self.header.setStyleSheet("background:#fff3cd; color:#664d03; padding:4px;")
        layout.addWidget(self.header)
        self.demo_banner = note(f"E5: {DEMO_LABEL}", "demo_banner")
        self.demo_banner.setStyleSheet("background:#cfe2ff; padding:4px; font-weight:bold;")
        self.demo_banner.hide()
        layout.addWidget(self.demo_banner)
        bar = QHBoxLayout()
        self.project_label = QLabel(NO_PROJECT)
        self.project_label.setObjectName("project_label")
        self.project_label.setWordWrap(True)
        bar.addWidget(self.project_label, 1)
        layout.addLayout(bar)
        self.save_text = note("", "project_save_text")     # a value not saved, seen on every step (W6)
        self.save_text.hide()
        layout.addWidget(self.save_text)
        self.steps = QTabWidget(self)
        self.steps.setObjectName("analyse_steps")
        self._tab_of: dict = {}             # each step scrolls, so that every screen fits 1366 x 768 at 150 %
        self.series_view = SeriesView(self)
        self.glare_note = GlareNote(self)   # step 1's bright-pixel sentence (RQ7a item 4; views/glare_note.py)
        self.roi_view = RoiView(self)
        self.settings_view = SettingsView(self)
        self.run_view = RunView(self)
        self.results_view = ResultsView(self)
        self.export_view = ExportView(self)
        self.training_view = TrainingView(self)
        for view, title in ((self.series_view, "1 Images"), (self.roi_view, "2 Region of interest"),
                            (self.settings_view, "3 Scale and settings"), (self.run_view, "4 Run"),
                            (self.results_view, "5 Results"), (self.export_view, "6 Export and report"),
                            (self.training_view, "Training project")):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(view)
            self._tab_of[view] = area
            self.steps.addTab(area, title)
        layout.addWidget(self.steps, 1)

    def _header_lines(self) -> str:
        lines = [f"{kdic_gui.RELEASE_NAME} ({self.context.version})  |  {kdic_gui.LABEL}"]
        if self.engine.fake:
            lines.append(backend.FAKE_BANNER)
        try:
            info = self.engine.release_info()
        except EngineUnavailable as exc:
            lines.append(f"Release information: {exc}.")
            return "\n".join(lines)
        if not info.identity_matches:
            lines.append("The code identity differs from the released build: every result states \"code identity "
                         "differs from the released build\".")
        if not info.a7ii_raw_input:
            lines.append("a7 II RAW input: not in this build")
        return "\n".join(lines)

    def header_text(self) -> str:
        return self.header.text()

    def step_titles(self) -> list[str]:
        return [self.steps.tabText(i) for i in range(self.steps.count())]

    def show_step(self, view: QWidget) -> None:
        self.steps.setCurrentWidget(self._tab_of.get(view, view))

    # ---------------------------------------------------------------- session
    def created_by(self) -> dict:
        # the label the shell read from kdic.release at start: since step I, reading kdic.release's LABEL opens the
        # package's record.json (and hashes the package when there is one), which an open on the window's thread may
        # not do (TRAIN6 landing; lead rulings 100 (a), 159 (c))
        return {"name": kdic_gui.RELEASE_NAME, "version": self.context.version, "label": self.context.label}

    def open_project_path(self, root) -> bool:
        """Start opening a project folder (.kdicproj), read by the engine worker: its sections restored and its last
        input reopened (LR1.0 P7; lead ruling 100 (a)(1)); False at once while an engine job goes. The end comes with
        series_view.project_opened (True when the project opened), its images' open with series_view.opened."""
        return self.projects.open_path(root)

    def choose_project(self) -> None:
        self.projects.choose()

    def set_project(self, project: Project | None) -> None:
        """The session's project (None: none yet, after an open that failed before its project was used)."""
        self.session.project = project
        self.project_label.setText(NO_PROJECT if project is None else f"Project: {project.root}  ({project.kind})")
        self.demo_banner.setVisible(project is not None and project.kind == e5.KIND)

    def set_series(self, series) -> None:
        self.session.series = series
        self.session.outcome = None
        self.series_changed.emit()

    def set_settings_base(self, settings) -> None:
        self.session.form = SettingsForm(self.engine, base=settings)
        self.settings_changed.emit()

    def current_settings(self):
        """The form's settings with the ROI and the scale; raises SettingsRefused or ScaleRefused. An ROI with holes
        is the engine's mask ROI, named by the sha256 of its mask image (`roi_mask`)."""
        s = self.session.form.build()
        changes = {"scale": self.session.scale.to_kdic(self.engine)}
        if self.session.roi is not None:
            mask = self.roi_mask()
            changes["roi"] = (self.session.roi.to_kdic(self.engine) if mask is None
                              else self.engine.ROI.mask(mask.sha256))
        return dataclasses.replace(s, **changes)

    def roi_mask(self):
        """The mask image of the session's ROI when it has holes (`views.roi_mask.RoiMask`), else None."""
        series = self.session.series
        return self._masks.get(self.session.roi, None if series is None else series.shape)

    def run_labels(self) -> tuple[str, ...]:
        out = list(self.session.series.labels()) if self.session.series is not None else []
        out += list(self.session.scale.labels())
        if self.session.project is not None:
            out += list(e5.labels_for(self.session.project.kind))
        return tuple(dict.fromkeys(out))

    def finish_run(self, outcome) -> None:
        """The run's lines in project.json and the journal, written on the engine worker (SC-010: 20-35 ms of file
        writes; lead ruling 82 (d)); `run_finished` comes once they are, and the steps stay locked until then. What
        cannot be written is said on step 4, and the outcome still reaches Results and Export and the steps unlock
        (review round 5 N19)."""
        self.session.outcome = outcome
        project = self.session.project
        cancelled = outcome.run_dir is None and outcome.state == "cancelled"     # before its folder: one line
        if project is None or (outcome.run_dir is None and not cancelled):  # no folder named: no line of the run
            self._show_run(outcome, None)
            return
        # a run refused or stopped before its folder, or whose folder's state is unknown (None), is not listed
        prepared = self.projects.begin_run(project, outcome.run_dir) if outcome.written is True else None
        try:
            job = self.worker.submit(Job("record_run", project.write_run_record, {
                "sections": prepared.sections if prepared is not None else None,
                "run": None if cancelled else outcome.run_dir.name, "state": outcome.state, "reason": outcome.reason,
                "floor": floor_record.journal(outcome)}, "record_run"))
        except RuntimeError as exc:         # the window closed during the run (lead ruling 117 (a)): nothing is
            if prepared is not None:        # written; the run stays kept with the values not saved
                self.projects.end_run(project, prepared, exc)
            self._show_run(outcome, f"The run's lines in project.json and the project's journal are not written: "
                                    f"{exc}.")
            return
        self._recording = (job, outcome, project, prepared)
        self.refresh_lock()

    def _take_record(self, handle) -> tuple | None:
        if self._recording is None or handle is not self._recording[0]:
            return None
        rec, self._recording = self._recording, None
        return rec

    def _recorded(self, handle, value) -> None:
        rec = self._take_record(handle)
        if rec is None:
            return
        _, outcome, project, prepared = rec
        saved, logged = value
        said, name = [], getattr(outcome.run_dir, "name", None)
        if prepared is not None:            # kept with the values not saved: the next save that succeeds lists it
            self.projects.end_run(project, prepared, saved)
            if saved is not None:
                said.append(f"The run {name} is not listed in project.json yet: K-DIC could not write to the "
                            f"project: {R.os_error(saved)}. Its folder is as the run state says; the next save that "
                            "succeeds lists it.")
        if logged is not None:
            said.append(f"Its end line is not in the project's journal: K-DIC could not write to it: "
                        f"{R.os_error(logged)}.")
        self._show_run(outcome, " ".join(said + [R.HELD_FIX] if said else []))

    def _record_failed(self, handle, reason: str) -> None:
        """The record job raised something other than an OSError (or was cancelled at shutdown): whether project.json
        lists the run is not known, so the run is kept with the values not saved, and step 4 says why."""
        rec = self._take_record(handle)
        if rec is None:
            return
        _, outcome, project, prepared = rec
        if prepared is not None:
            self.projects.end_run(project, prepared, handle.error or RuntimeError(reason))
        if outcome.run_dir is None:
            self._show_run(outcome, f"The cancelled run's line in the project's journal may not be written: {reason}.")
            return
        self._show_run(outcome, f"The run {outcome.run_dir.name}'s lines in project.json and the project's journal "
                                f"may not be written: {reason}. Its folder is as the run state says; the next save "
                                "that succeeds lists it.")

    def _record_cancelled(self, handle) -> None:
        self._record_failed(handle, "cancelled before it started")

    def _show_run(self, outcome, said: str | None) -> None:
        if said is not None:
            self.run_view.say_record(said, add=True)
        self.run_finished.emit(outcome)
        self.refresh_lock()

    # ---------------------------------------------------------------- one engine job at a time
    def engine_busy(self) -> bool:
        ev = self.export_view
        return (self.running() or ev.replaying() or ev.figuring() or ev.exporting()
                or self.series_view.opening() or self.training_view.opening())

    def running(self) -> bool:
        """A run goes, or its record is being written (its steps stay locked until run_finished)."""
        return self.pipeline.running or self._recording is not None

    def refuse_if_busy(self, box, what: str) -> bool:
        """Show the busy refusal in `box` and return True while the engine worker runs a job."""
        if not self.engine_busy():
            return False
        ev = self.export_view
        job = "a run" if self.running() else "a re-creation" if ev.replaying() else \
            "a figure job" if ev.figuring() else "an image open" if self.series_view.opening() else \
            "the training project's open" if self.training_view.opening() else "an export or a report save"
        box.show_refusals([R.own("one engine job at a time: what a running job uses stays as it was until it ends",
                                 f"{what} was asked for while {job} goes.",
                                 "Wait for it to end, or press Cancel in step 4.", "Then do it again.")])
        return True

    def refresh_lock(self) -> None:
        busy = self.engine_busy()
        for view in (self.series_view, self.roi_view, self.settings_view):
            view.setEnabled(not busy)
        self.export_view.set_locked(busy)
        self.training_view.set_locked(busy)
        self.run_view.run_button.setEnabled(not busy)
        if not busy and self._pending_record is not None:
            path, self._pending_record = self._pending_record, None
            QTimer.singleShot(0, lambda: self._receive_record(path))

    # ---------------------------------------------------------------- hand-off and close
    def _screens_tabs(self) -> QTabWidget | None:
        """The main window's tab widget named "screens" that holds this screen (contract §2)."""
        w = self.parentWidget()
        while w is not None:
            if isinstance(w, QTabWidget) and w.objectName() == "screens":
                return w
            w = w.parentWidget()
        return self.window().findChild(QTabWidget, "screens")

    def _receive_record(self, path) -> None:
        tabs = self._screens_tabs()
        if tabs is not None:
            tabs.setCurrentWidget(self)
        self.show_step(self.series_view)
        path = Path(path)
        if self.engine_busy():
            self._pending_record = path
            self.series_view.refusals.show_refusals([R.own(
                "one engine job at a time: a record sent from Acquire waits for the running job",
                f"{path.name} arrived while the engine is busy.",
                "Nothing to do: K-DIC opens it by itself after the run (or re-creation) ends.",
                "Wait for the run to end; the record then opens here.", path.name)])
            return
        self.series_view.open_record_path(path)

    def close_check(self, ask=None) -> None:
        """The window closes: values not saved are saved now if project.json is free; while it is not, the member
        chooses to retry or to close anyway (`ask(text)`: True to retry; lead ruling 41 (c)). Each project's values
        kept are tried, the session's or not (review round 7 N27). No two writers (lead ruling 111 (b)): the engine
        worker is stopped first (its queued jobs cancelled, a running one waited for as the close does), and the ends
        it sent are taken, so that a write it made settles what it saved and one it never made stays kept for this
        retry, which then writes alone. The wait starts the close's one 2 s budget, which `shutdown` then shares
        (lead ruling 133 (a)(1))."""
        ask = ask or self._ask_retry
        self._close_by = time.monotonic() + CLOSE_WAIT_S
        self.worker.shutdown(CLOSE_WAIT_S)
        for _ in range(3):              # the worker's ends; a job's end may post one more step (refused: shut down)
            QCoreApplication.sendPostedEvents()
        self.projects.retry()
        while self.projects.unsaved_anywhere() and ask(self.save_text.text()):
            self.projects.retry()

    def _ask_retry(self, text: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Warning, "Values not saved", f"{text}\n\nRetry tries the save again. Close "
                          "anyway closes K-DIC without them: a later session then gets the older values project.json "
                          "holds.", parent=self)
        retry = box.addButton("Retry", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Close anyway", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(retry)
        box.setEscapeButton(retry)
        box.exec()
        return box.clickedButton() is retry

    def shutdown(self) -> bool:
        """Stop the engine worker: it waits what is left of the close's budget (2 s without close_check)."""
        self._unsubscribe()
        left = CLOSE_WAIT_S if self._close_by is None else max(0.0, self._close_by - time.monotonic())
        return self.worker.shutdown(left)
