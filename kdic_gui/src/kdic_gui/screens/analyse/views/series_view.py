# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 1, the images (T064; FR-006 to FR-010, FR-013): open a folder or a record, the image table (name, size,
bit depth, checksum), the order, the reference and single or incremental, the analysis order, refusals in words.
LR1.0 P7: "Open project..." and the line saying what a reopened project restored; every dialog starts in the last
folder opened. Lead ruling 61 (b): frames can be left out of the analysis, and the step says how an ARW opens.
Lead ruling 96 (c) (GUI-THREAD): the images of a folder or a record are listed, read and hashed by the engine worker,
never on the window's thread. Lead ruling 100 (a)(1): the worker also finds, makes or opens the project and writes
the input, the lines and the saves of the open (`model.opening`); the window's thread shows the result (the project,
the table, what was restored), and `opened` says the open has ended. While an open goes, the steps wait for it as for
any engine job."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QPushButton, QTableWidget,
    QVBoxLayout, QWidget,
)

from kdic_gui.screens.analyse.model import persist, refusals as R
from kdic_gui.screens.analyse.model.opening import open_project, read_and_place, write_opened
from kdic_gui.screens.analyse.model.project import ProjectRefused
from kdic_gui.screens.analyse.model.record import NeedsConfirmation, RecordRefused, open_record
from kdic_gui.screens.analyse.model.series import SeriesOpenRefused, open_folder
from kdic_gui.screens.analyse.views import e5_reopen, last_folder
from kdic_gui.screens.analyse.views.common import RefusalBox, note
from kdic_gui.screens.analyse.views.series_table import SeriesTable
from kdic_gui.screens.analyse.worker import Job

COLUMNS = ("#", "Image", "Size", "Bit depth", "SHA-256", "In the analysis")
# How the engine reads an a7 II ARW (kdic.io.raw_arw SUPERPIXEL_RULE "mean4"; D-73, FR-011; ruling 64 (d));
# D-75b's green_channel, (G1 + G2) / 2, is the preprocessor's named alternative, never the default
ARW_TEXT = ("An a7 II RAW (ARW) file opens at half size, as the 2 x 2 superpixel grid: one grey value per Bayer cell, "
            "(R + G + G + B) / 4 after the black level, no demosaicing and no embedded preview (D-73, FR-011). The "
            "green-channel reading, (G1 + G2) / 2 per cell (D-75b), is the image preprocessor's named alternative.")


@dataclass(eq=False)
class _Opening:
    """An open the engine worker reads (lead ruling 96 (c)): what its end on the window's thread needs."""
    handle: object
    path: Path
    kind: str                           # "folder", "record" or "project" (Open project...'s own read)
    before: tuple                       # the projects' checkpoint at the press (rolled back when it is not opened)
    done: Callable[[bool], None] | None
    confirm: Callable[[str], bool] | None = None
    writes: object = None               # the restore's writes (OpenWrites) once the images are open, on the worker


class SeriesView(SeriesTable, QWidget):
    opened = Signal(bool)               # an open has ended: True when its images are open (lead ruling 96 (c))
    project_opened = Signal(bool)       # Open project...'s read has ended: True when the project is open

    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        self._open: _Opening | None = None
        screen.worker.finished.connect(self._open_read)
        screen.worker.failed.connect(self._open_failed)
        screen.worker.cancelled.connect(self._open_cancelled)
        layout = QVBoxLayout(self)
        buttons = QHBoxLayout()
        open_folder_btn = QPushButton("Open image folder...")
        open_folder_btn.clicked.connect(self._choose_folder)
        open_record_btn = QPushButton("Open record...")
        open_record_btn.clicked.connect(self._choose_record)
        open_project_btn = QPushButton("Open project...")
        open_project_btn.setObjectName("open_project")
        open_project_btn.clicked.connect(lambda: self.screen.choose_project())
        self.mixed_box = QCheckBox("Allow mixed bit depths (your confirmation goes into the report)")
        self.e5_box = QCheckBox("E5 demonstration (every result: \"demonstration, no acceptance claim\"; with images "
                                "open, a click opens them again in a project of that kind)")
        self.e5_box.setObjectName("e5_box")
        self.e5_box.clicked.connect(lambda checked: e5_reopen.clicked(self, checked))
        for w in (open_folder_btn, open_record_btn, open_project_btn):
            buttons.addWidget(w)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.project_text = note("", "project_text")
        layout.addWidget(self.project_text)
        self.recovered_text = note("", "project_recovered_text")   # run folders listed at the open (ruling 133 (a)(2))
        self.recovered_text.hide()
        layout.addWidget(self.recovered_text)
        layout.addWidget(self.mixed_box)
        layout.addWidget(self.e5_box)
        layout.addWidget(note("Images are read at their native values: no stretching, no brightness change. "
                              "K-DIC writes nothing into an image folder or a record; results go into your project."))
        self.arw_text = note(ARW_TEXT, "arw_text")
        layout.addWidget(self.arw_text)
        self.refusals = RefusalBox("series_refusals")
        layout.addWidget(self.refusals)
        self.opening_text = note("", "series_opening")     # said while the worker reads the images
        self.opening_text.hide()
        layout.addWidget(self.opening_text)
        self.labels_text = note("", "series_labels")
        layout.addWidget(self.labels_text)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setObjectName("series_table")
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(60)
        layout.addWidget(self.table, 1)
        order = QHBoxLayout()
        up, down = QPushButton("Move up"), QPushButton("Move down")
        up.clicked.connect(lambda: self._move(-1))
        down.clicked.connect(lambda: self._move(1))
        out_btn, back_btn = QPushButton("Leave out"), QPushButton("Put back")
        out_btn.setObjectName("leave_out")
        back_btn.setObjectName("put_back")
        out_btn.clicked.connect(lambda: self._toggle_row(True))
        back_btn.clicked.connect(lambda: self._toggle_row(False))
        self.reference_box = QComboBox()
        self.reference_box.setObjectName("reference_box")
        self.reference_box.currentIndexChanged.connect(self._reference_changed)
        self.mode_box = QComboBox()
        self.mode_box.setObjectName("mode_box")
        self.mode_box.addItems(["single", "incremental"])
        self.mode_box.currentTextChanged.connect(self._mode_changed)
        for w in (up, down, out_btn, back_btn, note("Reference image:"), self.reference_box):
            order.addWidget(w)
        order.addStretch(1)
        layout.addLayout(order)
        mode = QHBoxLayout()
        mode.addWidget(note("Reference mode:"))
        mode.addWidget(self.mode_box)
        mode.addStretch(1)
        layout.addLayout(mode)
        self.order_label = note("", "order_label")
        layout.addWidget(self.order_label)

    # ---------------------------------------------------------------- opening
    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open image folder", last_folder.last_folder())
        if path:
            self.open_folder_path(Path(path))

    def _choose_record(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open acquisition record", last_folder.last_folder())
        if path:
            self.open_record_path(Path(path))

    def opening(self) -> bool:
        """An open goes: the engine worker reads its images, or the member is asked about an incomplete record."""
        return self._open is not None

    def open_folder_path(self, folder: Path, *, remember: bool = True,
                         done: Callable[[bool], None] | None = None) -> bool:
        """Start opening an image folder: False at once when refused (an engine job goes), else True; the folder is
        listed, its images read and hashed, its project found or made and its input written by the engine worker, and
        the end comes with `opened` (and `done(ok)`)."""
        folder = Path(folder)
        if self.screen.refuse_if_busy(self.refusals, f"Opening {folder.name}"):
            return False
        read = {"engine": self.screen.engine, "folder": folder, "allow_mixed_depth": self.mixed_box.isChecked()}
        return self._start(self._job("open_folder", open_folder, read, folder, "folder", remember), folder, "folder",
                           done)

    def open_record_path(self, path: Path, confirm=None, *, remember: bool = True,
                         done: Callable[[bool], None] | None = None) -> bool:
        """Start opening a record, as a folder opens; `confirm(message) -> bool` answers the incomplete-record question
        on the window's thread (a dialog by default), and the worker then opens it with the member's confirmation."""
        path = Path(path)
        if self.screen.refuse_if_busy(self.refusals, f"Opening the record {path.name}"):
            return False
        read = {"engine": self.screen.engine, "verifier": self.screen.verifier, "path": path,
                "allow_mixed_depth": self.mixed_box.isChecked()}
        return self._start(self._job("open_record", open_record, read, path, "record", remember), path, "record",
                           done, confirm)

    def open_project_path(self, root: Path) -> bool:
        """Open project...'s read (ProjectIO.open_path): the project read and its line written by the worker; its end
        comes with `project_opened`, and its last input is then reopened as a folder or a record is."""
        job = Job("open_project", open_project, {"root": Path(root), "remember": last_folder.remember,
                                                 "engine": self.screen.engine}, "open_project")
        return self._start(job, Path(root), "project", None)

    def _job(self, name: str, read, read_kwargs: dict, path: Path, kind: str, remember: bool) -> Job:
        """The images read, then their project kept, found or made and their input written, on the worker (lead
        ruling 100 (a)(1)); what the open needs of the session is taken now (the inputs stay locked until its end)."""
        sc = self.screen
        return Job(name, read_and_place, {
            "read": read, "read_kwargs": read_kwargs, "path": path, "kind": kind, "current": sc.session.project,
            "demonstration": self.e5_box.isChecked(), "projects_root": sc.projects_root, "created_by": sc.created_by(),
            "remember": last_folder.remember if remember else None, "known": sc.projects.known_paths(),
            "engine": sc.engine}, name)

    def _start(self, job: Job, path: Path, kind: str, done, confirm=None) -> bool:
        before = self.screen.projects.checkpoint()
        try:
            handle = self.screen.worker.submit(job)
        except RuntimeError as exc:         # the window closed (a project's reopen or a record handed off, started
            self.refusals.show_text(f"Not opened: {exc}.")   # from a job's end; lead ruling 117 (a))
            return False
        self._open = _Opening(handle, path, kind, before, done, confirm)
        what = {"record": "the record", "folder": "the folder", "project": "the project"}[kind]
        self.opening_text.setText(f"Opening {what} {path.name}: " + ("its project file is read..." if kind == "project"
                                  else "the images are read and their checksums made..."))
        self.opening_text.show()
        self.screen.refresh_lock()
        return True

    def _mine(self, handle) -> bool:
        return self._open is not None and handle is self._open.handle

    def _open_read(self, handle, value) -> None:
        """A job of the open has ended on the worker: its result shown on the window's thread."""
        if not self._mine(handle):
            return
        op = self._open
        if op.kind == "project":
            self._open = None
            self._end(op, self.screen.projects.project_read(value))
        elif op.writes is not None:
            self._open = None
            self._written(op.writes, *value)
            self._end(op, True)
        else:
            self._placed(op, value)

    def _placed(self, op: _Opening, placed) -> None:
        """The images are read and their input written into the project (by the worker): the project and the table
        are shown, what was saved with the images comes back, and what that writes goes to the worker."""
        sha = {f.name: f.sha256 for f in placed.series.frames}
        persist.use_forms(placed.forms)
        self.screen.projects.placed(placed)
        self._accept(placed.series)
        op.writes = self.screen.projects.input_added(op.path, sha)
        if op.writes is None:
            self._open = None
            self._end(op, True)
            return
        w = op.writes
        try:
            op.handle = self.screen.worker.submit(Job("open_written", write_opened, {
                "project": w.project, "restored": w.restored, "previous": w.previous,
                "sections": w.prepared.sections if w.prepared is not None else None}, "open_written"))
        except RuntimeError as exc:         # the window closed during the read (lead ruling 117 (a)): nothing more
            self._open = None               # is written; the values stay kept as not saved
            self._written(op.writes, "save", exc)
            self._end(op, True)

    def _written(self, writes, what, exc) -> None:
        """The open's writes have ended: what they could not write is said (the images stay open)."""
        self.screen.projects.input_written(writes, what, exc)
        if exc is not None:
            reason = R.os_error(exc) if isinstance(exc, OSError) else str(exc)
            self.refusals.show_text(f"The images are open, but K-DIC could not write to the project: {reason}. The "
                                    "values in steps 2 and 3 are as said above; the journal or the saved values may "
                                    "lack this step until the file can be written again (a value you change is saved "
                                    "then).")

    def _open_failed(self, handle, reason: str) -> None:
        if not self._mine(handle):
            return
        op, exc = self._open, handle.error
        if op.writes is not None:                       # the restore's writes failed otherwise: their values are kept
            self._open = None
            self._written(op.writes, "save", exc if exc is not None else RuntimeError(reason))
            self._end(op, True)
            return
        if isinstance(exc, NeedsConfirmation) and not self.screen.worker.closed:   # an incomplete record: the member
            if (op.confirm or self._ask)(str(exc)):                                # answers, then the worker opens
                job = handle.job
                try:
                    op.handle = self.screen.worker.submit(dataclasses.replace(job, kwargs={
                        **job.kwargs, "read_kwargs": {**job.kwargs["read_kwargs"], "confirm_incomplete": True}}))
                    return
                except RuntimeError:        # the window closed while the member answered (lead ruling 117 (a))
                    pass
        self._open = None
        if isinstance(exc, NeedsConfirmation):
            self.screen.projects.roll_back(op.before)
            self.refusals.show_text(f"Not opened: {exc}")
            self._end(op, False)
        elif isinstance(exc, (RecordRefused, SeriesOpenRefused, ProjectRefused)) or (
                isinstance(exc, OSError) and op.kind != "project"):
            self._end(op, self._not_opened(op.before, exc, op.path))
        else:
            self.screen.projects.roll_back(op.before)
            self.refusals.show_text(f"Not opened: {op.path.name} could not be read: {reason}.")
            self._end(op, False)

    def _open_cancelled(self, handle) -> None:
        """The worker stopped before it ran a job of the open (the window closes): nothing opened, or, once the images
        are open, their restore's writes not made (kept as not saved)."""
        if self._mine(handle):
            op, self._open = self._open, None
            if op.writes is not None:
                self._written(op.writes, "save", RuntimeError("the window closed before it was written"))
                self._end(op, True)
                return
            self.screen.projects.roll_back(op.before)
            self._end(op, False)

    def _end(self, op: _Opening, ok: bool) -> None:
        if self._open is None:              # a project's read may have started its images' open
            self.opening_text.hide()
            persist.use_forms({})
        self.screen.refresh_lock()
        if op.done is not None:
            op.done(ok)
        (self.project_opened if op.kind == "project" else self.opened).emit(ok)

    def _ask(self, message: str) -> bool:
        answer = QMessageBox.question(self, "Incomplete record", message)
        return answer == QMessageBox.StandardButton.Yes

    def _not_opened(self, before: tuple, exc: Exception, path) -> bool:
        """Refused, or its project could not be written: the screen as it was (review round 3 W4)."""
        self.screen.projects.roll_back(before)
        if isinstance(exc, OSError):
            self.refusals.show_refusals([R.not_written(
                exc, "images open only once their input is written into the project (project.json and journal.jsonl)",
                "Open the images again", Path(path).name)])
        else:
            self.refusals.show_refusals(getattr(exc, "refusals", None) or [exc.refusal])
        return False

    def _accept(self, series) -> None:
        self.refusals.clear_refusals()
        self.screen.set_series(series)
        self._fill()
