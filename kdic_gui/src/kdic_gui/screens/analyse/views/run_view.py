# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 4, run (T040, T069; FR-018, FR-019): Run and Cancel, progress by image and stage, the time passed and the
time left labelled an estimate, refusals before the run in words, and the state the engine reads for the folder.
While a run goes, `views.run_panel` lists the stages (done, running, waiting; what each does), the run's settings,
the points kept, flagged and lost so far and a small live map (RQ7b, D-166)."""
from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QPushButton, QVBoxLayout, QWidget

from kdic_gui.screens.analyse.model import persist
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model import run_stages as S
from kdic_gui.screens.analyse.model.firstrun import PREPARING, PREPARING_NOTE
from kdic_gui.screens.analyse.model.fields import empty_images, valid_points, valid_points_text
from kdic_gui.screens.analyse.model.runspec import RunDisplay, build_spec
from kdic_gui.screens.analyse.model.scale import ScaleRefused
from kdic_gui.screens.analyse.model.settings_form import SettingsRefused
from kdic_gui.screens.analyse.views.common import RefusalBox, note
from kdic_gui.screens.analyse.views.run_panel import RunPanel
from kdic_gui.screens.analyse.worker import Job

def run_folder(project, mask):
    """On the engine worker, before the run's check: the mask image of an ROI with holes into the project (the
    engine reads it as a file), then the run's folder named."""
    if mask is not None:
        mask.write(project.root)
    return project.new_run_dir()


STATE_TEXT = {"complete": "complete", "cancelled": "cancelled (stopped by you; never complete)",
              "incomplete": "incomplete (the run did not finish; it never counts as complete)",
              "refused": "refused before it started; nothing was written (the refusals above say why)"}


class RunView(QWidget):
    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        self._t0 = 0.0
        layout = QVBoxLayout(self)
        line = QHBoxLayout()
        self.run_button, self.cancel_button = QPushButton("Run"), QPushButton("Cancel")
        self.run_button.setObjectName("run_button")
        self.cancel_button.setObjectName("cancel_button")
        self.cancel_button.setEnabled(False)
        self.run_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        line.addWidget(self.run_button)
        line.addWidget(self.cancel_button)
        line.addStretch(1)
        layout.addLayout(line)
        layout.addWidget(note("The run uses the robust analysis profile, the window's default: it measures the "
                              "images, retries weak images and keeps doubtful points with a mark. It uses the "
                              "reference execution profile, the only one whose runs can be "
                              "reported (FR-021). Cancel stops within seconds; the folder is then marked "
                              "\"cancelled\", never complete. While a run goes, steps 1 to 3, export and the "
                              "training project wait for it (one engine job at a time)."))
        self.refusals = RefusalBox("run_refusals")
        layout.addWidget(self.refusals)
        self.stage_label = note("Not running.", "stage_label")
        self.preparing_label = note(PREPARING_NOTE, "run_preparing")    # the run compiles the engine first (96 (c))
        self.preparing_label.setStyleSheet("background:#cfe2ff; padding:4px;")
        self.preparing_label.hide()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.time_label = note("", "time_label")
        self.state_label = note("Run state: no run yet.", "state_label")
        self.valid_label = note("", "run_valid")            # each image's valid points (lead ruling 61 (b))
        self.notes = note("", "run_notes")
        self.record_text = note("", "run_record_text")      # the run's lines not written (review round 5 N19)
        self.record_text.hide()
        self.panel = RunPanel(screen)                       # stages, settings, counts, live map (RQ7b)
        for w in (self.stage_label, self.preparing_label, self.progress, self.time_label, self.state_label,
                  self.panel, self.valid_label, self.notes, self.record_text):
            layout.addWidget(w)
        layout.addStretch(1)
        self._t_analyse: float | None = None                # when the analysis' first progress event came
        self._left: float | None = None                     # the estimate of the time left, at `_left_at`
        self._left_at = 0.0
        self._clock = QTimer(self)                          # the time passed, once a second while a run goes
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick)
        screen.pipeline.progress.connect(self._progress)
        screen.pipeline.stage.connect(self._stage)
        screen.pipeline.frame.connect(self.panel.frame)
        screen.pipeline.finished.connect(self._finished)
        screen.pipeline.named.connect(self._named)
        screen.pipeline.preparing.connect(self._preparing)
        screen.worker.failed.connect(self._start_line_failed)
        self._retry = None                  # (handle, items) of the press's retry job while it is the worker's
        screen.worker.finished.connect(self._retried)
        screen.worker.failed.connect(self._retry_failed)
        screen.worker.cancelled.connect(self._retry_failed)

    def _refuse(self, refusals) -> bool:
        self.refusals.show_refusals(refusals)
        return False

    def start(self) -> bool:
        sc, s = self.screen, self.screen.session
        if sc.refuse_if_busy(self.refusals, "a new run"):
            return False
        if s.series is None:
            return self._refuse([R.own("a run needs an image series", "no images are open.",
                                       "Open an image folder or a record in step 1.", "Then press Run.")])
        try:
            settings = sc.current_settings()
        except (SettingsRefused, ScaleRefused) as exc:
            return self._refuse(getattr(exc, "refusals", None) or [exc.refusal])
        # The Run press touches no file (SC-010; lead ruling 95 (d)): the values not saved are tried again, the run's
        # folder is named (a listing of runs) and its start line written, each by the engine worker, in that order.
        retry = sc.projects.retry_job()     # values not saved: tried again; the run is never blocked by it
        self._retry = (sc.worker.submit(retry), retry.kwargs["items"]) if retry is not None else None
        record = s.series.record.record_meta() if s.series.record is not None else None
        project, settings_id, mask = s.project, settings.settings_id, sc.roi_mask()
        spec = build_spec(sc.engine, s.series.frames, order=s.series.used_order(), reference=s.series.reference,
                          mode=s.series.mode, settings=settings, out=None, static=s.statics,
                          labels=sc.run_labels(), record=record,
                          roi_mask_image=None if mask is None else str(mask.path_in(project.root)),
                          roi_mask_array=None if mask is None else mask.array,
                          confirmed_series=s.series.info.series if s.series.mixed_depth_confirmed else None)
        ref = s.series.reference_frame()
        display = RunDisplay(s.series.frame_array(s.series.reference).copy(), getattr(ref, "full_scale", None),
                             s.scale, ref.name)

        def line(named) -> Job:
            return Job("run_start", project.log_run_start, {"run": named.out.name, "settings_id": settings_id,
                                                            "reference": named.reference_name}, "run_start")

        if not sc.pipeline.start(spec, shape=s.series.shape, display=display, first=line,
                                 folder=project.new_run_dir if mask is None else lambda: run_folder(project, mask)):
            return self._refuse(sc.pipeline.refusals)
        self.say_record("")
        self.refusals.clear_refusals()
        self._t0, self._t_analyse, self._left = time.monotonic(), None, None
        self.progress.setValue(0)
        self.state_label.setText("Run state: running (its folder is being named).")
        self.panel.begin(spec, sc.pipeline.grid, s.scale)
        self._tick()
        self._clock.start()
        self.cancel_button.setEnabled(True)
        sc.refresh_lock()
        return True

    def _retried(self, handle, value) -> None:
        """The retry job's writes, settled on the GUI thread (they come before the folder's name: one worker, in order)."""
        if self._retry is not None and handle is self._retry[0]:
            items, self._retry = self._retry[1], None
            self.screen.projects.retried(items, value)

    def _retry_failed(self, handle, reason: str = "") -> None:
        if self._retry is not None and handle is self._retry[0]:
            items, self._retry = self._retry[1], None
            self.screen.projects.retried(items, None)       # every value stays kept, said as before

    def _preparing(self) -> None:
        """The engine's kernels have no cache entry: this run compiles them first, said until the run ends."""
        self.preparing_label.show()
        if self.stage_label.text() == "Stage: check":
            self.stage_label.setText(f"Stage: check. {PREPARING}.")

    def _named(self, run_dir) -> None:
        """The run's folder, named by the worker: step 4 says it, with the values not saved that it records."""
        self.state_label.setText(f"Run state: running ({run_dir.name}).")
        unsaved, said = self.screen.projects.unsaved(), []
        values = tuple(n for n in unsaved if n != "runs")
        if values:
            listed, verb = persist.listed(values), "is" if persist.was(values) == "was" else "are"
            said.append(f"The {listed} in use {verb} not saved in project.json (the line above the steps says why). "
                        f"The run uses the session's values, and its folder {run_dir.name} records the settings, "
                        "scale and ROI it uses (settings.json).")
        if "runs" in unsaved:               # the list of runs is no value the run uses (review round 7 N28)
            said.append("Earlier runs of this session are not listed in project.json yet (the line above the steps "
                        "says why); their folders stay in runs, and the next save that succeeds lists them.")
        self.say_record(" ".join(said), add=True)

    def _start_line_failed(self, handle, reason: str) -> None:
        """The run_start line, refused on the engine worker: the run goes on, and steps 1-3 still wait for it (N19)."""
        if handle is not self.screen.pipeline.first_handle:
            return
        why = R.os_error(handle.error) if isinstance(handle.error, OSError) else reason
        self.say_record(f"The run's start line is not in the project's journal: K-DIC could not write to it: {why}. "
                        f"The run goes on; its folder {handle.job.kwargs['run']} records the settings it uses. "
                        f"{R.HELD_FIX}", add=True)

    def say_record(self, text: str, *, add: bool = False) -> None:
        """Step 4's words on the run's record (its lines, the values not saved); `add` keeps the start's."""
        text = " ".join(t for t in (self.record_text.text() if add else "", text) if t)
        self.record_text.setText(text)
        self.record_text.setVisible(bool(text))

    def cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.stage_label.setText("Cancelling: the engine stops at the end of its current block.")
        self.screen.pipeline.cancel()

    def _stage(self, name: str) -> None:
        self.stage_label.setText(f"Stage: {name}")
        self.panel.step(name)

    def _tick(self) -> None:
        """The time passed since Run, and the time left when it can be estimated (from the analysis' own pace)."""
        now = time.monotonic()
        if self._left is None:
            left = "computing..."
        else:
            left = f"about {S.duration(max(0.0, self._left - (now - self._left_at)))} for the analysis"
        self.time_label.setText(f"Time passed: {S.duration(now - self._t0)}. Time left (estimate): {left}")

    def _progress(self, p) -> None:
        step = self.screen.pipeline.stage_name
        self.progress.setValue(max(self.progress.value(), S.bar_value(step, p)))
        self.panel.progress(p)
        if step != "analyse":
            self.stage_label.setText(S.check_line(p) if step == "check" else S.floor_line(p)
                                     if step == "noise_floor" else f"Stage: {step}")
            return
        grid = self.screen.pipeline.grid
        self.stage_label.setText(S.progress_line(p, None if grid is None else int(grid.n_points)))
        now, fraction = time.monotonic(), S.fraction(p)
        if self._t_analyse is None:
            self._t_analyse = now
        if fraction > 0.02:
            self._left, self._left_at = (now - self._t_analyse) * (1 - fraction) / fraction, now
            self._tick()

    def _finished(self, outcome) -> None:
        self.cancel_button.setEnabled(False)
        self.preparing_label.hide()
        if outcome.state == "refused":                      # the check or run_analysis refused (lead ruling 60 (b))
            self.refusals.show_refusals(outcome.refusals)
        written = outcome.written           # read on the engine worker (SC-010; lead ruling 89 (f)); None: unknown
        if outcome.state == "error":
            where = ("the folder reads incomplete" if written else "no run folder was made, nothing was written"
                     if written is False else "its folder's state could not be read; it never counts as complete")
            text = f"Run state: error, {where}. Reason: {outcome.reason}"
        else:
            named = f" ({outcome.run_dir.name})" if outcome.run_dir is not None else ""
            text = f"Run state: {STATE_TEXT.get(outcome.state, outcome.state)}{named}."
        rows = valid_points(outcome.result) if outcome.result is not None else []
        self.valid_label.setText(valid_points_text(rows) if rows else "")
        empty = empty_images(rows)
        if empty:                           # "complete" never stands alone over empty images (lead ruling 61 (b))
            verb = "has" if len(empty) == 1 else "have"
            text += (f" Warning: {len(empty)} of {len(rows)} images {verb} no valid point ({', '.join(empty)}): "
                     "they carry no result.")
        self.state_label.setText(text)
        self.stage_label.setText(S.ended_line(outcome.state))   # never left at "Cancelling: ..." (ruling 97 (d)(3))
        self._clock.stop()
        self.time_label.setText(f"Time passed: {S.duration(time.monotonic() - self._t0)} (the whole run). "
                                "Time left (estimate): -")
        self.panel.end(outcome)
        self.notes.setText("Notes: " + "; ".join(outcome.notes) if outcome.notes else "")
        if outcome.state == "complete":
            self.progress.setValue(1000)
        self.screen.finish_run(outcome)
