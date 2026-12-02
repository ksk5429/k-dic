# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 4's running panel (RQ7b; D-166, the author on 11 Nov 2026: "there is only stage : and time left and run
state, so the user doesnt fully understand what's going on while running. but there is a plenty of room left in
gui"). It shows, while a run goes: the run's settings in short; the ordered stages with done, running or waiting and
one sentence on what each does; the points kept, flagged (by flag) and lost (by reason) of the latest image and of
all images so far; and a small live map of the latest image. At the run's end the stages say how each ended and one
line gives the run's verdict.

It only displays: the stage names are the pipeline's, the progress events and the frame reports are the engine's
(`kdic.frame_reports`, read-only), and every count is the engine's own.
"""
from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from kdic_gui.screens.analyse.model import frames
from kdic_gui.screens.analyse.model.fields import valid_points
from kdic_gui.screens.analyse.model.quality import Quality, verdict
from kdic_gui.screens.analyse.model.run_counts import NOT_REPORTED, WAITING, RunCounts, settings_summary
from kdic_gui.screens.analyse.model.run_stages import StageBoard
from kdic_gui.screens.analyse.views.common import note
from kdic_gui.screens.analyse.views.live_map import LiveMap

NO_RUN = "Stages: no run yet. Press Run; the stages of the run are then listed here, each with what it does."


class RunPanel(QWidget):
    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        self.board = StageBoard()
        self.counts: RunCounts | None = None
        self._reports = False
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        self.summary = note("", "run_summary")
        self.stages = note(NO_RUN, "run_stages")
        self.counts_text = note("", "run_counts")
        self.verdict = note("", "run_verdict")
        self.verdict.setStyleSheet("font-weight:bold;")
        for w in (self.summary, self.stages, self.counts_text, self.verdict):
            left.addWidget(w)
        left.addStretch(1)
        row.addLayout(left, 1)
        self.live_map = LiveMap()
        row.addWidget(self.live_map, 0)

    # ---------------------------------------------------------------- a run starts
    def begin(self, spec, grid, scale) -> None:
        engine = self.screen.engine
        n_points = None if grid is None else int(grid.n_points)
        self._reports = frames.reports_frames(engine)
        self.counts = RunCounts([str(p) for p in spec.images], engine.status_text)
        qoi = getattr(spec.settings, "qoi", None)
        self.board.begin(has_strain=bool(getattr(qoi, "has_strain", False)), has_statics=bool(spec.static_images))
        self.summary.setText(settings_summary(spec, n_points))
        self.stages.setText(self.board.text())
        self.counts_text.setText(WAITING if self._reports else NOT_REPORTED)
        self.verdict.setText("")
        self.live_map.begin(None if grid is None else grid.xs, None if grid is None else grid.ys, scale)

    # ---------------------------------------------------------------- while it goes
    def step(self, name: str) -> None:
        self.board.step(name)
        self.stages.setText(self.board.text())

    def progress(self, p) -> None:
        before = [r.state for r in self.board.rows()]
        self.board.progress(p)
        if [r.state for r in self.board.rows()] != before:      # the text changes only when a stage's state does
            self.stages.setText(self.board.text())

    def frame(self, report) -> None:
        if self.counts is None:
            return
        self.counts.add(report)
        self.counts_text.setText(self.counts.text())
        self.live_map.show_report(report, self.counts.name(report.frame), self.counts.n_frames)

    # ---------------------------------------------------------------- the run's end
    def end(self, outcome) -> None:
        done = {"strain": outcome.strain is not None, "noise_floor": outcome.floor is not None,
                "report": outcome.report is not None}
        self.board.end(outcome.state, done=done)
        self.stages.setText(self.board.text())
        result = outcome.result
        if outcome.state != "complete" or result is None:
            self.verdict.setText("")
            return
        engine = self.screen.engine
        quality = Quality(result, frames.flag_names(engine), engine.status_text)
        self.verdict.setText("Verdict: " + verdict(quality, [name for name, _k, _n in valid_points(result)]))
