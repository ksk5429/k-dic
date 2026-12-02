# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The static images (T067; FR-023, D-64c): images of the same set-up with nothing moving. They feed the advisor's
noise estimate and the measured noise floor, analysed with exactly the run's settings. Two give the spatial floor
only; the temporal floor needs at least two static images besides the reference."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QGroupBox, QHBoxLayout, QListWidget, QPushButton, QVBoxLayout

from kdic_gui.screens.analyse.views import last_folder
from kdic_gui.screens.analyse.views.common import note

NONE_TEXT = "noise floor: not measured (no static images)"


def floor_plan(n: int) -> str:
    if n == 0:
        return NONE_TEXT
    if n == 1:
        return "One static image: two are needed for the noise floor."
    if n == 2:
        return "Two static images: the run measures the spatial noise floor only."
    return f"{n} static images: the run measures the spatial and the temporal noise floor."


class StaticsPanel(QGroupBox):
    def __init__(self, screen) -> None:
        super().__init__("Static images (nothing moved): advisor noise and the measured noise floor")
        self.screen = screen
        lay = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.setObjectName("statics_list")
        self.list.setMaximumHeight(90)
        lay.addWidget(self.list)
        line = QHBoxLayout()
        add, remove = QPushButton("Add static images..."), QPushButton("Remove selected")
        add.clicked.connect(self._choose)
        remove.clicked.connect(self._remove)
        line.addWidget(add)
        line.addWidget(remove)
        line.addStretch(1)
        lay.addLayout(line)
        self.plan = note(floor_plan(0), "statics_plan")
        lay.addWidget(self.plan)

    def _choose(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Static images", last_folder.last_folder(),
                                                "Images (*.tif *.tiff *.png *.bmp *.arw)")
        self.set_statics(self.screen.session.statics + list(paths))

    def _remove(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            statics = list(self.screen.session.statics)
            del statics[row]
            self.set_statics(statics)

    def set_statics(self, paths, *, write: bool = True) -> None:
        """The static images; `write=False` only empties the session's list (Open project...), the project's
        section stays as saved."""
        statics = list(dict.fromkeys(str(Path(p)) for p in paths))
        self.screen.session.statics = statics
        self.list.clear()
        self.list.addItems([Path(p).name for p in statics])
        self.plan.setText(floor_plan(len(statics)))
        if write:
            self.screen.projects.write_statics()    # a project.json that cannot be written is said (W6)
