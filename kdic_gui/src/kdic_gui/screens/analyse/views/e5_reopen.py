# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The member's click on the E5 box with images open (audit GA-9; FR-030), moved out of series_view.py by the 400-line
limit (lead ruling 41 (d)) when AUD2-GUI's click met GUI-RELEASE-A's worker opens (lead ruling 96 (c); TRAIN6): the
images open again in the project of that kind, so every later result carries the label or none does. A reopen refused
at the press (busy) or at its end on the engine worker (the images gone, the project not writable) leaves the box
showing the open project's kind again, with the refusal."""
from __future__ import annotations

from kdic_gui.screens.analyse.model import e5


def clicked(view, checked: bool) -> None:
    """`view`: the SeriesView whose E5 box was clicked; `checked`: the box's new state."""
    s, p = view.screen.session.series, view.screen.session.project
    if s is None or p is None or (p.kind == e5.KIND) == checked:
        return

    def ended(opened: bool) -> None:
        if not opened:
            view.e5_box.setChecked(view.screen.session.project.kind == e5.KIND)

    if s.origin == "record":                    # its incomplete state was confirmed when it was opened
        started = view.open_record_path(s.folder, confirm=lambda _question: True, done=ended)
    else:
        started = view.open_folder_path(s.folder, done=ended)
    if not started:
        ended(False)
