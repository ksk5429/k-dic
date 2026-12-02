# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 1's bright-pixel sentence (RQ7a item 4; D-166, D-166e), added to the series view from outside its module
(series_view.py sits at the 400-line limit).

Under step 1's labels line: how many of the opened images hold pixels at or near the camera's white level, the share
of the image in percent, and what K-DIC does about it under the profile of the analysis (`model.glare.note`,
`model.glare.PROFILE`; both profiles are named while the window does not know which one its runs use); hidden when
no pixel is bright. The counts were made by the engine worker when the images were read (`Series.near_white`,
`model.opening`), so showing the sentence reads no image on the window's thread.
"""
from __future__ import annotations

from kdic_gui.screens.analyse.model import glare
from kdic_gui.screens.analyse.views.common import note

WARN_STYLE = "background:#fff3cd; color:#664d03; padding:4px;"


class GlareNote:
    def __init__(self, screen) -> None:
        self.screen = screen
        view = screen.series_view
        self.label = note("", "glare_text")
        self.label.setStyleSheet(WARN_STYLE)
        self.label.hide()
        layout = view.layout()
        layout.insertWidget(layout.indexOf(view.labels_text) + 1, self.label)
        view.glare_text = self.label
        screen.series_changed.connect(self.show)

    def show(self) -> None:
        s = self.screen.session.series
        text = "" if s is None else glare.note(getattr(s, "near_white", ()), s.reference_frame().name,
                                               glare.PROFILE)
        self.label.setText(text)
        self.label.setVisible(bool(text))
