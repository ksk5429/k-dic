# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 6's two lines above the report (RQ7a items 1 and 2), added to the export view from outside its module
(export_view.py is near the 400-line limit).

- The floor line (item 2): the words for a noise floor the report does not hold (`model.floor_record.note`: the
  floor step failed, gave none, or its save failed); hidden when the report holds the floor or no static image was
  given. It keeps the report's "no static images" from being read as true.
- The units line (item 1, D-166c): the report is the engine's own and keeps px; for a run with an image scale the
  line says how one px reads in mm, with the scale and where it comes from; without a scale it says so.
"""
from __future__ import annotations

from kdic_gui.screens.analyse.model import floor_record
from kdic_gui.screens.analyse.views.common import note

WARN_STYLE = "background:#fff3cd; color:#664d03; padding:4px;"


def report_units(outcome) -> str:
    """Step 6's units line for a complete run ("" otherwise)."""
    if getattr(outcome, "state", None) != "complete":
        return ""
    scale = getattr(getattr(outcome, "display", None), "scale", None)
    if scale is None or not scale.given:
        return ("Units: this run has no image scale, so every length is in px (set a scale in step 3 before the run to "
                "get mm).")
    sx, sy = scale.px_per_mm("x"), scale.px_per_mm("y")
    one = f"1 px = {1 / sx:.4g} mm" if sx == sy else f"1 px = {1 / sx:.4g} mm along x and {1 / sy:.4g} mm along y"
    size = f"{sx:g} px/mm" if sx == sy else f"{sx:g} px/mm (x), {sy:g} px/mm (y)"
    return (f"Units: Results and the exported file in the shown units give lengths in mm, with px beside them. The "
            f"report below is the engine's own and keeps px: for this run {one} (scale {size}; {scale.origin()}).")


class ExportNotes:
    def __init__(self, view) -> None:
        self.floor_text, self.units_text = note("", "floor_text"), note("", "report_units_text")
        self.floor_text.setStyleSheet(WARN_STYLE)
        layout = view.layout()
        at = layout.indexOf(view.report)
        for k, label in enumerate((self.floor_text, self.units_text)):
            label.hide()
            layout.insertWidget(at + k, label)
        view.floor_text, view.units_text = self.floor_text, self.units_text
        view.screen.run_finished.connect(self.show)

    def show(self, outcome) -> None:
        for label, text in ((self.floor_text, floor_record.note(outcome) or ""),
                            (self.units_text, report_units(outcome))):
            label.setText(text)
            label.setVisible(bool(text))
