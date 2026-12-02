# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The colour-limit controls of the results view (LR1.0 P5): the mode (per-frame, series-wide, symmetric about 0,
manual), the two manual limits typed in the shown units, and the line that says the map, the mode, the limits and
how many points lie beyond them. The mode is kept per quantity; manual limits are kept as typed, with the units they
were typed in, so a change of units shows the same limits converted and changing back shows them as typed."""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QPushButton

from kdic_gui.screens.analyse.model import colour as C
from kdic_gui.screens.analyse.views.common import note


class ColourRow:
    def __init__(self) -> None:
        self.mode_box = QComboBox()
        self.mode_box.setObjectName("colour_mode_box")
        self.mode_box.addItems(C.MODES)
        self.low_edit, self.high_edit = QLineEdit(), QLineEdit()
        self.low_edit.setObjectName("colour_low")
        self.high_edit.setObjectName("colour_high")
        self.apply_button = QPushButton("Apply limits")
        self.text = note("", "colour_text")
        self.modes: dict[str, str] = {}
        self.manual: dict = {}               # key -> ((low, high) as typed, the Units they were typed in)
        self.layout = QHBoxLayout()
        for w in (note("Colour limits:"), self.mode_box, note("low"), self.low_edit, note("high"), self.high_edit,
                  self.apply_button):
            self.layout.addWidget(w)
        self.layout.addWidget(self.text, 1)

    def reset(self) -> None:
        """A new run: every quantity back to its default mode, no manual limits."""
        self.modes.clear()
        self.manual.clear()

    def mode(self, key: str) -> str:
        return self.modes.get(key, C.default_mode(key))

    def shown_manual(self, fields, key: str, units) -> tuple[float, float] | None:
        if key not in self.manual:
            return None
        (lo, hi), typed_in = self.manual[key]
        f_old, f_new = fields.factor(key, typed_in), fields.factor(key, units)
        return (lo, hi) if f_old == f_new else (lo / f_old * f_new, hi / f_old * f_new)

    def levels(self, fields, key: str, k: int, units) -> tuple[float, float]:
        return C.shown_limits(fields, key, k, self.mode(key), units, self.shown_manual(fields, key, units))

    def metadata(self, fields, units, k: int) -> dict[str, str]:
        manual = {key: self.shown_manual(fields, key, units) for key in self.manual}
        return C.colour_metadata(fields, units, self.modes, manual, k)

    def show(self, key: str, levels: tuple[float, float], unit: str, n_beyond: int) -> None:
        mode, name = self.mode(key), C.map_for(key)
        self.mode_box.blockSignals(True)
        self.mode_box.setCurrentText(mode)
        self.mode_box.blockSignals(False)
        self.low_edit.setText(f"{float(levels[0]):.4g}")     # rounded in the boxes (lead ruling 61 (b)); the map
        self.high_edit.setText(f"{float(levels[1]):.4g}")    # keeps the limits themselves
        kind = "diverging, positive red-brown, negative blue" if name == C.DIVERGING_MAP else "sequential"
        self.text.setText(f"Colour: {name} ({kind}); {mode}; limits {levels[0]:.6g} to {levels[1]:.6g} {unit}; "
                          f"{n_beyond} point(s) beyond the limits drawn in the end colours.")
