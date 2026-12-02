# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 1's image table, its order and the frames left out (lead ruling 61 (b)), the table half of `SeriesView`, moved
unchanged from series_view.py when it passed the 400-line limit (lead ruling 41 (d); GUI-RELEASE-B round 1)."""
from __future__ import annotations

from PySide6.QtWidgets import QTableWidgetItem

from kdic_gui.screens.analyse.model import refusals as R


class SeriesTable:
    """Mixed into `SeriesView`, whose `screen`, `table`, `reference_box`, `mode_box`, `labels_text`, `order_label`
    and `refusals` it uses."""

    # ---------------------------------------------------------------- table and order
    def clear_table(self) -> None:
        """No images open (Open project... before its images are opened again)."""
        self.table.setRowCount(0)
        self.reference_box.blockSignals(True)
        self.reference_box.clear()
        self.reference_box.blockSignals(False)
        self.labels_text.setText("No images open.")
        self.order_label.setText("")

    def _fill(self) -> None:
        s = self.screen.session.series
        rows = s.table_rows()
        self.table.setRowCount(len(s.order))
        for r, idx in enumerate(s.order):
            used = "left out" if idx in s.left_out else "yes"
            for c, text in enumerate((str(idx), *rows[idx], used)):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.reference_box.blockSignals(True)
        self.reference_box.clear()
        self.reference_box.addItems([f.name for f in s.frames])
        self.reference_box.setCurrentIndex(s.reference)
        self.reference_box.blockSignals(False)
        self.mode_box.blockSignals(True)            # the box shows the series' own mode (audit GA-6)
        self.mode_box.setCurrentText(s.mode)
        self.mode_box.blockSignals(False)
        labels = s.labels()
        origin = f"Record {s.folder} ({s.record.state})" if s.origin == "record" else f"Folder {s.folder}"
        self.labels_text.setText(origin + (f". Labels on every result: {', '.join(labels)}." if labels else "."))
        self._show_order()

    def _show_order(self) -> None:
        s = self.screen.session.series
        names = [s.frames[i].name for i in s.analysis_order()]
        out = [s.frames[i].name for i in s.order if i in s.left_out]
        self.order_label.setText(f"Analysis order (the reference is frame 0, D-64e): {', '.join(names)}. "
                                 f"Mode: {s.mode}. Results are relative to {s.reference_frame().name}."
                                 + (f" Left out of the analysis: {', '.join(out)}." if out else ""))

    # ---------------------------------------------------------------- frames left out (lead ruling 61 (b))
    def leave_out(self, index: int) -> bool:
        """Leave frame `index` (file order) out of the next runs; refused in words for the reference or the last
        two images."""
        return self._set_left_out(index, True)

    def put_back(self, index: int) -> bool:
        return self._set_left_out(index, False)

    def _set_left_out(self, index: int, out: bool) -> bool:
        s = self.screen.session.series
        if s is None or self.screen.refuse_if_busy(self.refusals, "Leaving an image out"):
            return False
        try:
            s.leave_out(index) if out else s.put_back(index)
        except ValueError as exc:
            self.refusals.show_refusals([R.own("a run analyses the reference and at least one other image",
                                               f"{exc}.", "Leave out another image, or put one back.",
                                               "Then run again.", s.frames[index].name if 0 <= index < len(s.frames)
                                               else None)])
            return False
        self.refusals.clear_refusals()
        self._fill()
        return True

    def _toggle_row(self, out: bool) -> None:
        s = self.screen.session.series
        row = self.table.currentRow()
        if s is not None and 0 <= row < len(s.order):
            self._set_left_out(s.order[row], out)

    def _move(self, delta: int) -> None:
        s = self.screen.session.series
        if s is None:
            return
        row = max(0, self.table.currentRow())
        s.move(row, delta)
        self._fill()
        self.table.selectRow(min(max(row + delta, 0), len(s.order) - 1))

    def _reference_changed(self, index: int) -> None:
        s = self.screen.session.series
        if s is not None and index >= 0:
            s.set_reference(index)
            self._fill()
            self.screen.series_changed.emit()

    def _mode_changed(self, mode: str) -> None:
        s = self.screen.session.series
        if s is not None:
            s.set_mode(mode)
            self._show_order()
