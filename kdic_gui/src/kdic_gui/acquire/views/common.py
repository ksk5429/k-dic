# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Shared widgets: the refusal box (rule, cause, fix, next step in words; FR-022) and a read-only table helper."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QLabel, QTableWidget, QTableWidgetItem, QWidget


class RefusalBox(QLabel):
    """Shows one refusal in words; hidden when there is none. Never relies on colour: the text starts REFUSED."""

    def __init__(self, parent: QWidget | None = None, name: str = "refusal_box") -> None:
        super().__init__(parent)
        self.setObjectName(name)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setStyleSheet("border:2px solid #842029; padding:6px;")
        self.refusal = None
        self.hide()

    def show_refusal(self, refusal) -> None:
        self.refusal = refusal
        self.setText(f"REFUSED\n{refusal.text()}")
        self.show()

    def show_stop(self, stop) -> None:
        """The operator's Stop (R-STOP) in its four texts, headed STOPPED: a Stop is not a blocked action (GA-15)."""
        self.refusal = stop
        self.setText(f"STOPPED\nRule {stop.rule_id} ({stop.rule}).\nCause: {stop.cause}\nFix: {stop.fix}\n"
                     f"Next step: {stop.next_step}")
        self.show()

    def show_message(self, text: str) -> None:
        self.refusal = None
        self.setText(text)
        self.show()

    def clear_refusal(self) -> None:
        self.refusal = None
        self.setText("")
        self.hide()


def fill_table(table: QTableWidget, headers: list[str], rows: list[tuple]) -> None:
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.setItem(r, c, QTableWidgetItem("" if value is None else str(value)))
    table.resizeColumnsToContents()


def read_only_table(name: str, parent: QWidget | None = None) -> QTableWidget:
    table = QTableWidget(parent)
    table.setObjectName(name)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().setVisible(False)
    return table


def wrapped(text: str = "", name: str | None = None) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    if name:
        label.setObjectName(name)
    return label
