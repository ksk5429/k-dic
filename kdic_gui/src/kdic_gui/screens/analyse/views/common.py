# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Small widgets the Analyse views share: the refusal box (words, never colour alone), notes and headers."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPlainTextEdit, QWidget

from kdic_gui.screens.analyse.model import refusals as R


class RefusalBox(QPlainTextEdit):
    """Read-only text of the current refusals; empty and hidden when there is none."""

    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(name)
        self.setReadOnly(True)
        self.setMaximumHeight(150)
        self.hide()

    def show_refusals(self, refusals) -> None:
        refusals = list(refusals)
        self.setPlainText(R.render(refusals) if refusals else "")
        self.setVisible(bool(refusals))

    def show_text(self, text: str) -> None:
        self.setPlainText(text)
        self.setVisible(bool(text))

    def clear_refusals(self) -> None:
        self.show_refusals([])


def note(text: str, name: str | None = None, *, rich: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if name:
        label.setObjectName(name)
    return label


def label_line(label: str) -> QLabel:
    """The Lab Release label, repeated on every result and report view (FR-002)."""
    w = note(label, "view_label")
    w.setStyleSheet("color:#664d03; font-weight:bold;")
    return w
