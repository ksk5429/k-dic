"""A placeholder tab for screens that later lanes fill (not discovered: the name starts with "_")."""
from __future__ import annotations


def placeholder(title: str, body: str, context):
    from PySide6.QtCore import Qt  # noqa: PLC0415
    from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget  # noqa: PLC0415

    widget = QWidget()
    widget.setObjectName(f"screen_{title.lower()}")
    layout = QVBoxLayout(widget)
    label = QLabel(f"<h2>{title}</h2><p>{body}</p><p><i>{context.label}</i></p>")
    label.setObjectName("placeholder_text")
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    layout.addWidget(label)
    return widget
