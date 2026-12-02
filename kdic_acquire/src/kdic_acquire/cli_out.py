"""What kdic-acquire prints (``cli`` and ``cli_bringup``), moved out of cli.py (the 400-line limit), unchanged."""
from __future__ import annotations


def _print(text: str = "") -> None:
    print(text, flush=True)


def _notes(exc: BaseException) -> None:
    """The error's notes: the camera's line where the body was not told (review bf1 W1-bf, bench-fix r2 N5)."""
    for note in getattr(exc, "__notes__", ()):
        _print(note)


def _camera_control(note: dict | None) -> None:
    """The camera's line when PriorityMode 0 could not be sent or was not answered OK (bench 2026-10-26)."""
    if note and not note.get("released"):
        _print(f"camera: {note['text']}")
