"""The kdic-gui.exe shell: the main window (`window`), the screen registry (`registry`) and the shared context."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShellContext:
    """What the shell hands every screen's `create(context)`."""

    version: str
    label: str
    frozen: bool
