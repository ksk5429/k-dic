"""Acquire tab (placeholder): lane ACQ replaces this module with the acquisition screens of spec 001."""
from __future__ import annotations

from kdic_gui.screens._placeholder import placeholder

TITLE = "Acquire"
ORDER = 10


def create(context):
    return placeholder(TITLE, "Training mode, devices, live view, settings check and sealed records "
                       "(spec 001) come here. Not in this training build yet.", context)
