# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Live view (HDMI preview; spec 001 FR-012): the latest PREVIEW frame for aiming and focus, and the guard that
refuses a preview frame as a measurement image, a record file or an analysis input. Qt-free."""
from __future__ import annotations

from kdic_gui.acquire.port import LiveFrame
from kdic_gui.acquire.texts import PREVIEW_BANNER, refuse


class LivePreview:
    def __init__(self) -> None:
        self.frame: LiveFrame | None = None
        self.off_reason: str | None = "live view is off: choose a camera first"

    def update(self, frame: LiveFrame) -> None:
        if frame.label != "PREVIEW":
            raise ValueError(f"a live-view frame must carry the PREVIEW label, got {frame.label!r}")
        self.frame, self.off_reason = frame, None

    def stop(self, reason: str) -> None:
        self.frame, self.off_reason = None, reason

    def banner(self) -> str:
        return PREVIEW_BANNER


def refuse_as_input(obj, use: str = "analysis"):
    """Raise the R-LIVEVIEW refusal for any use of a preview frame other than looking at it."""
    source = getattr(obj, "source", "live view")
    raise refuse("R-LIVEVIEW", f"a {source} PREVIEW frame was offered as {use} input; preview frames are for "
                               f"aiming and focus only", use=use)
