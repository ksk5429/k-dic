# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Python's cyclic garbage collector on the GUI thread only (review round 1, RB2).

With automatic collection on, a collection starts on whichever thread allocates past the threshold, often the
engine or acquisition worker, and it can then destroy GUI-thread Qt objects on that thread (a known PySide hazard;
the inferred cause of the worker hangs seen in the tests). `GuiThreadGC` turns automatic collection off and collects
on a GUI-thread timer instead, generation by generation as the thresholds say (the pattern of
`pyqtgraph.util.garbage_collector`). `collect_due()` is the same step for the test session's teardown.
"""
from __future__ import annotations

import gc

_THRESHOLDS = gc.get_threshold()
_active: "GuiThreadGC | None" = None


def collect_due(thresholds: tuple[int, ...] = _THRESHOLDS) -> int:
    """Collect the generations whose counts passed their thresholds; call it on the GUI thread only."""
    found = 0
    for generation, (count, limit) in enumerate(zip(gc.get_count(), thresholds)):
        if count <= limit:
            break
        found += gc.collect(generation)
    return found


class GuiThreadGC:
    """Automatic collection off; a timer on the GUI thread collects every `interval_s`. `stop()` undoes both."""

    def __init__(self, parent=None, interval_s: float = 1.0) -> None:
        from PySide6.QtCore import QTimer  # noqa: PLC0415
        global _active
        self._was_enabled = gc.isenabled()
        gc.disable()
        self.timer = QTimer(parent)
        self.timer.setObjectName("kdic_gui_thread_gc")
        self.timer.timeout.connect(collect_due)
        self.timer.start(int(interval_s * 1000))
        _active = self

    def stop(self) -> None:
        global _active
        self.timer.stop()
        if self._was_enabled:
            gc.enable()
        if _active is self:
            _active = None


def active() -> GuiThreadGC | None:
    return _active
