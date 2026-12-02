# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The engine's read-only frame reports on their way to the window (RQ7b; D-166).

`kdic.frame_reports(callback)` reports each frame a run finishes: points kept, flagged (by flag) and lost (by
status), with the frame's displacement. `watched(engine)` is the run call of the pipeline's analyse job: the engine's
`run_analysis` inside that block, the reports sent through the job's own `progress` callable, so they reach the
window's thread on the worker's queued signal like every progress event. An engine without `frame_reports` (an
older build) runs as before, and step 4 then says that the counts come at the run's end. The reports change nothing
in the run: its arguments, its result and its folder are those of `run_analysis` alone.
"""
from __future__ import annotations

from typing import Callable


def is_report(p) -> bool:
    """A frame report (not a progress event): it carries the frame's counts."""
    return hasattr(p, "kept_by_flag") and hasattr(p, "lost_by_status")


def reports_frames(engine) -> bool:
    return bool(engine.has("frame_reports"))


def watched(engine) -> Callable[..., object]:
    """The analyse job's call (module docstring). The worker gives it `cancel` and `progress` as to any engine call."""
    run = engine.get("run_analysis")
    if not reports_frames(engine):
        return run
    watch = engine.get("frame_reports")

    def run_analysis_watched(*, progress=None, **kwargs):
        if progress is None:
            return run(**kwargs)
        with watch(progress):
            return run(progress=progress, **kwargs)
    return run_analysis_watched


def flag_names(engine) -> dict[int, str]:
    """The engine's flag bits (value -> name); none when the engine does not name them."""
    return dict(engine.get("flag_names")()) if engine.has("flag_names") else {}
