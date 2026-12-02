# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""What a run has found so far, in words (RQ7b; D-166): the points kept, marked (a warning mark of the register, by
mark; T8-FLAGS item 6), the information bits (not marks) and the points lost (by reason) of each finished image,
from the engine's read-only frame reports (`kdic.frame_reports`), and a short summary of the settings the run uses.
Nothing is computed here but counts of the engine's own arrays and sums of its counts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from kdic_gui.screens.analyse import backend  # the register through the only door (lead ruling 251 (b)1)
from kdic_gui.screens.analyse.model.quality import counted, flag_label, is_warning, percent

NOT_REPORTED = ("Points kept, marked and lost: this engine does not report them while a run goes; they are shown "
                "when the run ends (steps 4 and 5).")
WAITING = "Points kept, marked and lost: no image is finished yet."


class RunCounts:
    """The frame reports of one run, in the run's order. `images`: the run's image names, the reference first."""

    def __init__(self, images: list[str], status_text: Callable[[int], str]) -> None:
        self.images = [Path(str(p)).name for p in images]
        self._status_text = status_text
        self.reports: list = []

    @property
    def n_frames(self) -> int:
        return max(0, len(self.images) - 1)

    def add(self, report) -> None:
        self.reports.append(report)

    def name(self, frame: int) -> str:
        return self.images[frame] if 0 < frame < len(self.images) else f"image {frame}"

    @staticmethod
    def _marked(r) -> int:
        """The kept points of a report that carry a warning mark, from its own status and flags arrays."""
        kept = np.asarray(r.status) == 0
        return int(backend.flag_register().marked(r.flags, kept).sum())

    @staticmethod
    def _split(by_flag) -> tuple[dict, dict]:
        marks = {flag_label(n): int(m) for n, m in by_flag.items() if is_warning(n)}
        return marks, {flag_label(n): int(m) for n, m in by_flag.items() if not is_warning(n)}

    def _frame_text(self, r) -> str:
        text = f"{r.kept} of {r.n_points} points kept ({percent(r.kept, r.n_points)} %)"
        marked = self._marked(r)
        marks, told = self._split(r.kept_by_flag)
        if marked:
            text += f", {marked} of them with a warning mark ({counted(marks)})"
        elif r.kept:
            text += ", none of them with a warning mark"
        if told:
            text += f"; information, not a warning: {counted(told)}"
        if r.lost:
            reasons = counted({self._status_text(int(c)): n for c, n in r.lost_by_status.items()})
            text += f"; {r.lost} lost ({reasons})"
        else:
            text += "; none lost"
        return text + "."

    def latest_text(self) -> str:
        if not self.reports:
            return WAITING
        r = self.reports[-1]
        return f"Latest image, {r.frame} of {self.n_frames} ({self.name(r.frame)}): {self._frame_text(r)}"

    def total_text(self) -> str:
        """Every finished image together, and the images that have no kept point (a field that emptied)."""
        if not self.reports:
            return ""
        n = len(self.reports)
        points = sum(r.n_points for r in self.reports)
        kept, marked = sum(r.kept for r in self.reports), sum(self._marked(r) for r in self.reports)
        lost = points - kept
        by_flag: dict[str, int] = {}
        by_reason: dict[str, int] = {}
        for r in self.reports:
            for name, m in r.kept_by_flag.items():
                by_flag[name] = by_flag.get(name, 0) + int(m)
            for code, m in r.lost_by_status.items():
                words = self._status_text(int(code))
                by_reason[words] = by_reason.get(words, 0) + int(m)
        marks, told = self._split(by_flag)
        text = (f"So far, {n} of {self.n_frames} images: {kept} of {points} point results kept "
                f"({percent(kept, points)} %)")
        text += (f", {marked} of them with a warning mark ({counted(marks)})" if marked
                 else ", none of them with a warning mark")
        text += f"; information, not a warning: {counted(told)}" if told else ""
        text += f"; {lost} lost ({counted(by_reason)})." if lost else "; none lost."
        empty = [self.name(r.frame) for r in self.reports if r.kept == 0]
        if empty:
            verb = "has" if len(empty) == 1 else "have"
            text += f" Warning: {len(empty)} of them {verb} no kept point ({', '.join(empty)})."
        return text

    def text(self) -> str:
        return " ".join(t for t in (self.latest_text(), self.total_text()) if t)


def settings_summary(spec, n_points: int | None = None) -> str:
    """The run's chosen settings in two lines, read from what is sent to the engine (`RunSpec`)."""
    s = spec.settings
    n_images = len(spec.images)
    mode = str(getattr(getattr(s, "reference", None), "mode", "single"))
    how = {"single": "each image against the reference", "incremental": "each image against the one before it, "
           "the steps added up"}.get(mode, mode)
    parts = [f"{n_images - 1} image{'s' if n_images != 2 else ''} against the reference {spec.reference_name} "
             f"({mode}: {how})"]
    subset, points = getattr(s, "subset", None), getattr(s, "points", None)
    grid = f"subset {subset.size} px" if subset is not None else "subset: the engine's default"
    if points is not None and getattr(points, "spacing", None):
        grid += f", step {points.spacing} px"
    if n_points:
        grid += f", {n_points} points in the region of interest"
    parts.append(grid)
    family = getattr(getattr(s, "shape_function", None), "family", None)
    criterion = getattr(getattr(s, "criterion", None), "name", None)
    if family or criterion:
        parts.append(", ".join(x for x in (f"shape function {family}" if family else "",
                                           f"criterion {criterion}" if criterion else "") if x))
    qoi = getattr(s, "qoi", None)
    if qoi is not None and getattr(qoi, "has_strain", False):
        kind = getattr(qoi.strain_method, "kind", qoi.strain_method)
        parts.append(f"strain {kind}, {qoi.measure}")
    else:
        parts.append("displacement only (no strain)")
    scale = getattr(s, "scale", None)
    if scale is None:
        parts.append("no image scale (results in px)")
    else:
        x, y = float(scale.px_per_mm_x), float(getattr(scale, "px_per_mm_y", scale.px_per_mm_x))
        size = f"{x:g} px/mm" if x == y else f"x {x:g} px/mm, y {y:g} px/mm"
        parts.append(f"scale {size} (results in mm, px beside)")
    n_static = len(spec.static_images)
    parts.append(f"{n_static} static image{'s' if n_static != 1 else ''} for the noise floor" if n_static
                 else "no static images (no noise floor)")
    return "Settings of this run: " + "; ".join(parts) + "."
