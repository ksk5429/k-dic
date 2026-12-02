# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The image scale (data-model §4; FR-015; KR-103): typed with its source and, if known, its uncertainty.

Without a scale, results are in pixels and say so; with one, lengths show in pixels and mm. An uncertainty the
member does not give stays unknown: `kdic.Scale` gets None (never 0, lead rulings 101 (d), 104 (b)) and the run
carries the label "scale uncertainty: not provided". A typed 0 is a stated 0 and reaches the engine as 0.0.

RQ7a item 1 (D-166c, D-166d): `from_width` makes the scale from something of known width in the image (the specimen's
own width), and `basis` keeps the words of where a helper's scale comes from ("known width 20 mm over 360.2 px").
Once a scale is given, the window shows and exports lengths in mm, with px beside them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from kdic_gui.screens.analyse.model import refusals as R

SOURCES = {"calibration_target": "calibration target", "fiducials": "two marked points a known distance apart",
           "fov_estimate": "field-of-view estimate"}
U_NOT_PROVIDED = "scale uncertainty: not provided"
IN_MM = "Results are shown and exported in mm, with px beside them."


def _positive(name: str, value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a number greater than zero, got {value!r}")
    return value


def _not_negative(name: str, value) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"the standard uncertainty of {name} must be zero or more, got {value!r}")
    return value


class ScaleRefused(Exception):
    def __init__(self, refusal: R.ShownRefusal) -> None:
        super().__init__(refusal.text())
        self.refusal = refusal


@dataclass(frozen=True)
class ScaleInput:
    px_per_mm_x: float | None = None
    px_per_mm_y: float | None = None        # None: the same as x (square pixels)
    u_x: float | None = None
    u_y: float | None = None
    source: str | None = None
    basis: str | None = None                # a helper's words: what the scale was made from (kept in the project)

    @classmethod
    def from_width(cls, width_px, width_mm, *, u_width_px=None, u_width_mm=None, points=None) -> ScaleInput:
        """Something of known width in the image (D-166d): scale = width in px / width in mm, source "fiducials"
        (its two edges are the two marked points), with the words in `basis`. The scale's standard uncertainty
        follows from the two widths' own when one is given (first order, independent):
        u = scale * sqrt((u_px / px)^2 + (u_mm / mm)^2); none given leaves it unknown, never 0. `points`: the two
        clicked edge points, kept in the words."""
        px, mm = _positive("the width in px", width_px), _positive("the known width in mm", width_mm)
        u_px, u_mm = _not_negative("the width in px", u_width_px), _not_negative("the known width in mm", u_width_mm)
        scale = px / mm
        u = None if u_px is None and u_mm is None else scale * math.hypot((u_px or 0.0) / px, (u_mm or 0.0) / mm)
        basis = (f"known width {mm:g} mm" + ("" if u_mm is None else f" ± {u_mm:g} mm") + f" over {px:g} px"
                 + ("" if u_px is None else f" ± {u_px:g} px"))
        if points is not None:
            (x1, y1), (x2, y2) = points
            basis += f", from ({x1:g}, {y1:g}) to ({x2:g}, {y2:g}) px"
        return cls(px_per_mm_x=scale, u_x=u, source="fiducials", basis=basis)

    @classmethod
    def from_points(cls, p1, p2, *, distance_mm: float) -> ScaleInput:
        """Two points marked a known distance apart (source "fiducials"; deferrable item 2, FR-015)."""
        d_px = ((float(p2[0]) - float(p1[0])) ** 2 + (float(p2[1]) - float(p1[1])) ** 2) ** 0.5
        if d_px == 0:
            raise ValueError("the two points must be distinct")
        if not distance_mm > 0:
            raise ValueError("the known distance must be greater than zero (mm)")
        return cls(px_per_mm_x=d_px / float(distance_mm), source="fiducials")

    @property
    def given(self) -> bool:
        return self.px_per_mm_x is not None

    def _y(self) -> float:
        return self.px_per_mm_x if self.px_per_mm_y is None else self.px_per_mm_y

    def to_kdic(self, engine):
        if not self.given:
            return None
        for name, value in (("x", self.px_per_mm_x), ("y", self._y())):
            if not value > 0:
                raise ScaleRefused(R.own("the scale must be greater than zero (px per mm)",
                                         f"the {name} scale is {value} px/mm.", "Type the scale in px per mm.",
                                         "Press Apply scale again.", "scale"))
        if self.source not in SOURCES:
            raise ScaleRefused(R.own("a typed scale needs its source (FR-015)",
                                     "no source was chosen for the scale.",
                                     "Choose where the scale comes from: " + ", ".join(SOURCES.values()) + ".",
                                     "Press Apply scale again.", "scale"))
        ux = None if self.u_x is None else float(self.u_x)
        uy = ux if self.u_y is None else float(self.u_y)
        return engine.Scale(float(self.px_per_mm_x), float(self._y()), ux, uy, self.source)

    def units(self) -> str:
        return "px and mm" if self.given else "px"

    def labels(self) -> tuple[str, ...]:
        return (U_NOT_PROVIDED,) if self.given and self.u_x is None else ()

    def origin(self) -> str:
        """Where the scale comes from, in words: its source and, for a helper's scale, what it was made from."""
        source = SOURCES.get(self.source, "none")
        return f"{source} ({self.basis})" if self.basis else source

    def describe(self) -> str:
        if not self.given:
            return "No image scale: results are in pixels."
        u = "not provided" if self.u_x is None else f"{self.u_x:g} px/mm"
        return (f"Scale {self.px_per_mm_x:g} px/mm (x), {self._y():g} px/mm (y); source: "
                f"{self.origin()}; standard uncertainty: {u}. {IN_MM}")

    def px_per_mm(self, axis: str) -> float:
        """The scale of one image axis: x (columns: x, u, sigma_u) or y (rows: y, v, sigma_v) (LR1.0 P3)."""
        if not self.given:
            raise ValueError("no image scale: lengths are in px only")
        if axis not in ("x", "y"):
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        return float(self.px_per_mm_x) if axis == "x" else float(self._y())

    @property
    def anisotropic(self) -> bool:
        return self.given and self._y() != self.px_per_mm_x

    def length_text(self, px: float, axis: str) -> str:
        if not self.given:
            return f"{px:.1f} px"
        return f"{px:.1f} px ({px / self.px_per_mm(axis):.3f} mm)"
