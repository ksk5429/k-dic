# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The units the results are shown and exported in (LR1.0 P4, D-78; KR-103; spec 004 FR-020, FR-021).

Lengths (x, y, u, v, sigma_u, sigma_v) in px, mm or µm; strain in 1 (as the engine gives it), % or µε. Every number
stays the engine's: a unit only multiplies it by a factor, and the engine's own files keep px and 1. A length in mm is
px divided by its own axis's scale: x, u and sigma_u by Scale x, y, v and sigma_v by Scale y (P3), then mm to the unit
by KR-103's rule `value_in_unit = value_mm * factor`, with kdic's mm factor (`kdic.conventions.UNIT_FACTORS_FROM_MM`;
the GUI may not import that module, so the test of this module checks every factor both tables name). kdic's table has
no µm, so µm is this module's own entry, 1000 per mm. Without an image scale, mm and µm are refused, never guessed.
"""
from __future__ import annotations

from dataclasses import dataclass

LENGTH_UNITS = ("px", "mm", "µm")
STRAIN_UNITS = ("1", "%", "µε")
# KR-103: value_in_unit = value_mm * factor. Why µm is the GUI's own entry (GAUGE item 7): kdic's table
# (kdic.conventions.UNIT_FACTORS_FROM_MM) has no µm, and the GUI imports kdic only in backend.py (another lane's file;
# test_boundaries), so it cannot read the table here. The test of this module pins mm to kdic's factor, µm to 1000
# times it, and fails if kdic gains a µm entry (the GUI then takes kdic's factor through the backend).
LENGTH_FACTORS_FROM_MM = {"mm": 1.0, "µm": 1000.0}
STRAIN_FACTORS = {"1": 1.0, "%": 100.0, "µε": 1.0e6}
_TAGS = {"px": "px", "mm": "mm", "µm": "um", "1": "1", "%": "pct", "µε": "ue"}


class UnitsRefused(ValueError):
    """A unit that cannot be shown for this run (mm or µm without an image scale)."""


def allowed_lengths(scale) -> tuple[str, ...]:
    return LENGTH_UNITS if scale is not None and scale.given else ("px",)


@dataclass(frozen=True)
class Units:
    length: str = "px"
    strain: str = "1"

    def __post_init__(self) -> None:
        if self.length not in LENGTH_UNITS:
            raise ValueError(f"length unit {self.length!r} is not one of {LENGTH_UNITS}")
        if self.strain not in STRAIN_UNITS:
            raise ValueError(f"strain unit {self.strain!r} is not one of {STRAIN_UNITS}")

    @property
    def native(self) -> bool:
        """The engine's own units (px and 1): nothing is converted."""
        return self.length == "px" and self.strain == "1"

    def unit(self, kind: str, native: str) -> str:
        return {"length": self.length, "strain": self.strain}.get(kind, native)

    def factor(self, kind: str, axis: str | None, scale) -> float:
        """What a value of this kind (length on `axis`, strain, or anything else) is multiplied by."""
        if kind == "strain":
            return STRAIN_FACTORS[self.strain]
        if kind != "length" or self.length == "px":
            return 1.0
        if scale is None or not scale.given:
            raise UnitsRefused(f"{self.length} needs an image scale (set it in step 3 before the run); this run has "
                               "none, so its lengths are in px only")
        return LENGTH_FACTORS_FROM_MM[self.length] / scale.px_per_mm(axis)

    def along(self, ux: float, uy: float, scale) -> float:
        """The factor of a length along the unit direction (ux, uy) in px: each component by its own axis."""
        if self.length == "px":
            return 1.0
        fx, fy = self.factor("length", "x", scale), self.factor("length", "y", scale)
        return float((ux * fx) ** 2 + (uy * fy) ** 2) ** 0.5

    def tag(self) -> str:
        """An ASCII name of the two units, for file names: `mm_ue`, `um_pct`."""
        return f"{_TAGS[self.length]}_{_TAGS[self.strain]}"
