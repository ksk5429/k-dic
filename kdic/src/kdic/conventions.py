"""Convention block of every output and unit factors (ARCH 4.4; KR-100, KR-102, KR-103).

Provenance: written from KDIC_ARCHITECTURE.md 4.4 and validation/contracts/RESULTS_SCHEMA_v2.md section 4
(specification level); no third-party code.

- 0-based indices; (0, 0) is the centre of the top-left pixel; x = column (right), y = row (down); px.
- Results on the reference configuration: total Lagrangian displacement from image 0,
  deformed(X + d(X)) = reference(X); u > 0 right, v > 0 down.
- Gradients du_i/dX_j in the reference frame (F - I); shear as the tensor component; angles positive
  from +x towards +y (clockwise on screen).
"""
from __future__ import annotations

import copy
import math
from fractions import Fraction
from typing import Any, Mapping

_BLOCK: dict[str, Any] = {
    "index_base": 0, "integer_at": "center", "x": "column", "y": "row", "y_down": True,
    "length_unit": "px", "points": "reference", "displacement": "lagrangian_total_from_image0",
    "gradient": "d/dX, reference frame (F - I)", "shear": "tensor",
    "angle_positive": "+x towards +y (clockwise on screen)",
    "dicbench": {"x0": 0, "y0": 0, "scale": 1, "y_up": False, "sign": 1, "points": "reference", "shear": "tensor"},
}

# Taylor's 1/2 convention (GDR KR-022): written into meta.native_convention_note of every K-DIC result file.
QUADRATIC_NOTE = ("quadratic shape-function parameters are true derivatives (Taylor's 1/2 convention): "
                  "u(dx, dy) = u + u_x dx + u_y dy + 1/2 u_xx dx^2 + u_xy dx dy + 1/2 u_yy dy^2")

# KR-103 unit factors: value_in_unit = value_mm * factor (rounded reciprocals; `mm_to` divides by MM_PER_UNIT).
UNIT_FACTORS_FROM_MM: Mapping[str, float] = {"mm": 1.0, "cm": 0.1, "m": 0.001, "in": 1 / 25.4, "ft": 1 / 304.8}

# KR-103 length of one unit in mm, exact by definition as written (the inch is 25.4 mm; lead ruling 53 1.11 (r)).
MM_PER_UNIT: Mapping[str, float] = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}


def convention_block() -> dict[str, Any]:
    """A fresh copy of the one convention block every output carries (equal to the contract's)."""
    return copy.deepcopy(_BLOCK)


def dicbench_convention_fields(block: Mapping[str, Any]) -> dict[str, Any]:
    """The keyword arguments of a dicbench `Convention`, rebuilt from a convention block alone (KR-102).

    Raises ValueError when the block is not the K-DIC block, because then its sub-block cannot be trusted.
    """
    if dict(block) != _BLOCK:
        diff = sorted(k for k in set(block) | set(_BLOCK) if block.get(k) != _BLOCK.get(k))
        raise ValueError(f"convention block differs from the K-DIC contract in: {diff}")
    return dict(block["dicbench"])


def mm_to(value_mm: float, unit: str) -> float:
    """Convert a length in mm to `unit` (KR-103): the float nearest to value_mm / (the unit's exact length in mm).

    The length is read as the decimal it prints as and divided by the factor as written, in exact rational
    arithmetic, so 25.4 mm is exactly 1 in and a length typed in a unit and put into mm returns unchanged.
    """
    if unit not in MM_PER_UNIT:
        raise ValueError(f"unknown unit {unit!r}; known: {sorted(MM_PER_UNIT)}")
    value = float(value_mm)
    if not math.isfinite(value):
        return value / MM_PER_UNIT[unit]
    return float(Fraction(repr(value)) / Fraction(repr(MM_PER_UNIT[unit])))
