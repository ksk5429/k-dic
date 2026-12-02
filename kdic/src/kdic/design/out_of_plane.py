"""The false strain of an out-of-plane motion in 2D DIC (KR-085, KR:884; plan S9 part D, D0; the one owner of the
formula, which track A's predicted_oop_bias and the KR-205 design calculator call).

A pin-hole camera images a planar object at stand-off d1. A rigid out-of-plane translation delta changes the image
scale from m1 to m2, and 2D DIC reads the change as a uniform in-plane strain (GPG2 Example 2.1, Eqn. 2.1a-c,
E2p:1667-1692):

    false strain = (m2 - m1) / m1 = d1 / (d1 + delta) - 1

delta > 0 is away from the camera, which gives a negative (apparent compressive) strain; delta < 0 is towards the
camera and gives a positive one. The value is a fraction (multiply by 100 for %, by 1e6 for microstrain).

Provenance: written from KDIC_REQUIREMENTS.md KR-085 and KR-205 and GPG2 Eqn. 2.1c (E2p:1684-1689); the I0 stub's
signature is kept. No third-party code.
"""
from __future__ import annotations

import math
import numbers

__all__ = ["false_strain"]


def _length(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number in mm, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    return out


def false_strain(d1_mm, delta_mm) -> float:
    """d1 / (d1 + delta) - 1, delta > 0 away from the camera (KR-085, GPG2 Eqn. 2.1c).

    d1_mm: the stand-off distance from the camera's pin hole (lens) to the object, > 0.
    delta_mm: the signed out-of-plane translation; the object must stay in front of the camera (d1 + delta > 0).
    Returns the false strain as a fraction.
    """
    d1 = _length("d1_mm", d1_mm)
    delta = _length("delta_mm", delta_mm)
    if d1 <= 0.0:
        raise ValueError(f"d1_mm (the stand-off) must be > 0, got {d1}")
    if d1 + delta <= 0.0:
        raise ValueError(f"d1_mm + delta_mm must be > 0 (the object stays in front of the camera), got {d1 + delta}")
    return d1 / (d1 + delta) - 1.0
