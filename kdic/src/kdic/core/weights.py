"""Subset weights: the weight-descriptor interface (ARCH 6 row 10; KR-208 interface; plan S6).

Provenance: written from GPG row A6 (subset shape and weighting, `kdic.settings.Subset`) and ARCH 6 row 10; the
windows themselves are S5's equivalent-kernel windows (`kdic.theory.windows`), so the solver and the predictor
weight the same pixel set by construction. No third-party code.

v0.1 has uniform weights only, on a square subset or on the theory disc of radius S/2 (shape "circle"). Gaussian
(GPG 5.2.5) and Epanechnikov weights arrive in plan S10.6 (KR-208 is Should (v1.0)); asking for them names the
step. Weight arrays are (S, S) with row index = dy and column index = dx, 0 outside the support, read-only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kdic.settings_match import check_choice
from kdic.theory import windows

WEIGHTINGS = ("uniform",)
SHAPES = ("square", "circle")
_LATER = {"gaussian": "S10.6", "epanechnikov": "S10.6"}
_WINDOW = {"square": "square", "circle": "disc"}          # GPG A6 subset shape -> theory window


@dataclass(frozen=True)
class WeightDescriptor:
    """Weighting of one subset: which pixels it uses (support) and their weights."""

    weighting: str = "uniform"
    shape: str = "square"

    def __post_init__(self) -> None:
        check_choice("Subset.weighting", self.weighting, WEIGHTINGS, later=_LATER)
        check_choice("Subset.shape", self.shape, SHAPES)

    @classmethod
    def from_settings(cls, subset) -> WeightDescriptor:
        """From GPG row A6 (`AnalysisSettings.subset`)."""
        return cls(subset.weighting, subset.shape)

    @property
    def window(self) -> str:
        """The `kdic.theory.windows` window that defines these weights."""
        return _WINDOW[self.shape]

    @property
    def is_uniform(self) -> bool:
        return self.weighting == "uniform"

    def values(self, size: int) -> np.ndarray:
        """Read-only (S, S) float64 weights; an even or too small size raises (KR-026)."""
        return windows.window_weights(size, self.window)

    def support(self, size: int) -> np.ndarray:
        """Read-only (S, S) bool: the pixels the subset uses."""
        s = self.values(size) > 0
        s.setflags(write=False)
        return s

    def describe(self, size: int) -> str:
        """Plain-words GPG row A6 text."""
        return windows.describe(self.window, size)
