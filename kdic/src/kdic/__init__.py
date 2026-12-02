"""K-DIC: 2D subset digital image correlation that reports the iDICs GPG analysis parameters with every result.

Distribution `pykdic` (BSD-3-Clause), import name `kdic` (D-13, D-36). Copyright (c) 2026 Kyeong-Sun Kim (D-32).
Plan S1 builds the data model and the contracts; the correlation itself starts in plan S5-S7.

The data model's names and modules, like the public API's, are imported on first use (lead ruling 124 (b)): the
k-dic.exe window reads its label from kdic.release (ruling 78 (c)) before its first paint, so `import kdic.release`
runs no more of the package than this file and that module.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "0.1.0.dev1"

if TYPE_CHECKING:
    from kdic.execution import Execution
    from kdic.hardware import CameraCalibration, HardwareRecord
    from kdic.settings import (
        ROI, Acceptance, AnalysisSettings, AutoUpdate, Compat, Criterion, Discontinuity, GPGRuleWarning, ImageOp,
        Interpolant, Mask, PointSet, Propagation, QOIProcessing, Reference, Scale, Seeding, ShapeFunction, Solver,
        StrainMethod, Subset, band, lattice, line, points,
    )

__all__ = [
    "Acceptance", "AnalysisSettings", "AutoUpdate", "CameraCalibration", "Compat", "Criterion", "Discontinuity",
    "Execution",
    "GPGRuleWarning", "HardwareRecord", "ImageOp", "Interpolant", "Mask", "PointSet", "Propagation",
    "QOIProcessing", "ROI", "Reference", "Scale", "Seeding", "ShapeFunction", "Solver", "StrainMethod", "Subset",
    "__version__", "band", "lattice", "line", "points",
]

# Each data-model name of __all__ and the module it comes from; the modules this file imported before ruling 124 (b)
_MODEL = {"Execution": "kdic.execution", "CameraCalibration": "kdic.hardware", "HardwareRecord": "kdic.hardware",
          **{name: "kdic.settings" for name in __all__
             if name not in ("Execution", "CameraCalibration", "HardwareRecord", "__version__")}}
_MODEL_MODULES = ("execution", "hardware", "settings", "settings_match", "settings_solve")


def __getattr__(name: str):
    """The data model's names and modules, and the public API names that command modules declare (`kdic.api`), loaded
    on first use. A dunder name loads nothing: PySide6's import hook asks `hasattr(kdic, "__wrapped__")` (through
    inspect.unwrap) of every module imported under it, which must not import the engine (lead ruling 124 (b))."""
    if name in _MODEL:
        value = getattr(importlib.import_module(_MODEL[name]), name)
        globals()[name] = value
        return value
    if name in _MODEL_MODULES:
        return importlib.import_module(f"kdic.{name}")
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(f"module 'kdic' has no attribute {name!r}")
    if name == "api":
        return importlib.import_module("kdic.api")
    api = importlib.import_module("kdic.api")
    if name in api.__all__:
        return getattr(api, name)
    raise AttributeError(f"module 'kdic' has no attribute {name!r}")
