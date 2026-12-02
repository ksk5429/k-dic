"""The measures of a run in the `kdic.api` facade (contracts/kdic_engine_api.md 7, 8): `strain` of a run's result
(FR-022) and the `noise_floor` of static images (FR-023, D-64c). `kdic.api_run` re-exports every name here.

Provenance: moved unchanged in behaviour by the TRAIN9 T9-SPLIT builder (gap G18, ruling 4361 q6) from `api_run.py`
(written by the lane API builder from spec 002 FR-022, FR-023 and the contract, specification level, over ENG-3's
`metrology/strain.py` and `metrology/floors.py`); no third-party code. The facade computes no number: every array is
the engine's.
"""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass

import numpy as np

from kdic.commands import analyse as an
from kdic.metrology import floors
from kdic.metrology.strain import strain_for_result
from kdic.result import StrainResult
from kdic.settings import AnalysisSettings, GPGRuleWarning, QOIProcessing

NOT_MEASURED = "not measured (no static images)"


# ------------------------------------------------------------------ strain (contract 7, FR-022)
@dataclass(frozen=True, eq=False)
class Strain(StrainResult):
    """ENG-3's strain of a run as the S1 `StrainResult` (so `kdic.export_result(..., strain=)` takes it), plus the
    per-point strain status (0 = OK), flags, the label naming measure, method and VSG, and the full StrainField."""

    status: np.ndarray
    flags: np.ndarray
    label: str
    detail: object


def _quiet(make_settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)        # the run's own settings: warned when it was made
        return make_settings()


def strain(result, method, *, measure: str = "small", window_points: int | None = None, scale=None) -> Strain:
    """Strain of a `kdic.analyse` result by `method` (a `kdic.StrainMethod`: WG, CD, PLS order 1 or 3, or
    FE_triangle), with the run's subset and step (`metrology.strain.strain_for_result`, which hands FE_triangle to
    track F's `strain_fe`). Failed points are excluded and stay NaN."""
    if "settings" not in result.blocks:
        raise ValueError("the result has no 'settings' block; compute strain of a result of kdic.analyse")
    base = _quiet(lambda: AnalysisSettings.from_document(result.blocks["settings"]))
    quantities = base.qoi.quantities if base.qoi.has_strain else "both"
    qoi = QOIProcessing(quantities=quantities, strain_method=method, measure=measure, window_points=window_points)
    changes = {"qoi": qoi} if scale is None else {"qoi": qoi, "scale": scale}
    f = strain_for_result(result, _quiet(lambda: dataclasses.replace(base, **changes)))
    s = f.strain
    return Strain(s.measure, s.gpg_method, s.window_points, s.vsg_px, s.dudx, s.dudy, s.dvdx, s.dvdy, s.exx, s.eyy,
                  s.exy, f.status, f.flags, f.label, f)


# ------------------------------------------------------------------ noise_floor (contract 8, FR-023, D-64c)
@dataclass(frozen=True, eq=False)
class NoiseFloor:
    status: str                          # "measured" or "not measured (no static images)"
    spatial: dict | None                 # component -> sigma (k = 1): u_px, v_px, exx, eyy, exy
    temporal: dict | None
    settings_id: str
    n_static: int
    report: floors.FloorReport           # ENG-3's report (rows at k = 1 and 3, labels, text())


def _key(component: str) -> str:
    return f"{component}_px" if floors.UNITS[component] == "px" else component


def noise_floor(static_images, settings, *, roi_mask_image=None, execution=None, progress=None,
                cancel=None) -> NoiseFloor:
    """The noise floor of the static images, analysed with exactly the run's `settings` (ENG-3's `static_floor`
    over `kdic.analyse`): two images give the spatial floor only, three or more the temporal floor too; none,
    "not measured (no static images)"; one is refused (ValueError). A measured floor's settings_id is the floor run's
    effective settings (one stamp, lead ruling 112 (b)(4)), which A10 binds to `settings`."""
    images = list(static_images)
    report = floors.static_floor(images or None, settings, analyse=an.analyse, roi_mask_image=roi_mask_image,
                                 execution=execution, progress=progress, cancel=cancel)
    if not report.measured:
        return NoiseFloor(NOT_MEASURED, None, None, settings.settings_id, 0, report)
    comps = report.floor.components
    spatial = {_key(c.component): c.spatial_sigma for c in comps}
    temporal = {_key(c.component): c.temporal_sigma for c in comps if c.temporal_sigma is not None} or None
    return NoiseFloor("measured", spatial, temporal, report.floor.settings_id, len(images), report)
