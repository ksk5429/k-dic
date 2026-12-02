"""`AnalysisSettings` is GPG Table 6.2, field by field (ARCH 4.1; KR-026, KR-111, KR-200, KR-202).

Provenance: written from KDIC_ARCHITECTURE.md 4.1 and validation/GPG_NOTES.md Table B (specification level);
no third-party code.

Every field carries `metadata={"gpg": <row>}`; the Table 6.2 emitter iterates over the fields, so a report
cannot omit a setting. `settings_id` is the sha256 of the canonical JSON (sorted keys, repr-exact floats) of
every field except the ROI extent, the point coordinates or line position, the scale and the settings
provenance; the point-set spacing (the step) is included (GPG2:3313-3316; GDR:82), and the guide step enters
as its value, so "auto" equals the explicit ceil(S / 2) (ARCH 4.1, 6.2). `displacement_floor_key`
is the same hash without the spacing, used only to print STEP-RELAXED for a displacement-only QOI.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import types
import typing
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

from kdic.hardware import CameraCalibration
from kdic.settings_match import (
    Acceptance, AdaptiveSubset, AutoUpdate, Criterion, ImageOp, Interpolant, PointSet, Reference, Subset, band,
    check_choice, lattice, line, points,
)
from kdic.settings_solve import (
    ROI, Compat, Discontinuity, Mask, Propagation, QOIProcessing, Scale, Seeding, SeedRescue, ShapeFunction, Solver,
    StrainMethod, seed_window,
)

__all__ = [
    "Acceptance", "AdaptiveSubset", "AnalysisSettings", "AutoUpdate", "CameraCalibration", "Compat", "Criterion",
    "Discontinuity",
    "GPGRuleWarning",
    "ImageOp", "Interpolant", "Mask", "PointSet", "Propagation", "QOIProcessing", "ROI", "Reference", "Scale",
    "SeedRescue", "Seeding", "ShapeFunction", "Solver", "StrainMethod", "Subset", "band", "canonical_json", "lattice",
    "line", "points",
]

SETTINGS_SCHEMA = "kdic-settings/1"
ORIGINS = ("user", "advisor", "default")
_NOT_IN_ID = ("roi", "scale", "provenance_of_choice")


class GPGRuleWarning(UserWarning):
    """A GPG rule of thumb is not met; a warning, never an error (KR-026)."""


def canonical_json(obj: Any) -> str:
    """Sorted keys, no whitespace, repr-exact floats, ASCII, NaN refused."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _gpg(row: str, default: Any):
    return field(default=default, metadata={"gpg": row})


@dataclass(frozen=True)
class AnalysisSettings:
    image_filtering: tuple[ImageOp, ...] = _gpg("A2", ())
    optical_lowpass: str = _gpg("kdic.optical_lowpass", "unknown")
    reference: Reference = _gpg("A3", Reference())
    interpolant: Interpolant = _gpg("A4", Interpolant())
    criterion: Criterion = _gpg("A5", Criterion())
    acceptance: Acceptance = _gpg("kdic.acceptance", Acceptance())
    subset: Subset = _gpg("A6", Subset())
    points: PointSet | None = _gpg("A7", None)            # None: the default lattice(ceil(S / 3))
    shape_function: ShapeFunction = _gpg("A8", ShapeFunction())
    qoi: QOIProcessing = _gpg("A9", QOIProcessing())
    solver: Solver = _gpg("kdic.solver", Solver())
    seeding: Seeding = _gpg("kdic.seeding", Seeding())
    propagation: Propagation = _gpg("kdic.propagation", Propagation())
    roi: ROI | None = _gpg("kdic.roi", None)
    masks: tuple[Mask, ...] = _gpg("kdic.masks", ())
    discontinuity: Discontinuity = _gpg("kdic.discontinuity", Discontinuity())    # KR-090 level 1 (plan S7b)
    scale: Scale | None = _gpg("kdic.scale", None)
    calibration: CameraCalibration | None = _gpg("kdic.calibration", None)   # rows C1-C6 in Table 6.1
    compat: Compat = _gpg("kdic.compat", Compat())
    provenance_of_choice: tuple[tuple[str, str], ...] = _gpg("kdic.provenance_of_choice", ())

    def __post_init__(self) -> None:
        _check_types(self)
        check_choice("optical_lowpass", self.optical_lowpass, ("yes", "no", "unknown"))
        if self.points is None:
            object.__setattr__(self, "points", lattice(math.ceil(self.subset.size / 3)))
        object.__setattr__(self, "image_filtering", tuple(self.image_filtering))
        object.__setattr__(self, "masks", tuple(self.masks))
        object.__setattr__(self, "provenance_of_choice", _normalise_origins(self.provenance_of_choice))
        for message in self.rule_of_thumb_warnings():
            warnings.warn(message, GPGRuleWarning, stacklevel=3)

    # ---------------------------------------------------------------- derived values
    @property
    def guide_step(self) -> int:
        """The guide lattice step g: ceil(S / 2) for "auto", a function of the settings only (ARCH 6.2)."""
        g = self.propagation.guide_step
        return math.ceil(self.subset.size / 2) if g == "auto" else g

    @property
    def seed_window(self) -> int:
        """The seed search window: max(S, 21) px, a function of the subset only (route A, D-150a; KR-042, KR-216);
        the measurement subset stays S. Compat track X's OpteCAL seed (`Compat.tm_sqdiff_seed`) matches the subset
        itself, so there it is S."""
        return self.subset.size if self.compat.tm_sqdiff_seed else seed_window(self.subset.size)

    @property
    def overlap_percent(self) -> float | None:
        """(L_subset - L_step) / L_subset x 100 (GPG2 Eqn 7.2); None for an explicit point list."""
        if self.points.kind == "points":
            return None
        return (self.subset.size - self.points.spacing) / self.subset.size * 100

    def rule_of_thumb_warnings(self) -> tuple[str, ...]:
        out = []
        size = self.subset.size
        if size < 21:
            out.append(f"subset {size} px is below 21 px (GPG Rec. 5.1)")
        if self.points.kind != "points":
            step = self.points.spacing
            if step > size:
                out.append(f"step {step} px exceeds the subset {size} px; overlap {self.overlap_percent:.1f} % "
                           "(GPG2 Eqn 7.2; GPG2 5.2.8 suggests a maximum step equal to the subset size)")
            elif self.points.kind == "lattice" and not size / 3 <= step <= size / 2:
                out.append(f"step {step} px is outside 1/3-1/2 of the subset {size} px (GPG rule of thumb)")
        return tuple(out)

    # ---------------------------------------------------------------- provenance of each choice
    def default_value(self, name: str) -> Any:
        if name == "points":
            return lattice(math.ceil(self.subset.size / 3))
        return _FIELDS[name].default

    def origin(self, name: str) -> str:
        """user, advisor or default; a field equal to its default with no stated origin is "default"."""
        stated = dict(self.provenance_of_choice).get(name)
        if stated is not None:
            return stated
        return "default" if getattr(self, name) == self.default_value(name) else "user"

    # ---------------------------------------------------------------- identity
    def _identity_payload(self, with_spacing: bool) -> dict:
        d = self.to_dict()
        for key in _NOT_IN_ID:
            d.pop(key)
        d.pop("points")
        if with_spacing:
            d["point_spacing"] = self.points.spacing_token
        # g is a function of the settings (ARCH 4.1, 6.2): "auto" is hashed as its value ceil(S / 2), so "auto"
        # and the equal explicit step are one setting (S1 review N4); the echo keeps the text as requested.
        d["propagation"] = {**d["propagation"], "guide_step": self.guide_step}
        d["schema"] = SETTINGS_SCHEMA
        return d

    @property
    def settings_id(self) -> str:
        return hashlib.sha256(canonical_json(self._identity_payload(True)).encode("ascii")).hexdigest()

    @property
    def displacement_floor_key(self) -> str:
        return hashlib.sha256(canonical_json(self._identity_payload(False)).encode("ascii")).hexdigest()

    # ---------------------------------------------------------------- serialisation (KR-026 echo)
    def to_dict(self) -> dict:
        d = json.loads(canonical_json(dataclasses.asdict(self)))
        for key in Acceptance.GATED:            # absent when unset: an ungated acceptance keeps its settings_id
            if d["acceptance"][key] is None:
                del d["acceptance"][key]
        if d["subset"]["adaptive"] is None:     # absent when unset: a run of one subset size keeps its settings_id
            del d["subset"]["adaptive"]
        for key in Discontinuity.ROBUST:        # absent when unset: the strict profile keeps its settings_id (T8-DISC)
            if d["discontinuity"][key] is None:
                del d["discontinuity"][key]
        if d["calibration"] is not None and d["calibration"]["lens_model_sha256"] is None:
            del d["calibration"]["lens_model_sha256"]   # absent when unset: free text in row C4 keeps its settings_id
        if d["scale"] is not None and d["scale"]["note"] is None:
            del d["scale"]["note"]                      # absent when unset: a scale without a note is as before (RQ6)
        if d["seeding"]["rescue"] is None:      # absent when unset: a run without the rescue keeps its ids and keys
            del d["seeding"]["rescue"]
        return d

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnalysisSettings:
        return _build(cls, data)

    def to_document(self) -> dict:
        return {"schema": SETTINGS_SCHEMA, "settings": self.to_dict(), "settings_id": self.settings_id,
                "displacement_floor_key": self.displacement_floor_key}

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> AnalysisSettings:
        if doc.get("schema") != SETTINGS_SCHEMA:
            raise ValueError(f"not a {SETTINGS_SCHEMA} document: {doc.get('schema')!r}")
        s = cls.from_dict(doc["settings"])
        if s.settings_id != doc.get("settings_id"):
            raise ValueError("settings_id in the document does not match its settings (edited or other version)")
        return s


_FIELDS = {f.name: f for f in dataclasses.fields(AnalysisSettings)}


def _normalise_origins(value) -> tuple[tuple[str, str], ...]:
    items = value.items() if isinstance(value, Mapping) else value
    out = tuple(sorted((str(k), str(v)) for k, v in items))
    for name, origin in out:
        if name not in _FIELDS or name == "provenance_of_choice":
            raise ValueError(f"provenance_of_choice names an unknown settings field {name!r}")
        check_choice(f"origin of {name}", origin, ORIGINS)
    return out


@functools.cache
def _hints() -> dict[str, Any]:
    return typing.get_type_hints(AnalysisSettings)


def _check_types(s: AnalysisSettings) -> None:
    hints = _hints()
    for name in ("reference", "interpolant", "criterion", "acceptance", "subset", "shape_function", "qoi",
                 "solver", "seeding", "propagation", "discontinuity", "compat"):
        if not isinstance(getattr(s, name), hints[name]):
            raise TypeError(f"{name} must be a {hints[name].__name__}, got {getattr(s, name)!r}")
    for name, tp in (("points", PointSet), ("roi", ROI), ("scale", Scale), ("calibration", CameraCalibration)):
        value = getattr(s, name)
        if value is not None and not isinstance(value, tp):
            raise TypeError(f"{name} must be a {tp.__name__} or None, got {value!r}")
    for name, tp in (("image_filtering", ImageOp), ("masks", Mask)):
        if not all(isinstance(v, tp) for v in getattr(s, name)):
            raise TypeError(f"{name} must hold {tp.__name__} values only")


def _build(tp: Any, value: Any) -> Any:
    """Rebuild a settings value from its JSON form, using the dataclass type hints."""
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        arms = [a for a in typing.get_args(tp) if a is not type(None)]
        for arm in arms:
            if dataclasses.is_dataclass(arm) and isinstance(value, Mapping):
                return _build(arm, value)
            if typing.get_origin(arm) is tuple and isinstance(value, (list, tuple)):
                return _build(arm, value)
        return value
    if origin is tuple:
        args = typing.get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_build(args[0], v) for v in value)
        return tuple(_build(a, v) for a, v in zip(args, value, strict=True))
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, Mapping):
            raise TypeError(f"{tp.__name__} expects an object, got {value!r}")
        hints = typing.get_type_hints(tp)
        names = {f.name for f in dataclasses.fields(tp)}
        unknown = sorted(set(value) - names)
        if unknown:
            raise ValueError(f"unknown {tp.__name__} fields: {unknown}")
        return tp(**{k: _build(hints[k], v) for k, v in value.items()})
    return value
