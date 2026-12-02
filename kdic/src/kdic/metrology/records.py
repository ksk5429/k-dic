"""Metrology record types and the A10 noise-floor binding (ARCH 4.1, 4.6; KR-202, KR-203; D-24).

Provenance: written from KDIC_ARCHITECTURE.md 4.1 and 4.6 and KR-202/203 (specification level);
no third-party code. The floor computation itself is plan S8 (`metrology/noise_floor.py`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping

from kdic.settings import AnalysisSettings, canonical_json
from kdic.settings_match import SHA256, check_choice, check_num

DISPLACEMENT_COMPONENTS = ("u", "v")                  # px
STRAIN_COMPONENTS = ("exx", "eyy", "exy")             # in-plane strain, dimensionless
COMPONENTS = DISPLACEMENT_COMPONENTS + STRAIN_COMPONENTS
DERIVED_COMPONENTS = ("e1", "e2", "von_mises")        # KR-072's principal values and von Mises: floor components only
FLOOR_COMPONENTS = COMPONENTS + DERIVED_COMPONENTS     # (plan S8 A1); kappa and the prediction keep COMPONENTS
RIGOUR = ("abbreviated", "extended", "deformed_pattern")
D24_STATISTIC = ("per component the larger of spatial and temporal sigma, then the maximum over the in-plane "
                 "components, separately for displacement (u, v; px) and strain (exx, eyy, exy) (D-24)")
BIAS_ITEMS = ("drift", "interpolation_s_curve", "lowpass_vsg", "pib", "lens_distortion", "out_of_plane")
BIAS_STATUSES = ("MEASURED", "ESTIMATED", "BOUNDED_BY_THEORY", "ZERO_BY_CONSTRUCTION", "NOT_EVALUATED")
BIAS_CAVEAT = "These evaluations are necessary but not sufficient; unknown bias errors may remain."
UNCERTAINTY_LABEL = "minimum uncertainty in the sense of GPG2 §5.4.1"


class FloorMismatchError(ValueError):
    """A noise floor computed with other settings (other than the step) cannot be attached (KR-202 (d))."""


def _sha(name: str, value: object) -> None:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a sha256 (64 lower-case hex), got {value!r}")


def _digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(dataclasses.asdict(obj)).encode("ascii")).hexdigest()


def _unique_components(items, name: str) -> None:
    if not items:
        raise ValueError(f"{name} needs at least one component")
    seen = [c.component for c in items]
    if len(seen) != len(set(seen)):
        raise ValueError(f"{name} lists a component twice: {seen}")


@dataclass(frozen=True)
class ComponentFloor:
    component: str
    spatial_sigma: float
    temporal_sigma: float | None          # None when fewer than two floor frames besides the reference
    pooled_sigma: float

    def __post_init__(self) -> None:
        check_choice("component", self.component, FLOOR_COMPONENTS)
        for name in ("spatial_sigma", "pooled_sigma"):
            check_num(name, getattr(self, name), low=0.0)
        if self.temporal_sigma is not None:
            check_num("temporal_sigma", self.temporal_sigma, low=0.0)

    @property
    def summary_sigma(self) -> float:
        return self.spatial_sigma if self.temporal_sigma is None else max(self.spatial_sigma, self.temporal_sigma)


@dataclass(frozen=True)
class NoiseFloor:
    """GPG2 5.4.3 floor of one setting; `settings_id` binds it to the analysis it may be attached to."""

    components: tuple[ComponentFloor, ...]
    rigour: str
    image_sha256: tuple[str, ...]
    settings_id: str
    displacement_floor_key: str
    spacing: int | str
    qoi: str
    statistic: str = D24_STATISTIC

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "image_sha256", tuple(self.image_sha256))
        _unique_components(self.components, "NoiseFloor")
        check_choice("rigour", self.rigour, RIGOUR)
        if not self.image_sha256:
            raise ValueError("a noise floor names its floor images")
        for h in self.image_sha256:
            _sha("floor image sha256", h)
        _sha("settings_id", self.settings_id)
        _sha("displacement_floor_key", self.displacement_floor_key)
        check_choice("qoi", self.qoi, ("displacement", "strain", "both"))

    @classmethod
    def from_settings(cls, settings: AnalysisSettings, *, components, rigour: str, image_sha256) -> NoiseFloor:
        return cls(components=tuple(components), rigour=rigour, image_sha256=tuple(image_sha256),
                   settings_id=settings.settings_id, displacement_floor_key=settings.displacement_floor_key,
                   spacing=settings.points.spacing_token, qoi=settings.qoi.quantities)

    def _group_summary(self, group: tuple[str, ...], k: float) -> float | None:
        check_num("k", k, low=1.0, high=3.0)
        sigmas = [c.summary_sigma for c in self.components if c.component in group]
        return k * max(sigmas) if sigmas else None

    def displacement_summary(self, k: float = 1) -> float | None:
        """Row A10, displacement: k times the D-24 statistic over u and v, in px (k from 1 to 3, GPG2:3356-3359).
        None when the floor has no displacement component. Never mixed with strain (S1 review N3)."""
        return self._group_summary(DISPLACEMENT_COMPONENTS, k)

    def strain_summary(self, k: float = 1) -> float | None:
        """Row A10, strain: k times the D-24 statistic over the in-plane strain components (dimensionless).
        None when the floor has no strain component."""
        return self._group_summary(STRAIN_COMPONENTS, k)

    def summary_text(self) -> str:
        """The A10 summary at k = 1 and 3 (D-24), each group in its own unit, with the rule printed (KR-202)."""
        parts = []
        for name, group, unit in (("displacement", DISPLACEMENT_COMPONENTS, " px"), ("strain", STRAIN_COMPONENTS, "")):
            present = [c.component for c in self.components if c.component in group]
            if present:
                k1, k3 = self._group_summary(group, 1), self._group_summary(group, 3)
                parts.append(f"{name} ({', '.join(present)}): {k1:g}{unit} at k = 1, {k3:g}{unit} at k = 3")
            else:
                parts.append(f"{name}: no {name} component in the floor")
        return f"noise floor, {self.statistic}: " + "; ".join(parts)

    @property
    def lower_bound_note(self) -> str | None:
        return "a lower bound on the noise during the test" if self.rigour == "abbreviated" else None

    @property
    def floor_id(self) -> str:
        return _digest(self)


@dataclass(frozen=True)
class A10Binding:
    compliance: str        # COMPLIANT | STEP-RELAXED | NON-COMPLIANT (NO-FLOOR is the absence of a binding)
    text: str
    floor_id: str
    summary: str           # NoiseFloor.summary_text(): displacement and strain apart, k = 1 and 3 (D-24)


def attach_floor(settings: AnalysisSettings, floor: NoiseFloor) -> A10Binding:
    """Bind a floor to an analysis (ARCH 4.1): the step is part of the identity (plan review B2)."""
    fid, summary = floor.floor_id, floor.summary_text()
    import kdic._testing as _testing  # noqa: PLC0415  (by full name, lead ruling 60 (e))
    same = floor.settings_id == settings.settings_id or (    # teeth T8b's mutant: the step dropped from the identity
        _testing.mutant_is("T8b") and floor.displacement_floor_key == settings.displacement_floor_key)
    if same:
        return A10Binding("COMPLIANT", f"COMPLIANT (floor {fid[:12]} has the analysis settings, step included; "
                                       f"rigour {floor.rigour})", fid, summary)
    if floor.displacement_floor_key != settings.displacement_floor_key:
        raise FloorMismatchError("a noise floor computed with other settings (other than the step) cannot be "
                                 "attached (KR-202 (d))")
    s_f, s_a = floor.spacing, settings.points.spacing_token
    if settings.qoi.quantities == "displacement":
        return A10Binding("STEP-RELAXED", f"STEP-RELAXED (displacement only; floor step {s_f}, analysis step {s_a}; "
                                          "point values are step-independent by ARCH 6.2)", fid, summary)
    return A10Binding("NON-COMPLIANT", f"NON-COMPLIANT (strain floor at step {s_f} on a strain run at step {s_a}; "
                                       "the strain VSG depends on the step, GPG2 Eqn 7.3)", fid, summary)


@dataclass(frozen=True)
class BiasItem:
    name: str
    status: str
    value: float | None = None
    se: float | None = None
    dataset: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        check_choice("bias item", self.name, BIAS_ITEMS)
        check_choice("bias status", self.status, BIAS_STATUSES)
        need = {"MEASURED": ("value", "se", "dataset"), "ESTIMATED": ("value", "reason"),
                "BOUNDED_BY_THEORY": ("value", "reason"), "ZERO_BY_CONSTRUCTION": (), "NOT_EVALUATED": ("reason",)}
        missing = [k for k in need[self.status] if getattr(self, k) in (None, "")]
        if missing:
            raise ValueError(f"bias item {self.name} with status {self.status} needs {missing}")
        for k in ("value", "se"):
            if getattr(self, k) is not None:
                check_num(k, getattr(self, k))


@dataclass(frozen=True)
class BiasLedger:
    """A fixed item list, never empty (ARCH 4.6); for 2D the out-of-plane item is always present."""

    items: tuple[BiasItem, ...]
    caveat: str = BIAS_CAVEAT

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))
        names = tuple(i.name for i in self.items)
        if names != BIAS_ITEMS:
            raise ValueError(f"a bias ledger lists exactly {BIAS_ITEMS} in order, got {names}")
        if self.caveat != BIAS_CAVEAT:
            raise ValueError("the bias caveat line is fixed text (KR-203)")

    @classmethod
    def not_evaluated(cls, reason: str) -> BiasLedger:
        return cls(items=tuple(BiasItem(n, "NOT_EVALUATED", reason=reason) for n in BIAS_ITEMS))

    @property
    def ledger_id(self) -> str:
        return _digest(self)


@dataclass(frozen=True)
class ComponentKappa:
    component: str
    kappa: float
    ci_low: float
    ci_high: float

    def __post_init__(self) -> None:
        check_choice("component", self.component, COMPONENTS)
        check_num("ci_low", self.ci_low, low=0.0, low_open=True)
        check_num("kappa", self.kappa, low=self.ci_low)
        check_num("ci_high", self.ci_high, low=self.kappa)


@dataclass(frozen=True)
class Calibration:
    """kappa per component with its 95 % block-bootstrap CI and the floor it came from (ARCH 4.6)."""

    components: tuple[ComponentKappa, ...]
    floor_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))
        _unique_components(self.components, "Calibration")
        _sha("floor_id", self.floor_id)


@dataclass(frozen=True)
class ComponentPrediction:
    component: str
    n: float
    l10_px: float
    mei: float
    vsg_px: float
    rms_sigma_px: float

    def __post_init__(self) -> None:
        check_choice("component", self.component, COMPONENTS)
        for name in ("n", "l10_px", "mei", "vsg_px", "rms_sigma_px"):
            check_num(name, getattr(self, name), low=0.0)


@dataclass(frozen=True)
class Prediction:
    """Predicted n, l10%, MEI, VSG and RMS sigma per component, hashed into the ledger before the run."""

    components: tuple[ComponentPrediction, ...]
    theory_version: str
    advisor_inputs: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))
        _unique_components(self.components, "Prediction")
        items = self.advisor_inputs.items() if isinstance(self.advisor_inputs, Mapping) else self.advisor_inputs
        object.__setattr__(self, "advisor_inputs", tuple(sorted((str(k), v) for k, v in items)))
        if not self.theory_version:
            raise ValueError("a prediction names its theory version")

    @property
    def prediction_id(self) -> str:
        return _digest(self)


@dataclass(frozen=True)
class UncertaintyStatement:
    random_k1: float
    random_k3: float
    calibrated: bool
    floor_id: str
    bias_ledger: BiasLedger
    noise_model: str
    citation: str
    label: str = UNCERTAINTY_LABEL

    def __post_init__(self) -> None:
        for name in ("random_k1", "random_k3"):
            check_num(name, getattr(self, name), low=0.0)
        if not math.isclose(self.random_k3, 3 * self.random_k1, rel_tol=1e-12):
            raise ValueError("random_k3 must be 3 x random_k1")
        _sha("floor_id", self.floor_id)
        check_choice("noise_model", self.noise_model, ("independent", "correlated"))
        if self.label != UNCERTAINTY_LABEL:
            raise ValueError("the uncertainty label is fixed text (ARCH 4.6)")
        if not isinstance(self.bias_ledger, BiasLedger):
            raise TypeError("bias_ledger must be a BiasLedger")
