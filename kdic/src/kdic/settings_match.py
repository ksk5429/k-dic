"""Settings component types for GPG rows A2-A7 (ARCH 4.1; KR-026). Import them from `kdic.settings`.

Provenance: written from KDIC_ARCHITECTURE.md 4.1 and KR-023, 026, 042, 050 (specification level);
no third-party code.

Every type is a frozen dataclass whose constructor validates and raises on an invalid value; nothing is
changed silently (KR-026). Values that later plan steps build raise a ValueError that names the step.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

SHA256 = re.compile(r"[0-9a-f]{64}")
MATCH_PREFILTERS = ("highpass", "local_contrast", "gaussian")      # ImageOp kind "match_prefilter" (unit RQ5)


def check_int(name: str, value: object, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def check_num(name: str, value: object, low: float | None = None, low_open: bool = False,
              high: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TypeError(f"{name} must be a finite number, got {value!r}")
    if low is not None and (value < low or (low_open and value == low)):
        raise ValueError(f"{name} must be {'>' if low_open else '>='} {low}, got {value}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be <= {high}, got {value}")


def set_float(obj: object, attr: str, *, low: float | None = None, low_open: bool = False,
              high: float | None = None) -> None:
    """Validate a float field and store it as float, so 2 and 2.0 give one canonical form (settings_id)."""
    value = getattr(obj, attr)
    check_num(attr, value, low=low, low_open=low_open, high=high)
    object.__setattr__(obj, attr, float(value))


def check_choice(name: str, value: object, options: tuple, later: Mapping[Any, str] | None = None) -> None:
    if later and value in later:
        raise ValueError(f"{name}={value!r} is not available before plan step {later[value]}")
    if value not in options:
        raise ValueError(f"{name} must be one of {options}, got {value!r}")


def _xy_tuple(name: str, pts, minimum: int) -> tuple[tuple[float, float], ...]:
    out = tuple((float(p[0]), float(p[1])) for p in pts)
    if len(out) < minimum:
        raise ValueError(f"{name} needs at least {minimum} points, got {len(out)}")
    for x, y in out:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{name} holds a non-finite coordinate ({x}, {y})")
    return out


@dataclass(frozen=True)
class ImageOp:
    """One grey-level operation (GPG row A2): every reader conversion, filter and crop counts."""

    kind: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        check_choice("ImageOp.kind", self.kind, ("reader_conversion", "gaussian", "crop", "preprocess",
                                                 "match_prefilter", "channel_rebuild"))
        items = self.params.items() if isinstance(self.params, Mapping) else self.params
        object.__setattr__(self, "params", tuple(sorted((str(k), v) for k, v in items)))
        p = dict(self.params)
        if self.kind == "preprocess":     # spec 003 contract §4: scalars only, so the op stays hashable after JSON
            for key, value in p.items():
                finite = not isinstance(value, float) or math.isfinite(value)
                if not isinstance(value, (str, int, float, bool)) or not finite:
                    raise ValueError(f"a preprocess op takes scalar params only (str, int, finite float, bool); "
                                     f"{key} = {value!r}")
        if self.kind == "gaussian":
            check_num("gaussian sigma", p.get("sigma"), low=0.0, low_open=True)
            check_int("gaussian size", p.get("size"), minimum=3)
            if p["size"] % 2 == 0:
                raise ValueError(f"gaussian size must be odd, got {p['size']}")
            object.__setattr__(self, "params", tuple(sorted({**p, "sigma": float(p["sigma"])}.items())))
        elif self.kind == "crop":
            for key, low in (("x0", 0), ("y0", 0), ("width", 1), ("height", 1)):
                check_int(f"crop {key}", p.get(key), minimum=low)
        elif self.kind == "match_prefilter":      # unit RQ5: applied to both images of a pair before matching
            check_choice("match_prefilter name", p.get("name"), MATCH_PREFILTERS)
            if set(p) != {"name", "sigma", "size"}:
                raise ValueError(f"a match_prefilter op takes name, sigma and size, got {sorted(p)}")
            check_num("match_prefilter sigma", p["sigma"], low=0.0, low_open=True)
            check_int("match_prefilter size", p["size"], minimum=3)
            if p["size"] % 2 == 0:
                raise ValueError(f"match_prefilter size must be odd, got {p['size']}")
            object.__setattr__(self, "params", tuple(sorted({**p, "sigma": float(p["sigma"])}.items())))
        elif not isinstance(p.get("name"), str) or not p["name"]:
            what = "reader conversion" if self.kind == "reader_conversion" else "preprocess op"
            raise ValueError(f"a {what} needs a non-empty 'name'")
        if self.kind == "channel_rebuild" and p != {"name": "unclipped_photosites"}:   # unit X1-CHAN
            raise ValueError("a channel_rebuild op takes name='unclipped_photosites' only "
                             f"(`kdic.image.channel_grey`), got {p}")

    @classmethod
    def gaussian(cls, sigma: float, size: int) -> ImageOp:
        return cls("gaussian", {"sigma": sigma, "size": size})

    @classmethod
    def crop(cls, x0: int, y0: int, width: int, height: int) -> ImageOp:
        return cls("crop", {"x0": x0, "y0": y0, "width": width, "height": height})

    @classmethod
    def reader_conversion(cls, name: str, detail: str = "") -> ImageOp:
        return cls("reader_conversion", {"name": name, "detail": detail})

    @classmethod
    def preprocess(cls, name: str, **params: Any) -> ImageOp:
        """An operation of the image preprocessor (spec 003; `kdic.image.preprocess`)."""
        return cls("preprocess", {"name": name, **params})

    @classmethod
    def match_prefilter(cls, name: str, sigma: float, size: int | None = None) -> ImageOp:
        """A filter the engine applies to both images of every pair before matching (unit RQ5;
        `kdic.image.match_prefilter`): "highpass" (the image minus its Gaussian blur of `sigma` px, against light
        that varies inside a subset) or "gaussian" (a small Gaussian blur of `sigma` px, against noise). size: the
        kernel's taps, odd; None: 2 ceil(3 sigma) + 1."""
        if size is None:
            check_num("match_prefilter sigma", sigma, low=0.0, low_open=True)
            size = 2 * math.ceil(3.0 * sigma) + 1
        return cls("match_prefilter", {"name": name, "sigma": sigma, "size": size})

    def describe(self) -> str:
        return f"{self.kind}(" + ", ".join(f"{k}={v}" for k, v in self.params) + ")"


@dataclass(frozen=True)
class AutoUpdate:
    k_upd: float = 1.3            # KR-050; equal to the package file's value (core/provisional/s7b_k_upd.json);
    min_fraction: float = 0.95    # kdic/tests/test_frz_kacc_v_scalars.py keeps both equal to the file's (form E)

    def __post_init__(self) -> None:
        set_float(self, "k_upd", low=0.0, low_open=True)
        set_float(self, "min_fraction", low=0.0, low_open=True, high=1.0)


@dataclass(frozen=True)
class Reference:
    """GPG row A3 (KR-050): single, incremental, partitioned (periodic or automatic) or leapfrog. average_n: the number
    of static images averaged into the reference (KR-052, plan S7b rule 5; 1, the default: image 0 is the reference)."""

    mode: str = "single"
    frame: int = 0
    every: int | None = None
    auto: AutoUpdate | None = None
    step: int | None = None
    average_n: int = 1

    def __post_init__(self) -> None:
        check_choice("Reference.mode", self.mode, ("single", "incremental", "partitioned", "leapfrog"))
        check_int("Reference.frame", self.frame, minimum=0)
        check_int("Reference.average_n", self.average_n, minimum=1)
        used = {"every": self.every is not None, "auto": self.auto is not None, "step": self.step is not None}
        allowed = {"single": set(), "incremental": set(), "partitioned": {"every", "auto"}, "leapfrog": {"step"}}
        extra = {k for k, v in used.items() if v} - allowed[self.mode]
        if extra:
            raise ValueError(f"Reference mode {self.mode!r} takes no {sorted(extra)}")
        if self.mode == "partitioned" and used["every"] == used["auto"]:
            raise ValueError("partitioned needs exactly one of every=n or auto=AutoUpdate(...)")
        if self.every is not None:
            check_int("Reference.every", self.every, minimum=2)
        if self.mode == "leapfrog":
            check_int("Reference.step", self.step, minimum=2)

    @classmethod
    def single(cls, frame: int = 0) -> Reference:
        return cls("single", frame)

    @classmethod
    def incremental(cls) -> Reference:
        return cls("incremental")

    @classmethod
    def partitioned(cls, every: int | None = None, auto: AutoUpdate | None = None) -> Reference:
        return cls("partitioned", every=every, auto=auto)

    @classmethod
    def leapfrog(cls, step: int) -> Reference:
        return cls("leapfrog", step=step)

    def gpg_names(self) -> tuple[str, str]:
        """(GPG name, native name) as in KR-050."""
        if self.mode == "single":
            return "single reference image", f"fixed (frame {self.frame})"
        if self.mode == "incremental":
            return "incremental", "previous frame"
        if self.mode == "leapfrog":
            return "partitioned", f"leapfrog, step {self.step}"
        if self.every is not None:
            return "partitioned", f"periodic update every {self.every} frames"
        return "partitioned", f"automatic update (k_upd {self.auto.k_upd}, min fraction {self.auto.min_fraction})"


@dataclass(frozen=True)
class Interpolant:
    """GPG row A4: B-spline of odd degree, mirror boundary, float64 coefficients."""

    degree: int = 5
    boundary: str = "mirror"
    tap_rule: str = "correct"     # "compat" = OpteCAL's tap rule (KR-140, teeth T1)

    def __post_init__(self) -> None:
        check_choice("Interpolant.degree", self.degree, (3, 5), later={7: "S10.6", 9: "S10.6"})
        check_choice("Interpolant.boundary", self.boundary, ("mirror",))
        check_choice("Interpolant.tap_rule", self.tap_rule, ("correct", "compat"))


@dataclass(frozen=True)
class Criterion:
    """GPG row A5: the matching criterion."""

    name: str = "ZNSSD"

    def __post_init__(self) -> None:
        check_choice("Criterion.name", self.name, ("ZNSSD",))


@dataclass(frozen=True)
class Acceptance:
    """Acceptance rule, a row of its own (RA 4.3): noise-referenced (ARCH 6.1) or a fixed ZNCC. The gated form (lead
    ruling 72 (d), the echo of a run that applied the gated PROVISIONAL rule): k_acc where a subset's noise share
    exceeds noise_share_gate, k_acc_ungated elsewhere; both or neither, and absent from the settings document when
    unset (`AnalysisSettings.to_dict`), so an ungated acceptance keeps its settings_id."""

    GATED = ("k_acc_ungated", "noise_share_gate")

    rule: str = "noise_referenced"
    k_acc: float | None = 1.83     # form E: core/s6_k_acc.json's value (kdic/tests/test_frz_kacc_v_scalars.py)
    tau: float | None = None
    k_acc_ungated: float | None = None
    noise_share_gate: float | None = None

    def __post_init__(self) -> None:
        check_choice("Acceptance.rule", self.rule, ("noise_referenced", "zncc"))
        if self.rule == "noise_referenced":
            if self.tau is not None:
                raise ValueError("tau applies only to the zncc rule")
            set_float(self, "k_acc", low=0.0, low_open=True)
        else:
            if self.k_acc is not None:
                raise ValueError("k_acc applies only to the noise_referenced rule; use Acceptance.zncc(tau)")
            set_float(self, "tau", low=0.0, low_open=True, high=1.0)
        if (self.k_acc_ungated is None) != (self.noise_share_gate is None) or (
                self.rule == "zncc" and self.k_acc_ungated is not None):
            raise ValueError("a gated acceptance is noise-referenced and needs both k_acc_ungated and "
                             "noise_share_gate (lead ruling 72 (d))")
        if self.k_acc_ungated is not None:
            set_float(self, "k_acc_ungated", low=0.0, low_open=True)
            set_float(self, "noise_share_gate", low=0.0, high=1.0)

    @classmethod
    def noise_referenced(cls, k_acc: float = 1.83) -> Acceptance:
        return cls("noise_referenced", k_acc=k_acc)

    @classmethod
    def zncc(cls, tau: float) -> Acceptance:
        return cls("zncc", k_acc=None, tau=tau)

    def describe(self) -> str:
        if self.rule == "zncc":
            return f"ZNCC >= {self.tau}"
        if self.k_acc_ungated is not None:
            return (f"noise-referenced, gated at noise_share > {self.noise_share_gate}: k_acc = {self.k_acc} above the "
                    f"gate, {self.k_acc_ungated} elsewhere (ARCH 6.1)")
        return f"noise-referenced, k_acc = {self.k_acc} (ARCH 6.1)"


@dataclass(frozen=True)
class AdaptiveSubset:
    """Per-point subset size from the pattern itself (unit RQ5, D-166; `kdic.core.adaptive_subset`). Off unless
    `Subset.adaptive` holds one. A point starts at the smallest size of the ladder size, size + step, ... <= max_size
    whose subset lies inside the image and the ROI and whose predicted translation uncertainty, from its sum of
    squared gradients net of the noise (SSSIG), is at most sigma_target_px; a point that then ends FLAT, DEGENERATE,
    REJECTED_NOISE, MAX_ITER, DIVERGED or SINGULAR is solved again at the next size. keep_low_quality: a dense point
    that converged but failed the acceptance at every size is kept (flag KEPT_LOW_QUALITY, its sigma scaled by
    sqrt(znssd_ratio)) when its ZNCC is at least keep_zncc_min. Every number here is [prop]."""

    max_size: int
    step: int = 10
    sigma_target_px: float = 0.05
    keep_low_quality: bool = True
    keep_zncc_min: float = 0.5

    def __post_init__(self) -> None:
        check_int("AdaptiveSubset.max_size", self.max_size, minimum=3)
        if self.max_size % 2 == 0:
            raise ValueError(f"AdaptiveSubset.max_size must be odd, got {self.max_size} (KR-026)")
        check_int("AdaptiveSubset.step", self.step, minimum=2)
        if self.step % 2:
            raise ValueError(f"AdaptiveSubset.step must be even, so that every size stays odd, got {self.step}")
        set_float(self, "sigma_target_px", low=0.0, low_open=True)
        if not isinstance(self.keep_low_quality, bool):
            raise TypeError(f"AdaptiveSubset.keep_low_quality must be a bool, got {self.keep_low_quality!r}")
        set_float(self, "keep_zncc_min", low=0.0, high=1.0)

    def sizes(self, size: int) -> tuple[int, ...]:
        """The ladder for the user's subset `size`: size, size + step, ... <= max_size."""
        return tuple(range(size, self.max_size + 1, self.step))

    def describe(self) -> str:
        kept = (f"; a point below the acceptance at every size is kept with flag KEPT_LOW_QUALITY when ZNCC >= "
                f"{self.keep_zncc_min}" if self.keep_low_quality else "")
        return (f"adaptive up to {self.max_size} px in steps of {self.step} px until the predicted translation "
                f"uncertainty is <= {self.sigma_target_px} px (flag ADAPTED_SUBSET){kept}")


@dataclass(frozen=True)
class Subset:
    """GPG row A6: odd size in px (KR-026), square or circle, weighting uniform (others in S10.6). adaptive: None (one
    size at every point, the default), or the `AdaptiveSubset` rule that lets a point take a larger subset (unit RQ5);
    None is absent from the settings document (`AnalysisSettings.to_dict`), so a run without it keeps its
    settings_id."""

    size: int = 31
    shape: str = "square"
    weighting: str = "uniform"
    adaptive: AdaptiveSubset | None = None

    def __post_init__(self) -> None:
        check_int("Subset.size", self.size, minimum=3)
        if self.size % 2 == 0:
            raise ValueError(f"subset size must be odd, got {self.size} (KR-026)")
        check_choice("Subset.shape", self.shape, ("square", "circle"))
        check_choice("Subset.weighting", self.weighting, ("uniform",),
                     later={"gaussian": "S10.6", "epanechnikov": "S10.6"})
        if self.adaptive is not None:
            if not isinstance(self.adaptive, AdaptiveSubset):
                raise TypeError(f"Subset.adaptive must be an AdaptiveSubset or None, got {self.adaptive!r}")
            if self.adaptive.max_size < self.size:
                raise ValueError(f"AdaptiveSubset.max_size {self.adaptive.max_size} px is below the subset size "
                                 f"{self.size} px")


@dataclass(frozen=True)
class PointSet:
    """GPG row A7. `spacing` (lattice step, or spacing along a line or band) is part of `settings_id`;
    the line `row`, the band half-height `m` and the point coordinates are not."""

    kind: str
    spacing: int | None = None
    row: int | None = None
    m: int | None = None
    coords: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        check_choice("PointSet.kind", self.kind, ("lattice", "line", "band", "points"))
        if self.kind == "points":
            if self.spacing is not None or self.row is not None or self.m is not None:
                raise ValueError("a point list takes coordinates only")
            object.__setattr__(self, "coords", _xy_tuple("points", self.coords, 1))
            return
        check_int(f"{self.kind} spacing", self.spacing, minimum=1)
        if self.coords:
            raise ValueError(f"a {self.kind} takes no coordinates")
        if self.kind == "lattice" and (self.row is not None or self.m is not None):
            raise ValueError("a lattice takes no row or m")
        if self.kind in ("line", "band"):
            check_int(f"{self.kind} row", self.row, minimum=0)
        if self.kind == "band":
            check_int("band m", self.m, minimum=1)
        elif self.m is not None:
            raise ValueError(f"a {self.kind} takes no m")

    @property
    def spacing_token(self) -> int | str:
        return "points" if self.kind == "points" else self.spacing


def lattice(step: int) -> PointSet:
    return PointSet("lattice", spacing=step)


def line(row: int, spacing: int = 1) -> PointSet:
    return PointSet("line", spacing=spacing, row=row)


def band(row: int, m: int, spacing: int = 1) -> PointSet:
    return PointSet("band", spacing=spacing, row=row, m=m)


def points(coords) -> PointSet:
    return PointSet("points", coords=tuple(coords))
