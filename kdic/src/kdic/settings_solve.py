"""Settings component types for GPG rows A8-A9 and the K-DIC rows (ARCH 4.1; KR-022, 023, 026, 042, 103).

Import them from `kdic.settings`.

Provenance: written from KDIC_ARCHITECTURE.md 4.1 (specification level); no third-party code.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

from kdic.settings_match import SHA256, _xy_tuple, check_choice, check_int, set_float

_LATER_FAMILIES = {"quartic30": "S11 (selectable only after its gate, ARCH 8)", "cubic20": "S11"}
# KR-216 [prop]: a seed whose FFT-ZNCC peak is less than 1.1 x the best one outside its footprint is ambiguous; the
# default Seeding.uniqueness_ratio, so an ambiguous seed is refused (lead ruling 11 of plans/S7_LAB_TRACKS.md).
AMBIGUITY_RATIO = 1.1
USED_AMBIGUOUS = "the seed was used although it is ambiguous"   # the run warning's words (FRZ A13, GW-3)
# KR-042, KR-216, route A (D-150a; lead rulings 173 (b), 190 (c)(2)): the seed search window is at least 21 px whatever
# the measurement subset, which stays as set; fixed by the ruling (GPG Rec. 5.1's minimum), never chosen from a value.
SEED_WINDOW_MIN = 21


def seed_window(subset_size: int) -> int:
    """The FFT-ZNCC seed search window of a run whose measurement subset is `subset_size` px: max(S, SEED_WINDOW_MIN)
    (route A, D-150a); at S >= 21 it is the subset itself."""
    return max(int(subset_size), SEED_WINDOW_MIN)
_GPG_METHOD = {"WG": "C.1 subset shape function", "CD": "C.6 finite difference",
               "PLS": "C.3 strain shape function", "FE_triangle": "C.2 finite element shape functions"}


@dataclass(frozen=True)
class ShapeFunction:
    """GPG row A8. Quadratic terms follow Taylor's 1/2 convention (GDR KR-022)."""

    family: str = "affine6"
    solver: str = "icgn"

    def __post_init__(self) -> None:
        check_choice("ShapeFunction.family", self.family, ("affine6", "quadratic12"), later=_LATER_FAMILIES)
        check_choice("ShapeFunction.solver", self.solver, ("icgn", "fagn"), later={"icgn_proj": "S11"})

    @classmethod
    def affine6(cls) -> ShapeFunction:
        return cls("affine6")

    @classmethod
    def quadratic12(cls) -> ShapeFunction:
        return cls("quadratic12")

    @property
    def n_params(self) -> int:
        return {"affine6": 6, "quadratic12": 12}[self.family]


@dataclass(frozen=True)
class StrainMethod:
    """GPG App. C method: WG (C.1), CD (C.6), PLS of order 1 or 3 (C.3), FE triangle (C.2)."""

    kind: str
    order: int | None = None

    def __post_init__(self) -> None:
        check_choice("StrainMethod.kind", self.kind, tuple(_GPG_METHOD))
        if self.kind == "PLS":
            check_int("PLS order", self.order)
            check_choice("PLS order", self.order, (1, 3))
        elif self.order is not None:
            raise ValueError(f"strain method {self.kind} takes no order")

    @property
    def gpg_method(self) -> str:
        return _GPG_METHOD[self.kind]


@dataclass(frozen=True)
class QOIProcessing:
    """GPG row A9 and its sub-rows A9a-A9f (Rec. 6.1; Tip 6.1)."""

    quantities: str = "displacement"
    prefilter: str = "none"                       # A9a displacement pre-filter
    strain_method: StrainMethod | None = None
    measure: str | None = None                    # A9b
    window_points: int | None = None              # A9c, in data points
    postfilter: str = "none"                      # A9e (KR-209, plan S12)
    temporal_derivative: str = "none"             # A9f (series outputs, KR-160)

    def __post_init__(self) -> None:
        check_choice("QOI quantities", self.quantities, ("displacement", "strain", "both"))
        check_choice("A9a pre-filter", self.prefilter, ("none",))
        check_choice("A9e post-filter", self.postfilter, ("none",), later={"gaussian": "S12", "average": "S12"})
        check_choice("A9f temporal derivative", self.temporal_derivative, ("none",))
        if self.quantities == "displacement":
            if (self.strain_method, self.measure, self.window_points) != (None, None, None):
                raise ValueError("a displacement-only QOI takes no strain method, measure or window")
            return
        if self.strain_method is None or self.measure is None:
            raise ValueError("a strain QOI needs a strain method and a measure")
        check_choice("strain measure", self.measure, ("small", "green_lagrange", "almansi", "hencky", "gradient"))
        kind = self.strain_method.kind
        if kind == "PLS":
            check_int("PLS window_points", self.window_points, minimum=3)
            if self.window_points % 2 == 0:
                raise ValueError(f"PLS window must be odd, got {self.window_points}")
            n, p = self.window_points, self.strain_method.order       # ENG-3 N5: grid_strain's rule and text
            unknowns = (p + 1) * (p + 2) // 2
            if n * n < unknowns:
                least = next(k for k in range(n, 2 * n + 3, 2) if k * k >= unknowns)
                raise ValueError(f"PLS{p} needs a window of at least {least} x {least} nodes: its fit has "
                                 f"{unknowns} unknowns and a {n} x {n} window ({n} points, row A9c) has {n * n} nodes")
        elif kind == "CD":
            if self.window_points not in (None, 3):
                raise ValueError("central differences use a 3-point window")
        elif self.window_points is not None:
            raise ValueError(f"strain method {kind} takes no window")

    @property
    def has_strain(self) -> bool:
        return self.quantities != "displacement"

    @property
    def effective_window(self) -> int | None:
        if self.strain_method is not None and self.strain_method.kind == "CD":
            return 3
        return self.window_points


@dataclass(frozen=True)
class Solver:
    """Convergence on the scaled increment (KR-023): 1e-5 px, at most 50 iterations."""

    tol_px: float = 1e-5
    max_iter: int = 50
    fallback: str = "none"

    def __post_init__(self) -> None:
        set_float(self, "tol_px", low=0.0, low_open=True)
        check_int("Solver.max_iter", self.max_iter, minimum=1)
        check_choice("Solver.fallback", self.fallback, ("none",), later={"lm": "S10.6", "halving": "S10.6"})


@dataclass(frozen=True)
class SeedRescue:
    """What seeding tries when the ordinary search finds no seed (TRAIN8 unit T8-SEED; D-166, D-167b;
    `kdic.core.seed_stretch`, `kdic.core.seed_doubt`). Off unless `Seeding.rescue` holds one; every number is [prop].

    stretches: the trial axial strains; the first `candidates` candidates are searched again with the reference
    window stretched and shortened by each, along y and along x, at rotations 0 and +-rotation_deg, and the best
    trial starts the solver. predict: the previous increment, extrapolated, is one more trial shape.
    doubtful_zncc_min: a seed the solver converged and only the noise rule refused is kept, marked SEED_DOUBTFUL,
    when its ZNCC is at least this, its match is unique and at least agree_windows of the four neighbouring windows
    land within agree_px of where its warp sends them; None keeps none."""

    stretches: tuple[float, ...] = (0.05, 0.10, 0.20)
    rotation_deg: float = 5.0
    candidates: int = 3
    predict: bool = True
    doubtful_zncc_min: float | None = 0.9
    agree_px: float = 1.0
    agree_windows: int = 2

    def __post_init__(self) -> None:
        values = tuple(float(e) for e in self.stretches)
        if any(not 0.0 < e < 1.0 for e in values) or list(values) != sorted(set(values)):
            raise ValueError(f"SeedRescue.stretches must be increasing strains in (0, 1), got {self.stretches!r}")
        object.__setattr__(self, "stretches", values)
        set_float(self, "rotation_deg", low=0.0, high=5.0)
        check_int("SeedRescue.candidates", self.candidates, minimum=1)
        if not isinstance(self.predict, bool):
            raise TypeError(f"SeedRescue.predict must be a bool, got {self.predict!r}")
        if self.doubtful_zncc_min is not None:
            set_float(self, "doubtful_zncc_min", low=0.0, low_open=True, high=1.0)
        set_float(self, "agree_px", low=0.0, low_open=True)
        check_int("SeedRescue.agree_windows", self.agree_windows, minimum=1)
        if self.agree_windows > 4:
            raise ValueError(f"SeedRescue.agree_windows counts among four windows, got {self.agree_windows}")

    def describe(self) -> str:
        trials = (f"trial stretches +-{', '.join(f'{100 * e:g}' for e in self.stretches)} % along x and y at rotations "
                  f"0 and +-{self.rotation_deg:g} deg on the first {self.candidates} candidates" if self.stretches
                  else "no trial stretch")
        doubt = ("none kept" if self.doubtful_zncc_min is None else
                 f"kept, marked SEED_DOUBTFUL, at ZNCC >= {self.doubtful_zncc_min:g} when unique and "
                 f"{self.agree_windows} neighbouring windows agree within {self.agree_px:g} px")
        return (f"rescue when no seed is found: {trials}; previous increment as a trial shape "
                f"{'on' if self.predict else 'off'}; a seed refused only by the noise rule: {doubt}")


@dataclass(frozen=True)
class Seeding:
    """FFT-ZNCC full search with trial rotations at most 5 degrees apart (KR-042, KR-043, KR-216).

    uniqueness_ratio: a seed the solver accepts but whose uniqueness is below it is refused (lead ruling 11; the
    default AMBIGUITY_RATIO), and at 1.1 or above so is one whose refined runner-up also passes the ARCH 6.1
    acceptance more than S // 2 px away (lead ruling 14); one below 1.1 uses such a seed, or one between it and 1.1,
    only as a flagged last resort; None refuses none for ambiguity (every ambiguous seed is a flagged last resort).
    Frozen in plan S5.5 or later. rescue: None (the default: the search above and nothing else), or the `SeedRescue`
    tried when that search finds no seed (unit T8-SEED); None is absent from the settings document
    (`AnalysisSettings.to_dict`), so a run without it keeps its settings_id, its seeding key and its guide keys.
    """

    method: str = "fft_zncc"
    rotation_range_deg: float = 15.0
    rotation_step_deg: float = 5.0
    feature_fallback: str = "orb"
    positions: tuple[tuple[float, float], ...] = ()
    uniqueness_ratio: float | None = AMBIGUITY_RATIO
    rescue: SeedRescue | None = None

    def __post_init__(self) -> None:
        check_choice("Seeding.method", self.method, ("fft_zncc",))
        if self.rescue is not None and not isinstance(self.rescue, SeedRescue):
            raise TypeError(f"Seeding.rescue must be a SeedRescue or None, got {self.rescue!r}")
        set_float(self, "rotation_range_deg", low=0.0)
        set_float(self, "rotation_step_deg", low=0.0, low_open=True, high=5.0)
        check_choice("feature_fallback", self.feature_fallback, ("orb", "akaze", "none"))
        object.__setattr__(self, "positions", _xy_tuple("seed positions", self.positions, 0))
        if self.uniqueness_ratio is not None:
            set_float(self, "uniqueness_ratio", low=1.0, low_open=True)


@dataclass(frozen=True)
class Propagation:
    """Guide lattice and batched propagation (ARCH 6.2). guide_step "auto" = ceil(S / 2)."""

    guide_step: int | str = "auto"
    guide_family: str = "affine6"
    batch: int = 128                              # K [prop]
    neighbourhood: int = 4
    retry_ladder: int = 4
    breadth_first: bool = False                   # OpteCAL compat behaviour (teeth T5)

    def __post_init__(self) -> None:
        if self.guide_step != "auto":
            check_int("guide_step", self.guide_step, minimum=1)
        check_choice("guide_family", self.guide_family, ("affine6",))
        check_int("batch", self.batch, minimum=1)
        check_choice("neighbourhood", self.neighbourhood, (4, 8))
        check_int("retry_ladder", self.retry_ladder, minimum=0)
        if not isinstance(self.breadth_first, bool):
            raise TypeError("breadth_first must be a bool")


@dataclass(frozen=True)
class ROI:
    """Region of interest: its extent is not part of `settings_id`."""

    kind: str
    rect: tuple[int, int, int, int] | None = None
    vertices: tuple[tuple[float, float], ...] = ()
    sha256: str | None = None

    def __post_init__(self) -> None:
        check_choice("ROI.kind", self.kind, ("rectangle", "polygon", "mask"))
        if self.kind == "rectangle":
            if self.rect is None or len(self.rect) != 4:
                raise ValueError("a rectangle ROI needs rect = (x0, y0, width, height)")
            object.__setattr__(self, "rect", tuple(self.rect))
            for name, value, low in zip(("x0", "y0", "width", "height"), self.rect, (0, 0, 1, 1)):
                check_int(f"ROI {name}", value, minimum=low)
        elif self.kind == "polygon":
            object.__setattr__(self, "vertices", _xy_tuple("ROI polygon", self.vertices, 3))
        elif not isinstance(self.sha256, str) or not SHA256.fullmatch(self.sha256):
            raise ValueError("a mask ROI needs the mask image sha256 (64 lower-case hex)")

    @classmethod
    def rectangle(cls, x0: int, y0: int, width: int, height: int) -> ROI:
        return cls("rectangle", rect=(x0, y0, width, height))

    @classmethod
    def polygon(cls, vertices) -> ROI:
        return cls("polygon", vertices=tuple(vertices))

    @classmethod
    def mask(cls, sha256: str) -> ROI:
        return cls("mask", sha256=sha256)


@dataclass(frozen=True)
class Mask:
    """Crack, hole or exclusion mask: a mask image sha256 or a polyline/polygon (part of `settings_id`)."""

    kind: str
    sha256: str | None = None
    vertices: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        check_choice("Mask.kind", self.kind, ("crack", "hole", "exclude"))
        if (self.sha256 is None) == (not self.vertices):
            raise ValueError("a mask needs exactly one of sha256 or vertices")
        if self.sha256 is not None and not SHA256.fullmatch(self.sha256):
            raise ValueError("mask sha256 must be 64 lower-case hex")
        if self.vertices:
            object.__setattr__(self, "vertices", _xy_tuple("mask vertices", self.vertices, 2))


@dataclass(frozen=True)
class Scale:
    """Image scale in px/mm per axis, each with its standard uncertainty and source (KR-103; GPG2:4404). An
    uncertainty that was not given is None and stays unknown; a stated 0 stays 0.0 (lead rulings 101 (d), 104 (b)).
    `note` (D-166d, RQ6): the source in words, one line (for example the known width the scale was taken from);
    None is absent from the settings document, so a scale without a note serialises as it always did."""

    px_per_mm_x: float
    px_per_mm_y: float
    u_x: float | None
    u_y: float | None
    source: str
    note: str | None = None

    NOTE_MAX = 500

    def __post_init__(self) -> None:
        for name in ("px_per_mm_x", "px_per_mm_y"):
            set_float(self, name, low=0.0, low_open=True)
        for name in ("u_x", "u_y"):
            if getattr(self, name) is not None:
                set_float(self, name, low=0.0)
        check_choice("Scale.source", self.source, ("calibration_target", "fiducials", "fov_estimate"))
        if self.note is not None:
            if not isinstance(self.note, str):
                raise TypeError(f"Scale.note must be text, got {type(self.note).__name__}")
            if not self.note.strip() or "\n" in self.note or "\r" in self.note or len(self.note) > self.NOTE_MAX:
                raise ValueError(f"Scale.note must be one line of 1 to {self.NOTE_MAX} characters, got {self.note!r}")


@dataclass(frozen=True)
class Compat:
    """OpteCAL 1.0.8 switches other than the tap rule (Interpolant) and breadth-first (Propagation); KR-140. Each is
    a separate switch, off by default; `kdic.core.compat` states what each does (plan S7b track X)."""

    gain: bool = False
    c_metric: bool = False
    unscaled_convergence: bool = False
    float32_coefficients: bool = False
    tm_sqdiff_seed: bool = False
    roi_erosion: bool = False

    def __post_init__(self) -> None:
        for f in fields(self):
            if not isinstance(getattr(self, f.name), bool):
                raise TypeError(f"Compat.{f.name} must be a bool")

    def switches_on(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name))


@dataclass(frozen=True)
class Discontinuity:
    """Row kdic.discontinuity (KR-090; ARCH 6.6). Level 1, the subset tests of plan S7b rule 2, is the default, so
    detection is on in every run; levels 2-4 (masks, truncated support and split subsets; KR-091, KR-092, plan S12)
    are not in this build. alpha_field: the bound per frame on any flag in an intact field, in (0, 1); None takes
    the PROVISIONAL value of validation/criteria/provisional/s7b_discontinuity.json (plan S7b track D).

    The robust options of TRAIN8 unit T8-DISC (D-166b, D-167c), both None in the strict profile, which is 998e21cb's
    rule, and absent from the settings document when unset (`AnalysisSettings.to_dict`), so that profile keeps its
    settings_id. budget: None compares test (a)'s residual with the sensor noise alone; "neighbours" with the
    sensor noise times the level the guide nodes around the point show (`core.discontinuity_budget`). keep: None
    withholds a flagged point's value (D-81a); True keeps it with status CONVERGED, Flag.JUMP and a sigma that
    covers the jump, out of strain. `core.discontinuity_budget.robust` turns both on."""

    ROBUST = ("budget", "keep")

    level: int = 1
    alpha_field: float | None = None
    budget: str | None = None
    keep: bool | None = None

    def __post_init__(self) -> None:
        if self.budget is not None:
            if not isinstance(self.budget, str):
                raise TypeError(f"Discontinuity.budget must be None or 'neighbours', got {self.budget!r}")
            check_choice("Discontinuity.budget", self.budget, ("neighbours",))
        if self.keep is not None and self.keep is not True:
            raise ValueError(f"Discontinuity.keep must be None (withheld, D-81a) or True, got {self.keep!r}")
        check_int("Discontinuity.level", self.level, minimum=1)
        if self.level in (2, 3, 4):
            raise ValueError(f"discontinuity (KR-091): level {self.level} (masks, truncated support and split subsets, "
                             "KR-091 and KR-092) is not in this build; fix: use level 1, the subset tests (the default)")
        if self.level != 1:
            raise ValueError(f"Discontinuity.level must be 1 (levels 2-4: not in this build), got {self.level}")
        if self.alpha_field is not None:
            set_float(self, "alpha_field", low=0.0, low_open=True, high=1.0)
            if self.alpha_field == 1.0:
                raise ValueError("Discontinuity.alpha_field must be < 1, got 1.0")
