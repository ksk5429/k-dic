"""OpteCAL 1.0.8 compatibility switches (KR-140; plan S7b track X: X0's fields and options, X1 and X2).

Provenance: written by the S7b X author (X0's refusal version, then X1 and X2) from KDIC_REQUIREMENTS.md KR-140
and the written specification of the compatibility work, at specification level, through an
extracted brief; no OpteCAL source or output, no third-party code. Owner: the
X author alone.

KR-140 names nine items, each a separate switch, all off by default, so a default run is unchanged bit for bit:
- `unscaled_convergence`: the plain Euclidean norm of the increment's true derivatives (du, du_x, du_y, dv, dv_x,
  dv_y) at most 1e-4, with at most 25 iterations (A1 C24-C25; OS C21), in place of the scaled edge increment
  (KR-023) (`solver_options`, read by `core.icgn`; IC-GN only);
- `gain`: the least-squares gain f~.g~/|g~|^2 (A1 C14; S6's gain rule 1);
- `tap_rule`: the floor(x + 0.5) - floor(n/2) first tap of the current image's spline (A1 C34;
  `Interpolant.tap_rule = "compat"`, S5);
- `float32_coefficients`: both images' B-spline coefficients rounded to float32 and stored back in float64,
  arithmetic unchanged (A1 C36; `float32_pair`, called by `core.pair_prep` right after `ImagePair.build`);
- `c_metric`: OpteCAL's mean-normalised residual C (A1 C15; S6) and its classes (`c_class`; A1 C18, OS C31), which
  replace the ARCH 6.1 acceptance: a point the solver ended CONVERGED is accepted when C < 0.10, else it is
  REJECTED_NOISE (`c_status`, in `PairSolver.solve` and `kdic.solve_points`);
- `breadth_first` (`Propagation.breadth_first`, with `Propagation.neighbourhood` 8): 8-neighbour waves that inherit
  the parent warp (OS C28; `core.compat_wave`, dispatched by `core.guide.build_guide`);
- `tm_sqdiff_seed`: an integer TM_SQDIFF_NORMED seed in a 500 px box (OS C30; `core.compat_seed`, dispatched by
  `core.field._seeds`);
- `roi_erosion`: the ROI eroded once with an (S//2) x (S//2) kernel (OS C27; `erode_roi`, applied by
  `core.grid.roi_mask_for`, so every point set and S8's predictor stream see it);
- the grid anchored at the origin: S7's lattice already, so it has no switch.
The profile "optecal-1.0.8" (`profile_settings`, `k-dic analyse --compat`) turns on every switch; `block` names it,
with the switches on, in the result's compat block, in provenance.json and in every export. `scope_refusals` states
the combinations refused before a run. This module imports nothing from kdic at load, so the settings modules may
import it.
"""
from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING, Iterable

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from kdic.core.screen import ImagePair
    from kdic.settings import AnalysisSettings

COMPAT_PROFILE = "optecal-1.0.8"
# KR-140's switches in its order (`k-dic analyse --compat-switch NAME`); its ninth item, the grid anchored at the
# origin, is S7's lattice and needs none.
SWITCHES = ("unscaled_convergence", "gain", "tap_rule", "float32_coefficients", "c_metric", "breadth_first",
            "tm_sqdiff_seed", "roi_erosion")
UNSCALED_TOL = 1e-4         # ||dp||_2, pixels and dimensionless gradients mixed (A1 C24; OS C21)
UNSCALED_MAX_ITER = 25      # OS C21
C_CONVERGED = 0.10          # the default rejection threshold, the fraction of "10 %" (OS C16, C22; A1 C19)
C_POOR = 0.8                # the hard-coded poor-convergence bound (A1 C18; OS C21)
C_CLASSES = {"none": 0, "converged": 1, "poor": 2}       # the three classes and their codes (A1 C18)
NEIGHBOURHOOD = 8           # breadth-first waves reach the 8 neighbours (OS C28)


def with_switches(settings: AnalysisSettings, names: Iterable[str]) -> AnalysisSettings:
    """`settings` with the named switches of `SWITCHES` on: `Compat` fields, `Interpolant.tap_rule = "compat"` and
    `Propagation.breadth_first` with the 8-neighbourhood. No name: `settings` itself."""
    names = tuple(dict.fromkeys(names))
    unknown = [n for n in names if n not in SWITCHES]
    if unknown:
        raise ValueError(f"compat (KR-140): unknown switch(es) {unknown}; fix: choose from {', '.join(SWITCHES)}")
    if not names:
        return settings
    fields = {f.name for f in dataclasses.fields(settings.compat)}
    changes = {}
    if fields.intersection(names):
        changes["compat"] = dataclasses.replace(settings.compat, **{n: True for n in names if n in fields})
    if "tap_rule" in names:
        changes["interpolant"] = dataclasses.replace(settings.interpolant, tap_rule="compat")
    if "breadth_first" in names:
        changes["propagation"] = dataclasses.replace(settings.propagation, breadth_first=True,
                                                     neighbourhood=NEIGHBOURHOOD)
    from kdic.settings import GPGRuleWarning  # noqa: PLC0415  (nothing from kdic at load, module docstring)
    with warnings.catch_warnings():           # given when `settings` was made; no switch changes a field they read
        warnings.simplefilter("ignore", GPGRuleWarning)
        return dataclasses.replace(settings, **changes)


def switches_on(settings: AnalysisSettings) -> tuple[str, ...]:
    """The switches of `SWITCHES` that `settings` turns on, in KR-140's order."""
    on = set(settings.compat.switches_on())
    if settings.interpolant.tap_rule == "compat":
        on.add("tap_rule")
    if settings.propagation.breadth_first:
        on.add("breadth_first")
    return tuple(n for n in SWITCHES if n in on)


def profile_settings(settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` under the profile "optecal-1.0.8": every KR-140 switch on (its ninth item is S7's lattice)."""
    return with_switches(settings, SWITCHES)


def profile_of(settings: AnalysisSettings) -> str | None:
    """"optecal-1.0.8" when every switch is on, else None."""
    return COMPAT_PROFILE if switches_on(settings) == SWITCHES else None


def block(settings: AnalysisSettings) -> dict:
    """The compat block of a run (the result's diagnostics, provenance.json, every export): {"switches_on": [...]},
    with "profile": "optecal-1.0.8" when the profile is on. A default run's block is {"switches_on": []}, as before."""
    out: dict = {"switches_on": list(switches_on(settings))}
    if profile_of(settings) is not None:
        out["profile"] = COMPAT_PROFILE
    return out


def scope_refusals(settings: AnalysisSettings) -> list[str]:
    """The compat combinations refused before a run (`core.reference.scope_refusals`), each "<rule>: <cause>; fix:
    <fix>": breadth_first with the 4-neighbourhood; unscaled_convergence and gain with FA-GN (the gain: lead ruling 58
    1.25 (a), so `analyse` refuses it before it reserves a run folder, not only while preparing frame 1)."""
    out = []
    p = settings.propagation
    if p.breadth_first and p.neighbourhood != NEIGHBOURHOOD:
        out.append("propagation: breadth_first (OpteCAL's breadth-first 8-neighbour waves, KR-140) needs the "
                   f"8-neighbour lattice, and the settings ask for neighbourhood {p.neighbourhood}; fix: set "
                   "Propagation neighbourhood 8 (the profile and --compat-switch breadth_first set it)")
    if settings.compat.unscaled_convergence and settings.shape_function.solver != "icgn":
        out.append(_FAGN_UNSCALED)
    if settings.compat.gain and settings.shape_function.solver != "icgn":
        out.append(_FAGN_GAIN)
    return out


_FAGN_UNSCALED = ("compat: unscaled_convergence (OpteCAL's unscaled ||dp||_2 <= 1e-4 with 25 iterations, KR-140) is "
                  "a test of the IC-GN loop, and the settings ask for the FA-GN solver; fix: use the IC-GN solver "
                  "(ShapeFunction solver 'icgn') or leave the switch off")
_FAGN_GAIN = ("compat: gain (OpteCAL's least-squares gain f~.g~/|g~|^2, A1 C14, KR-140) is a rule of the IC-GN loop, "
              "and the settings ask for the FA-GN solver, which minimises the ZNSSD itself; fix: use the IC-GN solver "
              "(ShapeFunction solver 'icgn') or leave the switch off")


# ------------------------------------------------------------------ unscaled convergence (track X2)
def solver_options(options, settings: AnalysisSettings):
    """S6's `core.icgn.SolverOptions` under `Compat.unscaled_convergence`: tol 1e-4 on the unscaled ||dp||_2 and at
    most 25 iterations, whatever `Solver` holds (A1 C24-C25; OS C21), the rest of `options` kept; `options` itself
    when the switch is off. OpteCAL's loop is an IC-GN loop, so the switch with FA-GN is refused."""
    if not settings.compat.unscaled_convergence:
        return options
    if settings.shape_function.solver != "icgn":
        raise ValueError(_FAGN_UNSCALED)
    return dataclasses.replace(options, tol_px=UNSCALED_TOL, max_iter=UNSCALED_MAX_ITER, unscaled=True)


# ------------------------------------------------------------------ the C classes (track X1)
def c_class(c) -> np.ndarray:
    """OpteCAL's class of each C value (A1 C18; OS C31): 1 converged if C < 0.10, else 2 poor if C < 0.8, else 0
    none; NaN fails both comparisons and is 0. int8, the shape of `c`."""
    a = np.asarray(c, dtype=np.float64)
    out = np.zeros(a.shape, np.int8)
    with np.errstate(invalid="ignore"):
        out[a < C_POOR] = C_CLASSES["poor"]
        out[a < C_CONVERGED] = C_CLASSES["converged"]
    return out


def c_status(exit_status, c) -> np.ndarray:
    """The acceptance under `Compat.c_metric` (OS C31: "a subset that is not CONVERGED does not seed neighbours"):
    a point the solver ended CONVERGED stays CONVERGED when its C class is converged (C < 0.10) and becomes
    REJECTED_NOISE otherwise (the poor and none classes, NaN included); every other exit keeps its label.
    It replaces the ARCH 6.1 rule's status (`core.accept.apply`). int8, the shape of `exit_status`."""
    from kdic.status import Status  # noqa: PLC0415  (nothing from kdic at load, module docstring)
    out = np.array(exit_status, dtype=np.int8, copy=True)
    out[(out == Status.CONVERGED) & (c_class(c) != C_CLASSES["converged"])] = Status.REJECTED_NOISE
    return out


# ------------------------------------------------------------------ ROI erosion (track X1)
def erode_roi(mask, S: int) -> np.ndarray:
    """The ROI eroded once with a k x k kernel of ones, k = S // 2 (OS C27, step 2): a pixel stays when every pixel of
    the kernel placed with its anchor (k // 2, k // 2) on it is in the ROI, so a rectangle [x0, x1] becomes
    [x0 + k // 2, x1 - (k - 1 - k // 2)]; outside the image counts as inside, so the image border does not erode
    ([Inf]: OS C27 says "eroded once", read as an erosion with the default anchor and border). k <= 1: the mask
    itself. Read-only bool, the shape of `mask`."""
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.ndim != 2:
        raise ValueError(f"the ROI mask must be a 2-D bool image, got {m.dtype} {m.shape}")
    if isinstance(S, bool) or not isinstance(S, (int, np.integer)) or S < 1:
        raise ValueError(f"the subset size must be a positive integer, got {S!r}")
    k = int(S) // 2
    out = m.copy() if k <= 1 else ndimage.binary_erosion(m, structure=np.ones((k, k), bool), border_value=1)
    out.setflags(write=False)
    return out


# ------------------------------------------------------------------ single-precision coefficients (track X1)
def _rounded(c: np.ndarray) -> np.ndarray:
    return np.asarray(c, dtype=np.float64).astype(np.float32).astype(np.float64)


def float32_pair(pair: ImagePair, settings: AnalysisSettings) -> ImagePair:
    """The pair the solvers use (`core.pair_prep.prepare_pair`, right after `ImagePair.build`, on both paths): `pair`
    itself unless `Compat.float32_coefficients`. With the switch, the pair rebuilt from its filled images (`reference`,
    `current`) with its degree and tap rule: both images' B-spline coefficients rounded to float32 and stored in
    float64, arithmetic unchanged (A1 C36), the reference tables f, f_x, f_y recomputed from the rounded coefficients
    (never the tables rounded) and the current image's rounded coefficients padded by whole-sample mirroring, as
    `ImagePair.build` pads them. Everything else of the pair is kept."""
    if not settings.compat.float32_coefficients:
        return pair
    from kdic.core.subset import ReferenceTables  # noqa: PLC0415  (nothing from kdic at load, module docstring)
    from kdic.image.bspline import BSplineImage, spline_coefficients  # noqa: PLC0415
    rc = _rounded(spline_coefficients(pair.reference, pair.degree))
    tables = ReferenceTables.from_spline(BSplineImage(rc, pair.degree, "correct"))     # as ImagePair.build
    cc = _rounded(spline_coefficients(pair.current, pair.degree))
    coeffs = np.ascontiguousarray(np.pad(cc, pair.pad, mode="reflect"))
    coeffs.setflags(write=False)
    return dataclasses.replace(pair, tables=tables, coeffs=coeffs)
