"""Settings advisor, theory-only part (KR-083; ARCH 3 metrology/advisor.py; plan S5 track A).

Provenance: written by the plan S5 track A builder from KR-083 (Statement (i)-(iv), the KR-083 (d)
recommendation rule), KR-074 (strain transfer), KR-071 (VSG) and NSF section 2 C1 (measured noise =
sigma_d ||K||_2 under white per-pixel displacement-equivalent noise sigma_d). No oracle or third-party code.

Before any correlation the advisor predicts, for each candidate subset size: the displacement noise
n = sigma_d ||K0||_2, the exact l10% of the equivalent kernel and MEI = n l10%; for a strain method also
n_e = sigma_d ||K_e||_2, l10%_e, the VSG and MEI_e = n_e l10%_e^2. sigma_d comes from the user or from the
image noise sigma_I and the rms grey-level gradient g along the component: sigma_d = sqrt(2) sigma_I / g when
both images carry the noise (KR-080: the residual variance of both images). The per-point Hessian predictor
(KR-080, metrology/uncertainty.py) arrives in plan S6, the pre-test mode (KR-083 (i)) with the noise floor in S8.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from kdic.metrology.records import ComponentPrediction, Prediction
from kdic.metrology.vsg import vsg
from kdic.theory.kernels import ORDERS, kernel, strain_kernel
from kdic.theory.transfer import kernel_l10
from kdic.theory.windows import check_size, describe

THEORY_VERSION = "kdic.theory equivalent-kernel model v1 (plan S5; R22 Appendix; NSF section 2 C1)"
LABEL_PREDICTED = "predicted; random part only; bias not included (KR-203, KR-173)"
LABEL_THEORY = ("theory only: equivalent-kernel model (R22 Appendix), white per-pixel noise, no interpolation "
                "error, infinitely resolved texture; the measured noise floor (KR-202) is the check")
SHAPE_ORDERS = {"affine": 1, "affine6": 1, "quadratic": 2, "quadratic12": 2, "cubic": 3, "cubic20": 3,
                "quartic": 4, "quartic30": 4}
GPG_MIN_SUBSET_PX = 21                 # GPG2 Rec. 5.1 (E2p:4619-4622) practical minimum
GPG_FEATURES_PER_SUBSET = 3            # subset >= 3 x feature size (GPG2:3069-3076)
GPG_STEP_RATIO = (1 / 3, 1 / 2)        # typical step / subset (GPG2:3086-3088)
GPG_HALF_SUBSET = 0.5                  # Example 2.3 (E2p:2088-2094): motion beyond about half a subset
_STRAIN_TO_VSG = {"WG": "WG", "CD": "CD", "PLS1": "PLS", "PLS3": "PLS"}


def shape_order(shape) -> int:
    """Polynomial order of a shape-function name ("affine", "quadratic12", ...) or an order 1-6."""
    if isinstance(shape, str) and shape in SHAPE_ORDERS:
        return SHAPE_ORDERS[shape]
    if not isinstance(shape, bool) and isinstance(shape, (int, np.integer)) and int(shape) in ORDERS:
        return int(shape)
    raise ValueError(f"unknown shape function {shape!r}; use one of {sorted(SHAPE_ORDERS)} or an order {ORDERS}")


def parse_sizes(sizes) -> tuple[int, ...]:
    """Candidate subset sizes: "first:step:last", "a,b,c" or a sequence of odd integers (KR-026)."""
    if isinstance(sizes, str):
        text = sizes.strip()
        try:
            if ":" in text:
                first, step, last = (int(p) for p in text.split(":"))
                if step < 1 or last < first:
                    raise ValueError
                values = list(range(first, last + 1, step))
            else:
                values = [int(p) for p in text.split(",")]
        except ValueError:
            raise ValueError(f"sizes must be 'first:step:last' or 'a,b,c', got {sizes!r}") from None
    else:
        values = list(sizes)
    if not values:
        raise ValueError("no candidate subset size")
    return tuple(check_size(v) for v in values)


def _positive(name: str, value) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return v


def sigma_d_from_image(sigma_i_gl: float, grad_rms_gl_per_px: float, both_images: bool = True) -> float:
    """Per-pixel displacement-equivalent noise (px): sqrt(2) sigma_I / g with noise in both images,
    sigma_I / g with a noise-free reference."""
    sigma = _positive("sigma_I (GL)", sigma_i_gl)
    grad = _positive("the rms grey-level gradient (GL/px)", grad_rms_gl_per_px)
    return (math.sqrt(2.0) if both_images else 1.0) * sigma / grad


@dataclass(frozen=True)
class StrainSpec:
    """Strain method of the prediction: WG, CD (step), PLS1 or PLS3 (step and half-width R)."""

    method: str
    step: int | None = None
    half_width: int | None = None

    def __post_init__(self) -> None:
        if self.method not in _STRAIN_TO_VSG:
            raise ValueError(f"unknown strain method {self.method!r}; choose one of {tuple(_STRAIN_TO_VSG)}")
        if self.method.startswith("PLS") and (self.step is None or self.half_width is None):
            raise ValueError(f"{self.method} needs a step and a half-width R (window 2R + 1 data points)")
        if self.method == "CD" and (self.step is None or self.half_width is not None):
            raise ValueError("CD needs a step and takes no half-width")
        if self.method == "WG" and (self.step is not None or self.half_width is not None):
            raise ValueError("WG uses the subset's own gradient: no step, no half-width")


@dataclass(frozen=True)
class SweepRow:
    size: int
    n_px: float
    l10_px: float
    mei_px2: float
    strain_n: float | None = None
    strain_l10_px: float | None = None
    strain_mei_px2: float | None = None
    strain_vsg_px: int | None = None


def predict_row(size: int, order: int, sigma_d: float, window: str = "square", strain: StrainSpec | None = None,
                **window_params) -> SweepRow:
    """Theory-only prediction for one subset size (see the module docstring)."""
    sigma_d = _positive("sigma_d (px)", sigma_d)
    k0 = kernel(size, order, window, **window_params)
    n, l10 = sigma_d * float(np.linalg.norm(k0)), kernel_l10(k0)
    if strain is None:
        return SweepRow(size, n, l10, n * l10)
    ke = strain_kernel(size, order, strain.method, step=strain.step, half_width=strain.half_width,
                       window=window, **window_params)
    ne, le = sigma_d * float(np.linalg.norm(ke)), kernel_l10(ke, "dy")
    est = vsg(_STRAIN_TO_VSG[strain.method], size, strain.step, half_width=strain.half_width)
    return SweepRow(size, n, l10, n * l10, ne, le, ne * le ** 2, est.px)


def rule_of_thumb_warnings(size: int, step: int | None = None, feature_size_px: float | None = None,
                           expected_displacement_px: float | None = None, initial_guess: bool = False
                           ) -> tuple[str, ...]:
    """GPG rule-of-thumb flags of KR-083 (ii)-(iii); the advisor flags, it never refuses."""
    out = []
    if size < GPG_MIN_SUBSET_PX:
        out.append(f"subset {size} px is below the GPG practical minimum of {GPG_MIN_SUBSET_PX} px "
                   "(GPG2 Rec. 5.1, E2p:4619-4622)")
    if feature_size_px is not None and size < GPG_FEATURES_PER_SUBSET * feature_size_px:
        out.append(f"subset {size} px is below three times the feature size {feature_size_px:g} px: below the "
                   "GPG practical minimum (GPG2:3069-3076)")
    if step is not None:
        ratio = step / size
        if not GPG_STEP_RATIO[0] <= ratio <= GPG_STEP_RATIO[1]:
            out.append(f"step-to-subset ratio {ratio:.2f} is outside the typical 1/3-1/2 (GPG2:3086-3088)")
    if expected_displacement_px is not None and not initial_guess and \
            expected_displacement_px > GPG_HALF_SUBSET * size:
        out.append(f"expected inter-frame displacement {expected_displacement_px:g} px exceeds about half the "
                   f"{size}-px subset and no initial guess is supplied (GPG2 Example 2.3, E2p:2088-2094)")
    return tuple(out)


@dataclass(frozen=True)
class Advice:
    rows: tuple[SweepRow, ...]
    recommended: int | None
    recommendation: str
    warnings: tuple[str, ...]
    labels: tuple[str, ...]
    tradeoff: str
    inputs: tuple[tuple[str, object], ...]
    window: str = "square"                          # the window and its explicit parameters, so that the ledger
    window_params: tuple[tuple[str, float], ...] = ()   # record of each size names that size's window (KR-224)


def _recommend(rows, target_noise, target_l10) -> tuple[int | None, str]:
    if target_noise is None and target_l10 is None:
        return None, "no target given: the sweep table only"
    meets_n = [r.size for r in rows if target_noise is None or r.n_px <= target_noise]
    meets_l = [r.size for r in rows if target_l10 is None or r.l10_px <= target_l10]
    both = sorted(set(meets_n) & set(meets_l))
    if target_noise is not None and target_l10 is not None:
        if not both:
            return None, (f"no candidate meets both targets (n <= {target_noise:g} px and l10% <= "
                          f"{target_l10:g} px): relax one of them")
        return both[0], (f"recommended subset: {both[0]} px, the smallest that meets n <= {target_noise:g} px "
                         f"and also gives l10% <= {target_l10:g} px")
    if target_noise is not None:
        if not meets_n:
            return None, f"no candidate subset meets the noise target n <= {target_noise:g} px"
        return min(meets_n), (f"recommended subset: {min(meets_n)} px, the smallest of the grid whose predicted "
                              f"n is <= {target_noise:g} px (KR-083 (d) rule)")
    if not meets_l:
        return None, f"no candidate subset meets the resolution target l10% <= {target_l10:g} px"
    return max(meets_l), (f"recommended subset: {max(meets_l)} px, the largest (least noisy) of the grid whose "
                          f"predicted l10% is <= {target_l10:g} px")


def _quoted(value: float) -> float:
    """A number as the trade-off sentence quotes it: 3 significant digits."""
    return float(f"{value:.3g}")


def _tradeoff(rows) -> str:
    """KR-083's plain-words trade-off from the smallest to the largest size. It is stated only when, at the 3
    digits quoted, n falls and l10% grows between them; a window whose radius or sigma_w fixes the support, or a
    one-size grid, gives equal ends (the rows differ only in the last bits, so exact floats cannot decide)."""
    lo, hi = min(rows, key=lambda r: r.size), max(rows, key=lambda r: r.size)  # the grid keeps its order (KR-026)
    mei = [r.mei_px2 for r in rows]
    n_lo, n_hi, l_lo, l_hi = (_quoted(v) for v in (lo.n_px, hi.n_px, lo.l10_px, hi.l10_px))
    if n_hi < n_lo and l_hi > l_lo:
        return (f"A larger subset lowers the predicted noise (n from {lo.n_px:.3g} to {hi.n_px:.3g} px) "
                f"but coarsens the spatial resolution (l10% from {lo.l10_px:.3g} to {hi.l10_px:.3g} px); "
                f"their product, the MEI, stays near {min(mei):.3g}-{max(mei):.3g} px^2 for this shape function "
                "and window, so a lower noise is always paid in resolution.")
    if (n_hi, l_hi) == (n_lo, l_lo):
        return (f"The subset size changes neither n ({lo.n_px:.3g} px) nor l10% ({lo.l10_px:.3g} px) over this "
                "grid, so it shows no trade-off between noise and spatial resolution.")
    return (f"Over this grid a larger subset does not trade noise for spatial resolution: from {lo.size} to "
            f"{hi.size} px, n goes from {lo.n_px:.3g} to {hi.n_px:.3g} px and l10% from {lo.l10_px:.3g} to "
            f"{hi.l10_px:.3g} px.")


def advise(sizes, shape, sigma_d: float, target_noise: float | None = None, target_l10: float | None = None,
           window: str = "square", step: int | None = None, strain: StrainSpec | None = None,
           feature_size_px: float | None = None, expected_displacement_px: float | None = None,
           initial_guess: bool = False, **window_params) -> Advice:
    """Sweep the candidate sizes, recommend one against the target(s) and flag the GPG rules of thumb."""
    grid, order = parse_sizes(sizes), shape_order(shape)
    sigma_d = _positive("sigma_d (px)", sigma_d)
    for name, value in (("the noise target (px)", target_noise), ("the l10% target (px)", target_l10),
                        ("the feature size (px)", feature_size_px)):
        if value is not None:
            _positive(name, value)
    if step is not None and (isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1):
        raise ValueError(f"the step must be an integer >= 1 px, got {step!r}")
    rows = tuple(predict_row(s, order, sigma_d, window, strain, **window_params) for s in grid)
    recommended, text = _recommend(rows, target_noise, target_l10)
    flagged = recommended if recommended is not None else grid[0]
    warnings = rule_of_thumb_warnings(flagged, step, feature_size_px, expected_displacement_px, initial_guess)
    windows = tuple(describe(window, s, **window_params) for s in grid)     # the window of each size, in grid order
    inputs = (("shape_order", order), ("window", windows),
              ("sigma_d_px", sigma_d), ("sizes", grid), ("strain", None if strain is None else strain.method),
              ("strain_step", None if strain is None else strain.step),
              ("strain_half_width", None if strain is None else strain.half_width),
              ("target_noise_px", target_noise), ("target_l10_px", target_l10))
    return Advice(rows, recommended, text, warnings, (LABEL_PREDICTED, LABEL_THEORY), _tradeoff(rows), inputs,
                  window, tuple(sorted(window_params.items())))


def to_prediction(advice: Advice, size: int) -> Prediction:
    """The ledger record (ARCH 4.6; KR-224) of the advice for one candidate size, with the window used at that
    size. The isotropic windows give u and v (and exx and eyy) the same prediction; the displacement 'VSG' entry
    carries the subset size."""
    row = next((r for r in advice.rows if r.size == size), None)
    if row is None:
        raise ValueError(f"size {size} px is not in the advice's sweep {[r.size for r in advice.rows]}")
    comps = [ComponentPrediction(c, row.n_px, row.l10_px, row.mei_px2, float(row.size), row.n_px) for c in "uv"]
    if row.strain_n is not None:
        comps += [ComponentPrediction(c, row.strain_n, row.strain_l10_px, row.strain_mei_px2,
                                      float(row.strain_vsg_px), row.strain_n) for c in ("exx", "eyy")]
    window = describe(advice.window, size, **dict(advice.window_params))
    return Prediction(tuple(comps), THEORY_VERSION, {**dict(advice.inputs), "window": window, "size": size})


def sweep_table(advice: Advice) -> list[str]:
    """Markdown rows of the sweep (used by `k-dic advise`)."""
    strain = advice.rows[0].strain_n is not None
    head = "| S [px] | n [px] | l10% [px] | MEI [px^2] |"
    head += " n_e [-] | l10%_e [px] | MEI_e [px^2] | VSG [px] |" if strain else ""
    lines = [head, "|" + "---|" * (8 if strain else 4)]
    for r in advice.rows:
        line = f"| {r.size} | {r.n_px:.4g} | {r.l10_px:.2f} | {r.mei_px2:.4g} |"
        if strain:
            line += f" {r.strain_n:.4g} | {r.strain_l10_px:.2f} | {r.strain_mei_px2:.4g} | {r.strain_vsg_px} |"
        lines.append(line)
    return lines
