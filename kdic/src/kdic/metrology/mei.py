"""MEI forms of validation/METRIC_DEFINITIONS.md v2: F4 (per-setting, code, matched-setting MEI, slope), F2
item 4 (method-bias correction), F5 item 4 (the matched-band family estimator and its significance rule) and
F8 item 1 (N_ind standard errors); the unit MEI of an equivalent kernel (NSF section 2 C1).

Provenance: written clean-room by the plan S5 track A builder from those definitions; no oracle or third-party code was opened. The names follow the
oracle signatures listed in validation/nversion/ORACLE_API_CARD.md section 2.10 where they exist.

Units: n in px (displacement) or [-] (strain); l10% in px; MEI in px^2 for both (MD F4 item 1).
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from kdic.theory.kernels import kernel
from kdic.theory.transfer import kernel_l10

STRAIN_MEI_FORMS = ("n_l2", "n2_l")       # MD F4 item 1: n l10%^2 (scored); n^2 l10% (column only)
CODE_MEI_K = 3                            # MD F4 item 5: the mean of the three lowest valued settings
SIGNIFICANCE_RATIO = 0.90                 # MD F5 item 4 [prop]: claimed improvement needs ratio <= 0.90
SIGNIFICANCE_UPPER = 0.95                 # ... and a one-sided 95 % upper bound < 0.95, on both forms
SLOPE_EXPECTED_STRAIN = -2.0              # MD F4 item 7: flag |p + 2| > 0.3 (j)
SLOPE_MAX_DEVIATION = 0.3
SLOPE_MIN_SETTINGS = 5                    # ... evaluated only with >= 5 monotone valued settings (j)


def mei_displacement(n, l10):
    """MEI_u = n x l10% (px^2), scalars or arrays (MD F4 item 1)."""
    return np.multiply(n, l10)


def mei_strain(n, l10, form: str = "n_l2"):
    """MEI_e = n x l10%^2 ("n_l2", the scored form) or n^2 x l10% ("n2_l", a column with no threshold)."""
    if form == "n_l2":
        return np.multiply(n, np.square(l10))
    if form == "n2_l":
        return np.multiply(np.square(n), l10)
    raise ValueError(f"unknown strain MEI form {form!r}; choose one of {STRAIN_MEI_FORMS}")


def unit_mei_of(k, quantity: str = "value") -> float:
    """MEI at sigma_d = 1 of kernel k: ||K||_2 l10%(K) for a value kernel, ||K||_2 l10%(K)^2 for "dy"."""
    k = np.asarray(k, dtype=float)
    l10 = kernel_l10(k, quantity)
    norm = float(np.linalg.norm(k))
    return norm * l10 if quantity == "value" else norm * l10 ** 2


def unit_mei(size: int, order: int, window: str = "square", quantity: str = "value", **window_params) -> float:
    """Unit MEI of the equivalent kernel of (size, order, window, quantity) (NSF section 2 C1-C2)."""
    return unit_mei_of(kernel(size, order, window, quantity, **window_params), quantity)


def code_mei(values: Iterable[float], k: int = CODE_MEI_K) -> float:
    """The mean of the k lowest finite values (all of them if fewer); NaN if none (MD F4 item 5)."""
    finite = sorted(v for v in (float(x) for x in values) if math.isfinite(v))
    return math.fsum(finite[:k]) / len(finite[:k]) if finite else math.nan


def code_mei_valued(meis: Sequence[float], valued: Sequence[bool], k: int = CODE_MEI_K) -> tuple[float, int]:
    """Code MEI over the settings whose l10% is a value (bounds never enter, MD F1 item 6), and the number
    of valued settings, which is reported beside it."""
    if len(meis) != len(valued):
        raise ValueError("one valued flag per setting")
    chosen = [float(m) for m, ok in zip(meis, valued) if ok and math.isfinite(float(m))]
    return code_mei(chosen, k), len(chosen)


def corrected_l10(l10_measured: float, l10_exact: float, l10_theory_fit: float) -> float:
    """MD F2 item 4: l10%_corr = l10%_meas x l10%(a) / l10%(b); NaN when (b) is a bound (NaN)."""
    if not (math.isfinite(l10_theory_fit) and l10_theory_fit > 0):
        return math.nan
    return l10_measured * l10_exact / l10_theory_fit


def matched_setting_mei(code: Mapping, ref: Mapping) -> dict:
    """MD F4 item 6: at every common length parameter the code's MEI against the reference code's, as
    100 (code / ref - 1) %, and their median; keys per_setting, median_pct, n_common."""
    common = sorted(p for p in set(code) & set(ref)
                    if math.isfinite(float(code[p])) and math.isfinite(float(ref[p])) and float(ref[p]) > 0)
    per = {p: 100.0 * (float(code[p]) / float(ref[p]) - 1.0) for p in common}
    median = statistics.median(per.values()) if per else math.nan
    return {"per_setting": per, "median_pct": median, "n_common": len(common)}


def loglog_slope(n, l10) -> float:
    """Least-squares slope p of log n against log l10% over the positive finite pairs (MD F4 item 7)."""
    n, l10 = np.asarray(n, dtype=float), np.asarray(l10, dtype=float)
    ok = np.isfinite(n) & np.isfinite(l10) & (n > 0) & (l10 > 0)
    if ok.sum() < 2:
        return math.nan
    return float(np.polyfit(np.log(l10[ok]), np.log(n[ok]), 1)[0])


def strain_slope_flag(params: Sequence[float], n, l10) -> bool | None:
    """MD F4 item 7 for strain: True when |p + 2| > 0.3; None (not evaluated) unless at least 5 valued
    settings exist and their l10% rise monotonically with the length parameter."""
    order = np.argsort(np.asarray(params, dtype=float), kind="stable")
    n, l10 = np.asarray(n, dtype=float)[order], np.asarray(l10, dtype=float)[order]
    ok = np.isfinite(n) & np.isfinite(l10)
    if ok.sum() < SLOPE_MIN_SETTINGS or not np.all(np.diff(l10[ok]) > 0):
        return None
    return bool(abs(loglog_slope(n[ok], l10[ok]) - SLOPE_EXPECTED_STRAIN) > SLOPE_MAX_DEVIATION)


# --- MD F5 item 4: the matched-band family estimator ---------------------------------------------------

def select_matched_settings(theory_l10: Mapping[int, float], band: tuple[float, float], n: int,
                            h_min: int | None = None, admissible: Iterable[int] | None = None) -> tuple[int, ...]:
    """The family's N settings: for N equally spaced targets in [l_lo, l_hi] of theoretical l10%, the grid
    point closest to each (a tie goes to the smaller size), from the sizes >= h_min in the admissible set.
    A target that selects a point already taken is a pre-registration error (ValueError)."""
    lo, hi = (float(b) for b in band)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"the band must be [l_lo, l_hi] with l_lo < l_hi, got {band!r}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"N must be a positive integer, got {n!r}")
    allowed = None if admissible is None else set(admissible)
    grid = sorted(s for s, v in theory_l10.items() if math.isfinite(float(v))
                  and (h_min is None or s >= h_min) and (allowed is None or s in allowed))
    if not grid:
        raise ValueError("no admissible grid point")
    targets = np.linspace(lo, hi, n) if n > 1 else np.array([(lo + hi) / 2])
    chosen: list[int] = []
    for t in targets:
        best = min(grid, key=lambda s: (abs(float(theory_l10[s]) - t), s))
        if best in chosen:
            raise ValueError(f"pre-registration error: target {t:.4g} px selects size {best} again")
        chosen.append(best)
    return tuple(chosen)


def family_mei(meis: Sequence[float]) -> float:
    """Geometric mean of the selected settings' MEI; NaN (not computed) if any is a bound or missing."""
    values = [float(m) for m in meis]
    if not values or not all(math.isfinite(v) and v > 0 for v in values):
        return math.nan
    return math.exp(math.fsum(math.log(v) for v in values) / len(values))


def family_ratio(candidate: Sequence[float], reference: Sequence[float]) -> float:
    """Candidate family MEI / reference family MEI (MD F5 item 4)."""
    c, r = family_mei(candidate), family_mei(reference)
    return c / r if math.isfinite(c) and math.isfinite(r) else math.nan


@dataclass(frozen=True)
class Significance:
    claimed: bool
    reasons: tuple[str, ...]


def significance(ratio_uncorrected: float, upper_uncorrected: float, ratio_corrected: float,
                 upper_corrected: float) -> Significance:
    """MD F5 item 4 significance rule: an improvement is claimed only when, on both the uncorrected and the
    corrected form, the ratio is <= 0.90 and its one-sided 95 % upper bound is < 0.95."""
    reasons = []
    for form, ratio, upper in (("uncorrected", ratio_uncorrected, upper_uncorrected),
                               ("corrected", ratio_corrected, upper_corrected)):
        if not (math.isfinite(ratio) and ratio <= SIGNIFICANCE_RATIO):
            reasons.append(f"{form} ratio {ratio:.4g} is not <= {SIGNIFICANCE_RATIO}")
        if not (math.isfinite(upper) and upper < SIGNIFICANCE_UPPER):
            reasons.append(f"{form} 95 % upper bound {upper:.4g} is not < {SIGNIFICANCE_UPPER}")
    return Significance(not reasons, tuple(reasons))


# --- MD F8 item 1: N_ind standard errors ---------------------------------------------------------------

def n_ind_cut(n_columns: int, length: float) -> float:
    """Independent samples along a 1-px cut: number of columns / L."""
    return n_columns / length


def n_ind_area(area_px2: float, subset_px: float) -> float:
    """Independent subsets of a 2-D field: scoring area / S^2."""
    return area_px2 / subset_px ** 2


def n_se_nind(n: float, n_ind: float) -> float:
    """SE of n, N_ind form: n / sqrt(2 (N_ind - 1))."""
    if not n_ind > 1:
        raise ValueError(f"N_ind must exceed 1, got {n_ind!r}")
    return n / math.sqrt(2.0 * (n_ind - 1.0))


def mei_se_nind(mei: float, n: float, n_se: float) -> float:
    """SE of one setting's MEI, N_ind form (n part only, l10% held fixed): MEI x SE(n) / n."""
    return mei * n_se / n
