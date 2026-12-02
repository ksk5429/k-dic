"""Pattern measures that see through uneven light and glare (KR-084, advisory; TRAIN8 unit T8-PAT, D-166).

Provenance: written from the TRAIN8 plan (unit T8-PAT), the measurements of the lab's 11 Nov 2026 records and
GPG2 5.2.7 (specification level). No third-party code.

`pattern.pattern_report` thresholds the ROI at one grey level (the p1-p99 midpoint). Under a light gradient or glare
that level separates bright areas from dark areas instead of paint from background: the 11 Nov photos (hand-sprayed
speckle on TPU, light gradient 1.6x to 3.7x, 8 to 10 % clipped) read 39 to 68 % dark, 1.8 to 2.5 features across
21 px and an autocorrelation width of 170 to 530 px, against 48 to 52 %, 3.7 to 3.9 and 5 px here. This module holds
what `pattern_report` adds beside its global-threshold fields, which keep their values (KR-084 (a), (b)):

- kept pixels: the ROI less the clipped pixels and a skirt of CLIP_GUARD_PX around them (the bloom of a glare patch
  is not pattern);
- local normalisation: z = (I - local mean) / local standard deviation over a window x window box, both taken over
  the kept pixels of the box only, so that z does not change under I -> a I + b with a slowly varying gain a > 0 and
  offset b; 0 where the box has no contrast. `pattern_report` takes its pattern measures again on z, over the kept
  pixels inside their bounding box, and a lag enters the periodicity search only where at least
  PERIODIC_MIN_OVERLAP of the kept pixels have a partner (with fewer pairs the overlap-normalised autocorrelation
  is noise, which read as 'periodic' on a masked ROI);
- light gradient: the ratio of the 95th to the 5th percentile of the local mean grey level (a LIGHT_BLOCK_PX box
  over the kept pixels) at the kept pixels whose box holds at least LIGHT_MIN_COVER of the fullest box; uneven above
  UNEVEN_LIGHT_RATIO. A region narrower than about two blocks reads low;
- subset advice: the smallest odd subset with at least `min_features` features across ("a minimum of three DIC
  pattern features", GPG2 5.2.7, lines 3066-3077). The feature size is the transition density turned over: adjacent
  pixel pairs per pair of unlike phase, rows and columns pooled. That is the pooled mean intercept of both phases
  without its loss of the runs that a border or a gap cuts (the report's intercepts do not count those, and the
  long runs go first: under the 11 Nov clip maps they read 1.5 to 4.9 % small, the transition density 0.1 to
  0.8 %). The advice stands on the global-threshold phases when the light is even and the clipped share at most
  CLIPPED_SHARE_LIMIT, else on the normalised ones. A doubtful advice is kept with its mark, never dropped:
  features coarse against the window (above COARSE_SHARE_OF_WINDOW x window; the z-score reads them small), or no
  measure to stand on.

Each number marked [prop] is a proposal; notes_r227/T8-PAT.md (TRAIN8) records how it was checked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from kdic.image.pattern import PhaseSize

NORMALISE_WINDOW_PX = 31           # [prop] the investigators' window (R8-DATA); 21 to 61 move the feature count < 7 %
LIGHT_BLOCK_PX = 65                # [prop] much larger than a feature, smaller than the 11 Nov specimens (107-366 px)
LIGHT_MIN_COVER = 0.5              # [prop] share of the fullest box a box must hold to count
UNEVEN_LIGHT_RATIO = 1.5           # [prop] evenly lit speckle of 3-12 px reads 1.1-1.4; the 11 Nov records 1.6-3.7
CLIP_GUARD_PX = 2                  # [prop] skirt left out around clipped pixels (R8-DATA used the same)
CLIPPED_SHARE_LIMIT = 0.005        # [prop] at 1 % clipped the global threshold's p99 is the clip level itself
COARSE_SHARE_OF_WINDOW = 1 / 3     # [prop] at a third of the window the z-score reads features about 3 % small
PERIODIC_MIN_OVERLAP = 0.5         # [prop] share of the kept pixels that must have a partner at a lag
FLAT_VARIANCE = 1e-9               # a box below this share of the ROI variance has no contrast
ROUNDOFF = 1e-12                   # ... or whose standard deviation is below this share of the grey level
BASIS_GLOBAL, BASIS_NORMALISED = "global threshold", "locally normalised"
NORMALISE_METHOD = ("z-score: (I - local mean) / local standard deviation over a window x window box, both over the "
                    "unclipped ROI pixels of the box; then the report's own measures on z")
LIGHT_METHOD = ("95th / 5th percentile of the local mean grey level (box over the unclipped ROI pixels) at the "
                "pixels whose box is at least half as full as the fullest")
ADVICE_RULE = "at least 3 pattern features across a subset (GPG2 5.2.7, lines 3066-3077; GPG2:2175-2177)"
FEATURE_METHOD = ("transition density: adjacent pixel pairs per pair of unlike phase, rows and columns pooled (the "
                  "pooled mean intercept, without the loss of the runs that a border or a gap cuts)")


@dataclass(frozen=True)
class NormalisedPattern:
    """`pattern_report`'s pattern measures on the locally normalised image, over the kept pixels."""
    window_px: int
    method: str
    n_pixels: int
    threshold: float
    dark_fraction: float
    dark: PhaseSize
    light: PhaseSize
    dark_features: int
    light_features: int
    features_per_subset: tuple[dict, ...]
    autocorr_size_px: float
    autocorr_size_x_px: float
    autocorr_size_y_px: float
    anisotropy: float
    periodic: bool
    secondary_peak: float
    secondary_peak_lag: tuple[int, int]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class LightGradient:
    block_px: int
    low: float
    high: float
    ratio: float
    uneven: bool
    method: str


@dataclass(frozen=True)
class SubsetAdvice:
    min_subset_px: int | None
    mean_feature_px: float
    min_features: int
    basis: str
    reason: str
    doubtful: bool
    note: str
    rule: str
    feature_method: str

    def features_across(self, size: int) -> float:
        """Features across a subset of `size` px, by the feature size this advice stands on."""
        return size / self.mean_feature_px


def check_window(window) -> None:
    if isinstance(window, bool) or not isinstance(window, int) or window < 3 or window % 2 == 0:
        raise ValueError(f"normalise_window must be an odd int >= 3 or None, got {window!r}")


def kept(valid: np.ndarray, clipped: np.ndarray, guard: int = CLIP_GUARD_PX) -> np.ndarray:
    """The ROI pixels the measures use: not clipped and not within `guard` px (a square) of a clipped pixel."""
    if guard > 0 and clipped.any():
        clipped = ndimage.binary_dilation(clipped, structure=np.ones((2 * guard + 1, 2 * guard + 1), bool))
    return valid & ~clipped


def bounding_box(keep: np.ndarray) -> tuple[slice, slice]:
    rows, cols = np.nonzero(keep.any(axis=1))[0], np.nonzero(keep.any(axis=0))[0]
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def _box(values: np.ndarray, keep: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: the number of kept pixels in its size x size box and the sum of `values` over them."""
    area = float(size * size)
    count = np.rint(ndimage.uniform_filter(keep.astype(np.float64), size=size, mode="constant") * area)
    total = ndimage.uniform_filter(np.where(keep, values, 0.0), size=size, mode="constant") * area
    return count, total


def local_normalise(img: np.ndarray, keep: np.ndarray, window: int = NORMALISE_WINDOW_PX) -> np.ndarray:
    """z-score of each kept pixel against the kept pixels of its window x window box; 0 elsewhere and where flat."""
    z = np.zeros(img.shape, dtype=np.float64)
    if not keep.any():
        return z
    d = img - img[keep].mean()                    # shifted first: less cancellation in the box variance
    count, first = _box(d, keep, window)
    second = _box(d * d, keep, window)[1]
    n = np.maximum(count, 1.0)
    mean = first / n
    var = second / n - mean * mean
    floor = FLAT_VARIANCE * float(np.mean(d[keep] ** 2)) + (ROUNDOFF * float(np.max(np.abs(img[keep])))) ** 2
    ok = keep & (var > floor)
    z[ok] = (d[ok] - mean[ok]) / np.sqrt(var[ok])
    return z


def light_gradient(img: np.ndarray, keep: np.ndarray, block: int = LIGHT_BLOCK_PX) -> LightGradient:
    nan = float("nan")
    if not keep.any():
        return LightGradient(block, nan, nan, nan, False, LIGHT_METHOD)
    count, total = _box(img, keep, block)
    at = keep & (count >= LIGHT_MIN_COVER * count[keep].max())
    low, high = (float(v) for v in np.percentile(total[at] / count[at], [5, 95]))
    uneven = bool(high > 0 and high > UNEVEN_LIGHT_RATIO * low)
    return LightGradient(block, low, high, high / low if low > 0 else nan, uneven, LIGHT_METHOD)


def feature_px(light: np.ndarray, valid: np.ndarray) -> float:
    """Pooled mean feature size by transition density: adjacent valid pixel pairs per pair of unlike phase."""
    pairs = unlike = 0
    for axis in (0, 1):
        phase, inside = np.moveaxis(light, axis, 0), np.moveaxis(valid, axis, 0)
        both = inside[1:] & inside[:-1]
        pairs += int(both.sum())
        unlike += int((both & (phase[1:] != phase[:-1])).sum())
    return pairs / unlike if unlike else float("nan")


def smallest_subset(mean_feature_px: float, min_features: int) -> int | None:
    """Smallest odd size (at least 3 px) with `min_features` features of `mean_feature_px` across; None if unknown."""
    if not math.isfinite(mean_feature_px) or mean_feature_px <= 0:
        return None
    size = max(3, math.ceil(min_features * mean_feature_px - 1e-9))
    return size if size % 2 else size + 1


def subset_advice(global_mean: float, normalised_mean: float | None, *, min_features: int, window: int | None,
                  light: LightGradient, clipped_fraction: float) -> SubsetAdvice:
    trouble = []
    if light.uneven:
        trouble.append("uneven light" if not math.isfinite(light.ratio) else f"uneven light ({light.ratio:.2f} x)")
    if clipped_fraction > CLIPPED_SHARE_LIMIT:
        trouble.append(f"{100 * clipped_fraction:.2f} % of the ROI clipped")
    doubtful, note = False, ""
    if trouble and normalised_mean is not None and math.isfinite(normalised_mean):
        basis, mean, reason = BASIS_NORMALISED, normalised_mean, " and ".join(trouble)
        if mean > COARSE_SHARE_OF_WINDOW * window:
            doubtful, note = True, (f"features of {mean:.1f} px are coarse against the {window} px normalisation "
                                    "window: their size reads small, so a larger subset may be needed")
    else:
        basis, mean = BASIS_GLOBAL, global_mean
        reason = " and ".join(trouble) if trouble else "even light and no clipped share to speak of"
        if trouble:
            doubtful = True
            note = "no locally normalised measure to stand on: the global threshold is not reliable here"
    size = smallest_subset(mean, min_features)
    if size is None:
        doubtful, note = True, "no feature size could be measured" + (f"; {note}" if note else "")
    return SubsetAdvice(size, float(mean), min_features, basis, reason, doubtful, note, ADVICE_RULE, FEATURE_METHOD)


def _pattern_line(label: str, block) -> str:
    across = "; ".join(f"{row['across']:.1f} features across {row['size']} px" for row in block.features_per_subset)
    return (f"pattern ({label}): dark share {100 * block.dark_fraction:.1f} %, mean feature "
            f"{block.dark.mean_px:.1f} px dark and {block.light.mean_px:.1f} px light, "
            f"{across or 'no subset size given'}, autocorrelation width {block.autocorr_size_px:.1f} px, "
            f"{'periodic' if block.periodic else 'not periodic'}")


def lines(report) -> tuple[str, ...]:
    """The report in plain lines: each pattern measure, the light gradient, the clipped share, the subset advice."""
    out = [_pattern_line(BASIS_GLOBAL, report)]
    if report.normalised is not None:
        out.append(_pattern_line(f"{BASIS_NORMALISED}, {report.normalised.window_px} px", report.normalised))
    g = report.light_gradient
    if math.isfinite(g.ratio):
        verdict = f"uneven: above {UNEVEN_LIGHT_RATIO:g} x" if g.uneven else f"even: at most {UNEVEN_LIGHT_RATIO:g} x"
        out.append(f"light gradient: {g.ratio:.2f} x between the 5th and the 95th percentile of the local mean over "
                   f"{g.block_px} px ({verdict})")
    else:
        out.append("light gradient: not measurable" + (" (uneven: the darkest local mean is 0 or below)" if g.uneven
                                                       else " (no light, or no unclipped pixel)"))
    out.append(f"clipped share: {100 * report.clipped_fraction:.2f} % of the ROI pixels ({report.clipped_method})")
    a = report.advice
    if a.min_subset_px is None:
        out.append(f"subset advice: none ({a.note})")
    else:
        out.append(f"subset advice: at least {a.min_subset_px} px, for {a.min_features} features of "
                   f"{a.mean_feature_px:.1f} px across ({a.basis} measure: {a.reason})"
                   + (f"; DOUBTFUL: {a.note}" if a.doubtful else ""))
    return tuple(out)
