"""Pattern-quality report (KR-084; ARCH 3 `image/pattern.py`).

Provenance: written from KR-084 and the GPG2 rules it quotes (specification level). MIG (mean intensity
gradient) and SSSIG (sum of squared subset intensity gradients) follow their published definitions (Pan et al.
2010, Opt. Lasers Eng. 48:469-477; Pan et al. 2008, Opt. Lasers Eng. 46:246-254). No third-party code.

Methods, each named in the report:
- threshold: the midpoint of the 1st and 99th percentiles of the ROI grey levels; "dark" is below it;
- feature size of each phase (light and dark are both features, GPG2:3750-3751): linear intercepts, the run
  lengths of the phase along rows and columns, runs cut by the image or ROI border excluded; the fractions of
  intercepts below 3 px and above 5 px (Caution 2.21);
- autocorrelation width: 2 x the lag at which the normalised autocorrelation of the ROI (mean removed, each
  lag divided by its overlap count and the variance), mean of the x and y axes, falls to 0.5 (linear
  interpolation between integer lags); the x and y widths give the anisotropy x / y (Caution 2.22);
- periodicity: the largest autocorrelation at lags of at least two widths (and 3 px), within a quarter of the
  ROI extent; periodic above PERIODIC_PEAK = 0.5 [prop] (Caution 2.22);
- features per subset (>= 3 dark or light features, GPG2:2175-2177; "a minimum of three transitions between
  dark and light pattern features in all directions", GPG2 5.2.7): "across" = S / the mean intercept of both
  phases pooled; also reported, the 8-connected components of each phase per ROI pixel times S^2 (dense
  patterns percolate, so components undercount them);
- MIG: the ROI mean of |grad I| by central differences (one-sided at the image border; numpy.gradient);
  SSSIG: sum of I_x^2 and of I_y^2 over each S x S subset that lies inside the ROI;
- one-dimensional (D-87b, `PatternReport.one_dimensional`): the x or the y autocorrelation width is undefined;
- contrast: p99 - p1 in counts and as a fraction of full scale, flagged below 50 % and below 20 % (Rec. 2.11);
  a 256-bin histogram over [0, full scale] (values outside counted in the end bins; Tip 2.30); fractions at
  0 and at full scale and the 8-connected clusters at full scale (Caution 2.16).

Beside these global-threshold fields, which keep their values, the report carries what sees through uneven light
and glare (TRAIN8 unit T8-PAT; `pattern_light` gives the methods): `normalised`, the same pattern measures on the
locally normalised image; `light_gradient` and `clipped_fraction`, each its own line; `advice`, the smallest subset
with three features across. `lines()` gives them as plain sentences, `cautions()` the warnings to act on.
Profiles (D-167a): the report always carries both views and assumes no default. A strict reader takes the
global-threshold fields and `warnings`, which are those of 998e21cb; a robust reader takes `cautions()`, `advice`
and `normalised`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from kdic.image import pattern_light
from kdic.image.pattern_light import LightGradient, NormalisedPattern, SubsetAdvice

PERIODIC_PEAK = 0.5            # [prop]
FEATURE_MIN_PX, FEATURE_MAX_PX = 3.0, 5.0          # GPG2 feature-size advice (Caution 2.21)
MIN_FEATURES_PER_SUBSET = 3                        # GPG2:2175-2177
CONTRAST_LOW, CONTRAST_MID = 0.2, 0.5              # Rec. 2.11
HIST_BINS = 256
_EIGHT = np.ones((3, 3), bool)
THRESHOLD_METHOD = "midpoint of the 1st and 99th percentiles (p1, p99) of the ROI grey levels"
INTERCEPT_METHOD = ("linear intercept: run lengths of the phase along rows and columns, threshold at the "
                    "p1-p99 midpoint, runs cut by the image or ROI border excluded")
AUTOCORR_METHOD = ("autocorrelation width at 0.5: 2 x the lag where the normalised autocorrelation (mean "
                   "removed, overlap-normalised), mean of the x and y axes, falls to 0.5")
CLIPPED_AT_FULL_SCALE = "pixels at or above full scale"
CLIPPED_BY_MAP = "the reader's saturated map and pixels at or above full scale"


@dataclass(frozen=True)
class PhaseSize:
    phase: str
    method: str
    mean_px: float
    median_px: float
    frac_below_3: float
    frac_above_5: float
    n_chords: int


@dataclass(frozen=True)
class PatternReport:
    full_scale: float
    n_pixels: int
    p1: float
    p99: float
    threshold: float
    threshold_method: str
    dark_fraction: float
    contrast_counts: float
    contrast_fraction: float
    contrast_flag: str
    histogram_range: tuple[float, float]
    histogram_counts: tuple[int, ...]
    frac_zero: float
    frac_max: float
    saturated_clusters: int
    largest_saturated_cluster: int
    dark: PhaseSize
    light: PhaseSize
    dark_features: int
    light_features: int
    features_per_subset: tuple[dict, ...]
    autocorr_size_px: float
    autocorr_size_x_px: float
    autocorr_size_y_px: float
    anisotropy: float
    autocorr_method: str
    periodic: bool
    secondary_peak: float
    secondary_peak_lag: tuple[int, int]
    mig: float
    mig_fraction: float
    sssig: tuple[dict, ...]
    warnings: tuple[str, ...]
    normalised: NormalisedPattern | None
    light_gradient: LightGradient
    clipped_fraction: float
    clipped_method: str
    advice: SubsetAdvice

    @property
    def one_dimensional(self) -> bool:
        """D-87b (Q11): the autocorrelation width along x or along y is undefined (it never falls to 0.5). A
        reading of two fields, not a field: `to_dict` is unchanged."""
        return not (math.isfinite(self.autocorr_size_x_px) and math.isfinite(self.autocorr_size_y_px))

    def to_dict(self) -> dict:
        """JSON-ready (non-finite floats become None)."""
        return _finite(asdict(self))

    def lines(self) -> tuple[str, ...]:
        """Plain lines: both pattern measures, the light gradient, the clipped share and the subset advice."""
        return pattern_light.lines(self)

    def cautions(self) -> tuple[str, ...]:
        """The warnings to act on: contrast and saturation, then the pattern warnings of the measure the advice
        stands on (under uneven light or glare the global-threshold ones mislead), then the advice's own mark."""
        normalised = self.advice.basis == pattern_light.BASIS_NORMALISED
        pattern = self.normalised.warnings if normalised else _pattern_warnings(vars(self))
        mark = (f"subset advice doubtful: {self.advice.note}",) if self.advice.doubtful else ()
        return _level_warnings(vars(self)) + pattern + mark


def _finite(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _inputs(image, full_scale, mask) -> tuple[np.ndarray, np.ndarray]:
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2 or min(img.shape) < 3:
        raise ValueError(f"a pattern report needs a 2-D grey image of at least 3 x 3 px, got shape {img.shape}")
    if not np.all(np.isfinite(img)):
        raise ValueError("the image holds NaN or inf")
    if isinstance(full_scale, bool) or not isinstance(full_scale, (int, float)) or not full_scale > 0:
        raise ValueError(f"full_scale must be a number > 0, got {full_scale!r}")
    valid = np.ones(img.shape, bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != img.shape or not valid.any():
        raise ValueError("the mask must have the image's shape and select at least one pixel")
    return img, valid


def _runs(state: np.ndarray) -> np.ndarray:
    """Lengths of the runs of state == 1 along rows whose two neighbours are state == 0 (other phase in ROI)."""
    s = np.pad(state, ((0, 0), (1, 1)), constant_values=-1)
    d = np.diff((s == 1).astype(np.int8), axis=1)
    r0, c0 = np.nonzero(d == 1)
    r1, c1 = np.nonzero(d == -1)
    keep = (s[r0, c0] == 0) & (s[r1, c1 + 1] == 0)
    return (c1 - c0)[keep]


def _phase_size(phase: np.ndarray, valid: np.ndarray, name: str) -> PhaseSize:
    state = np.where(valid, phase.astype(np.int8), np.int8(-1))
    chords = np.concatenate([_runs(state), _runs(state.T)]).astype(np.float64)
    if chords.size == 0:
        nan = float("nan")
        return PhaseSize(name, INTERCEPT_METHOD, nan, nan, nan, nan, 0)
    return PhaseSize(name, INTERCEPT_METHOD, float(chords.mean()), float(np.median(chords)),
                     float(np.mean(chords < FEATURE_MIN_PX)), float(np.mean(chords > FEATURE_MAX_PX)),
                     int(chords.size))


def _autocorrelation(img: np.ndarray, valid: np.ndarray, min_pairs: float = 0.0) -> np.ndarray:
    """Linear (zero-padded) autocorrelation, overlap-normalised; R[dy mod Ny, dx mod Nx]; NaN at a lag with
    `min_pairs` pixel pairs or fewer."""
    h, w = img.shape
    e = np.where(valid, img - img[valid].mean(), 0.0)
    var = float(np.sum(e * e)) / float(valid.sum())
    shape = (sfft.next_fast_len(2 * h - 1), sfft.next_fast_len(2 * w - 1))
    f = sfft.rfft2(e, shape)
    g = sfft.rfft2(valid.astype(np.float64), shape)
    num = sfft.irfft2(f.real ** 2 + f.imag ** 2, shape)
    cnt = np.rint(sfft.irfft2(g.real ** 2 + g.imag ** 2, shape))
    if var <= 0:
        return np.full(shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > min_pairs, num / (np.maximum(cnt, 1.0) * var), np.nan)


def _half_width(profile: np.ndarray) -> float:
    below = np.nonzero(profile[1:] < 0.5)[0]
    if below.size == 0:
        return float("nan")
    k = int(below[0]) + 1
    return 2.0 * ((k - 1) + (profile[k - 1] - 0.5) / (profile[k - 1] - profile[k]))


def _periodicity(r: np.ndarray, size: float, shape: tuple[int, int]) -> tuple[float, tuple[int, int]]:
    h, w = shape
    radius = max(2.0 * size, 3.0) if math.isfinite(size) else 3.0
    dy, dx = np.mgrid[-(h // 4):h // 4 + 1, -(w // 4):w // 4 + 1]
    vals = r[dy % r.shape[0], dx % r.shape[1]]
    ok = (np.hypot(dx, dy) >= radius) & np.isfinite(vals)
    if not ok.any():
        return float("nan"), (0, 0)
    vals = np.where(ok, vals, -np.inf)
    i = np.unravel_index(int(np.argmax(vals)), vals.shape)
    return float(vals[i]), (int(dx[i]), int(dy[i]))


def _sssig(gx: np.ndarray, gy: np.ndarray, valid: np.ndarray, sizes) -> tuple[dict, ...]:
    out = []
    for s in sizes:
        if isinstance(s, bool) or not isinstance(s, int) or s < 1:
            raise ValueError(f"subset sizes must be ints >= 1, got {s!r}")
        inside = ndimage.minimum_filter(valid.astype(np.uint8), size=s, mode="constant", cval=0) == 1
        row = {"size": s}
        for axis, g in (("x", gx), ("y", gy)):
            box = ndimage.uniform_filter(g * g, size=s, mode="constant") * (s * s)
            v = box[inside]
            stats = (float(v.min()), float(np.percentile(v, 5)), float(np.median(v))) if v.size else (
                float("nan"),) * 3
            row.update({f"{axis}_min": stats[0], f"{axis}_p5": stats[1], f"{axis}_median": stats[2]})
        out.append(row)
    return tuple(out)


def _level_warnings(r: dict) -> tuple[str, ...]:
    out = []
    if r["contrast_flag"] != "ok":
        out.append(f"contrast (p99 - p1) is {100 * r['contrast_fraction']:.1f} % of full scale, "
                   f"{r['contrast_flag']} (GPG2 Rec. 2.11)")
    if r["frac_max"] > 0 or r["frac_zero"] > 0:
        out.append(f"{100 * r['frac_max']:.3f} % of ROI pixels at full scale ({r['saturated_clusters']} "
                   f"clusters) and {100 * r['frac_zero']:.3f} % at 0 (GPG2 Caution 2.16)")
    return tuple(out)


def _pattern_warnings(r: dict) -> tuple[str, ...]:
    out = []
    small = [p.phase for p in (r["dark"], r["light"]) if p.median_px < FEATURE_MIN_PX]
    if small:
        out.append(f"median {' and '.join(small)} feature intercept below {FEATURE_MIN_PX:g} px: too fine, "
                   "aliasing risk (GPG2:2175-2177, Caution 2.21)")
    coarse = [p.phase for p in (r["dark"], r["light"]) if p.median_px > FEATURE_MAX_PX]
    if coarse:
        out.append(f"median {' and '.join(coarse)} feature intercept above {FEATURE_MAX_PX:g} px: coarse pattern "
                   "(GPG2:2175-2177)")
    if r["periodic"]:
        out.append(f"secondary autocorrelation peak {r['secondary_peak']:.2f} at lag {r['secondary_peak_lag']} "
                   "px: periodic pattern (GPG2 Caution 2.22)")
    for row in r["features_per_subset"]:
        if row["across"] < MIN_FEATURES_PER_SUBSET:
            out.append(f"{row['across']:.1f} features across a {row['size']} px subset, fewer than "
                       f"{MIN_FEATURES_PER_SUBSET} (GPG2:2175-2177, 5.2.7)")
    return tuple(out)


def _warnings(r: dict) -> tuple[str, ...]:
    return _level_warnings(r) + _pattern_warnings(r)


def _per_subset(sizes, dark: PhaseSize, light: PhaseSize, n_dark: int, n_light: int, n: int) -> tuple[dict, ...]:
    chords = dark.n_chords + light.n_chords
    mean = ((dark.mean_px * dark.n_chords if dark.n_chords else 0.0)
            + (light.mean_px * light.n_chords if light.n_chords else 0.0)) / chords if chords else float("nan")
    return tuple({"size": s, "across": s / mean, "dark_components": n_dark / n * s * s,
                  "light_components": n_light / n * s * s} for s in sizes)


def _structure(img: np.ndarray, valid: np.ndarray, subset_sizes, min_overlap: float = 0.0) -> dict:
    """Threshold, phases, feature sizes, autocorrelation width and periodicity of `img` over `valid`; a lag
    counts only where more than `min_overlap` of the valid pixels have a partner."""
    vals = img[valid]
    n = int(vals.size)
    p1, p99 = (float(v) for v in np.percentile(vals, [1, 99]))
    threshold = 0.5 * (p1 + p99)
    dark = (img < threshold) & valid
    light = (img >= threshold) & valid
    n_dark = int(ndimage.label(dark, structure=_EIGHT)[1])
    n_light = int(ndimage.label(light, structure=_EIGHT)[1])
    dark_size, light_size = _phase_size(dark, valid, "dark"), _phase_size(light, valid, "light")
    r = _autocorrelation(img, valid, min_overlap * n)
    k = max(2, min(img.shape) // 2)
    rx, ry = r[0, :k], r[:k, 0]
    size, size_x, size_y = _half_width(0.5 * (rx + ry)), _half_width(rx), _half_width(ry)
    peak, lag = _periodicity(r, size, img.shape)
    return {
        "p1": p1, "p99": p99, "threshold": threshold, "dark_fraction": float(dark.sum()) / n,
        "dark": dark_size, "light": light_size, "dark_features": n_dark, "light_features": n_light,
        "features_per_subset": _per_subset(subset_sizes, dark_size, light_size, n_dark, n_light, n),
        "autocorr_size_px": size, "autocorr_size_x_px": size_x, "autocorr_size_y_px": size_y,
        "anisotropy": size_x / size_y if math.isfinite(size_x) and math.isfinite(size_y) else float("nan"),
        "periodic": bool(math.isfinite(peak) and peak > PERIODIC_PEAK),
        "secondary_peak": peak, "secondary_peak_lag": lag, "feature_px": pattern_light.feature_px(light, valid),
    }


def _clipped(img: np.ndarray, valid: np.ndarray, at_max: np.ndarray, saturated) -> tuple[np.ndarray, str]:
    if saturated is None:
        return at_max, CLIPPED_AT_FULL_SCALE
    sat = np.asarray(saturated, dtype=bool)
    if sat.shape != img.shape:
        raise ValueError(f"the saturated map must have the image's shape {img.shape}, got {sat.shape}")
    return valid & (sat | at_max), CLIPPED_BY_MAP


def _beside(img, valid, clipped, how, window, subset_sizes, global_feature) -> dict:
    """The fields beside the global ones (unit T8-PAT): normalised block, light gradient, clipped share, advice."""
    keep = pattern_light.kept(valid, clipped)
    box = pattern_light.bounding_box(keep) if keep.any() else (slice(None), slice(None))
    light = pattern_light.light_gradient(img[box], keep[box])
    normalised = feature = None
    if window is not None and keep.any():
        s = _structure(pattern_light.local_normalise(img[box], keep[box], window), keep[box], subset_sizes,
                       pattern_light.PERIODIC_MIN_OVERLAP)
        del s["p1"], s["p99"]
        feature = s.pop("feature_px")
        normalised = NormalisedPattern(window, pattern_light.NORMALISE_METHOD, int(keep.sum()), **s,
                                       warnings=_pattern_warnings(s))
    share = float(clipped.sum()) / int(valid.sum())
    advice = pattern_light.subset_advice(global_feature, feature, min_features=MIN_FEATURES_PER_SUBSET,
                                         window=window, light=light, clipped_fraction=share)
    return {"normalised": normalised, "light_gradient": light, "clipped_fraction": share, "clipped_method": how,
            "advice": advice}


def pattern_report(image, *, full_scale: float, mask=None, subset_sizes=(21, 31, 41), saturated=None,
                   normalise_window: int | None = pattern_light.NORMALISE_WINDOW_PX) -> PatternReport:
    """KR-084 report of a reference image (or ROI); grey levels in counts, `full_scale` = 2^bits - 1.

    `saturated`: the reader's map of clipped pixels (e.g. `ArwImage.saturated`), counted with the pixels at full
    scale. `normalise_window`: box of the local normalisation in px (odd), None for no normalised block. Neither
    changes a global-threshold field."""
    img, valid = _inputs(image, full_scale, mask)
    if normalise_window is not None:
        pattern_light.check_window(normalise_window)
    fs = float(full_scale)
    vals = img[valid]
    n = int(vals.size)
    at_max = valid & (img >= fs)
    clipped, how = _clipped(img, valid, at_max, saturated)
    s = _structure(img, valid, subset_sizes)
    p1, p99, feature = s["p1"], s["p99"], s.pop("feature_px")
    spread = p99 - p1
    frac = spread / fs
    flag = "below 20 %" if frac < CONTRAST_LOW else "below 50 %" if frac < CONTRAST_MID else "ok"
    hist, _ = np.histogram(np.clip(vals, 0.0, fs), bins=HIST_BINS, range=(0.0, fs))
    labels, n_sat = ndimage.label(at_max, structure=_EIGHT)
    largest = int(np.bincount(labels.ravel())[1:].max()) if n_sat else 0
    gy, gx = np.gradient(img)
    mig = float(np.hypot(gx, gy)[valid].mean())
    fields = {
        **s, "full_scale": fs, "n_pixels": n, "threshold_method": THRESHOLD_METHOD, "contrast_counts": spread,
        "contrast_fraction": frac, "contrast_flag": flag, "histogram_range": (0.0, fs),
        "histogram_counts": tuple(int(c) for c in hist), "frac_zero": float((valid & (img <= 0)).sum()) / n,
        "frac_max": float(at_max.sum()) / n, "saturated_clusters": int(n_sat), "largest_saturated_cluster": largest,
        "autocorr_method": AUTOCORR_METHOD, "mig": mig, "mig_fraction": mig / fs,
        "sssig": _sssig(gx, gy, valid, subset_sizes),
    }
    beside = _beside(img, valid, clipped, how, normalise_window, subset_sizes, feature)
    return PatternReport(**fields, warnings=_warnings(fields), **beside)


def pattern_maps(image, *, window: int) -> dict[str, np.ndarray]:
    """Maps of local mean, local contrast (standard deviation) over `window` px and |grad I| (KR-084)."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2 or min(img.shape) < 3:
        raise ValueError(f"maps need a 2-D grey image of at least 3 x 3 px, got shape {img.shape}")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    shifted = img - img.mean()               # shift first: no cancellation in E[x^2] - E[x]^2
    mean = ndimage.uniform_filter(shifted, size=window, mode="mirror")
    var = ndimage.uniform_filter(shifted * shifted, size=window, mode="mirror") - mean * mean
    gy, gx = np.gradient(img)
    return {"local_mean": mean + img.mean(), "local_contrast": np.sqrt(np.maximum(var, 0.0)),
            "gradient_magnitude": np.hypot(gx, gy)}
