"""Heteroscedastic image-noise model from both images, its fallbacks and the pixel-noise autocorrelation
(KR-081, KR-223 (a); ARCH 6.4 item 1 and J3; ARCH 3 `image/noise_model.py`).

Provenance: written from KR-081, KR-223 and ARCH 6.4 (specification level); the single-image residual uses the
3 x 3 mask of Immerkaer (1996, Comput. Vis. Image Underst. 64(2):300-302). No third-party code.

- Static pair: sigma_I = std(I1 - I2, ddof) / sqrt(2) on a stated pixel set (KR-081 (b)); the variance curve
  takes, per grey bin of the pair mean, var(I1 - I2, ddof) / 2, i.e. it assumes the two frames carry equal noise.
- Static series (N >= 2 frames): per pixel the temporal variance (ddof 1) against the temporal mean, averaged
  per bin.
- Single image (fallback, flagged "lower" confidence): r = (I * M) / 6 with M = [[1, -2, 1], [-2, 4, -2],
  [1, -2, 1]] has variance sigma^2 for white noise; per bin of the 3 x 3 local mean, sigma = 1.4826 median|r|.
  Speckle texture leaks into r, so on real patterns this over-estimates the noise.
- A single sigma_I (homoscedastic) is the last fallback.
- Bins hold equal pixel counts (quantiles of the level), so each bin has about the same sampling error. Each
  curve also carries the count-weighted line var = slope * level + intercept (the photon-transfer form), which
  extends the binned curve beyond its first and last bin. Variances are clamped at 0.
- Both images enter separately: s^2(x) = var_ref(I_ref(x)) + gain^2 var_def(I_def(x')) (ARCH 6.4 item 1).
- Autocorrelation: rho(dx, dy) of the static-pair difference at every lag of the half plane up to `max_lag` px
  (rho(-d) = rho(d)); the correlated model is named when max |rho| > RHO_THRESHOLD = 0.1 (ARCH 6.4 J3 [prop]).
- `build_noise_model` refuses static frames with equal values (as the float64 the estimators take) under spec 002
  FR-009's duplicate rule (`kdic.io.equal_samples`; lead ruling 32 (c)): a repeated or bracketed exposure would
  give a zero variance curve and with it a zero pixel variance (lane RAWDUP fix round 1, V1-W1).
- Static frames are arrays or images of `kdic.io.images.read_image` (a refusal then names the file). NaN or inf in
  the pixels an estimator uses is refused; outside the mask it is ignored (AUD2 IMG-2, lead ruling 84 (a)).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy import ndimage

from kdic.image import frame_cache

RHO_THRESHOLD = 0.1            # ARCH 6.4 J3, KR-223 [prop]
N_BINS = 32
SINGLE_IMAGE_BINS = 16
MAX_LAG = 3                    # KR-223: lags up to 3 px
EQUAL_STATIC = "; static images with equal samples would give a zero image-noise variance"
_MAD_TO_SIGMA = 1.482602218505602                      # 1 / Phi^-1(3/4), Gaussian residuals
_LAPLACE = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]]) / 6.0


@dataclass(frozen=True)
class NoiseEstimate:
    """sigma_I of a static pair, with its ddof and pixel set (ORACLE_API_CARD 5.3)."""

    sigma: float
    ddof: int
    n_pixels: int
    pixel_set: str          # "all" or "mask"
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class VarianceCurve:
    """Per-image noise variance against grey level (GL^2 against GL)."""

    level: tuple[float, ...]
    variance: tuple[float, ...]
    count: tuple[int, ...]
    slope: float
    intercept: float
    method: str
    confidence: str = "normal"          # "normal" or "lower" (single-image estimator)

    def variance_at(self, levels, form: str = "binned") -> np.ndarray:
        """Variance at grey levels: "binned" interpolates between bin means (the fitted slope beyond the end
        bins); "linear" is the fitted line. Never negative."""
        x = np.asarray(levels, dtype=np.float64)
        if form == "linear" or (form == "binned" and len(self.level) < 2):
            out = self.slope * x + self.intercept
        elif form == "binned":
            lv, vv = np.asarray(self.level), np.asarray(self.variance)
            out = np.interp(x, lv, vv)
            out = np.where(x < lv[0], vv[0] + self.slope * (x - lv[0]), out)
            out = np.where(x > lv[-1], vv[-1] + self.slope * (x - lv[-1]), out)
        else:
            raise ValueError(f"form must be 'binned' or 'linear', got {form!r}")
        return np.maximum(out, 0.0)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Autocorrelation:
    """rho(dx, dy) of the static-pair difference on the half plane dy > 0 or (dy = 0, dx > 0)."""

    lags: tuple[tuple[int, int], ...]
    rho: tuple[float, ...]
    max_abs: float
    correlated: bool
    threshold: float
    n_pixels: int
    method: str

    def rho_at(self, dx: int, dy: int) -> float:
        if dy < 0 or (dy == 0 and dx < 0):
            dx, dy = -dx, -dy
        try:
            return self.rho[self.lags.index((dx, dy))]
        except ValueError:
            raise ValueError(f"lag ({dx}, {dy}) is not estimated (lags up to {max(map(max, self.lags))} px)") \
                from None

    def to_dict(self) -> dict:
        return {"lags": [list(lag) for lag in self.lags], "rho": list(self.rho), "max_abs": self.max_abs,
                "correlated": self.correlated, "threshold": self.threshold, "n_pixels": self.n_pixels,
                "method": self.method}


@dataclass(frozen=True)
class NoiseModel:
    """The noise of the reference and of the current image, and the pixel-noise correlation (ARCH 6.4)."""

    reference: VarianceCurve
    current: VarianceCurve
    autocorrelation: Autocorrelation | None = None
    notes: tuple[str, ...] = ()

    @property
    def confidence(self) -> str:
        return "lower" if "lower" in (self.reference.confidence, self.current.confidence) else "normal"

    @property
    def model(self) -> str:
        """The propagation model the uncertainty statement names (KR-223)."""
        return "correlated" if self.autocorrelation is not None and self.autocorrelation.correlated \
            else "independent"

    def pixel_variance(self, i_ref, i_def, gain: float = 1.0) -> np.ndarray:
        """s^2 = var_ref(I_ref) + gain^2 var_def(I_def) (ARCH 6.4 item 1)."""
        return self.reference.variance_at(i_ref) + gain ** 2 * self.current.variance_at(i_def)

    def to_dict(self) -> dict:
        return {"reference": self.reference.to_dict(), "current": self.current.to_dict(),
                "autocorrelation": None if self.autocorrelation is None else self.autocorrelation.to_dict(),
                "confidence": self.confidence, "model": self.model, "notes": list(self.notes)}


# ------------------------------------------------------------------ helpers
def _image(a, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 2-D image, got shape {arr.shape}")
    return arr


def _read(a) -> bool:
    """True for an image of `kdic.io.images.read_image` (its samples in `.data`, its file in `.info.name`)."""
    return not isinstance(a, np.ndarray) and hasattr(a, "info") and hasattr(a, "data")


def _data(a):
    return a.data if _read(a) else a


def _static(a, name: str) -> tuple[np.ndarray, str]:
    """A static frame and its name: the file's name for an image read from a file, else `name`."""
    name = a.info.name if _read(a) else name
    return _image(_data(a), name), name


def _finite(arr: np.ndarray, used: np.ndarray, name: str, mask) -> None:
    """Refuse NaN or inf inside the pixels the noise model uses (a NaN there would give a NaN curve, a NaN sigma and
    an autocorrelation stated 'independent'); outside the mask they are ignored (AUD2 IMG-2, lead ruling 84 (a))."""
    bad = int(np.count_nonzero(~np.isfinite(arr[used])))
    if bad:
        where = "inside the mask" if mask is not None else "in the image"
        raise ValueError(f"{name} holds {bad} NaN or inf pixel(s) {where}; the noise model needs finite static frames "
                         "where it measures (give static frames without NaN there, or a mask that leaves them out)")


def _pair(i1, i2, mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    (a, na), (b, nb) = _static(i1, "i1"), _static(i2, "i2")
    m = _same((a, b), mask)
    _finite(a, m, na, mask)
    _finite(b, m, nb, mask)
    return a, b, m


def _same(images: Sequence[np.ndarray], mask) -> np.ndarray:
    shapes = {a.shape for a in images}
    if len(shapes) != 1:
        raise ValueError(f"the images differ in size: {sorted(shapes)}")
    if mask is None:
        return np.ones(images[0].shape, bool)
    m = np.asarray(mask, dtype=bool)
    if m.shape != images[0].shape:
        raise ValueError(f"mask shape {m.shape} differs from the image shape {images[0].shape}")
    if not m.any():
        raise ValueError("the mask selects no pixel")
    return m


def _line(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Count-weighted least-squares line through the bins (closed form, no BLAS)."""
    sw = w.sum()
    xm, ym = (w * x).sum() / sw, (w * y).sum() / sw
    sxx = (w * (x - xm) ** 2).sum()
    slope = float((w * (x - xm) * (y - ym)).sum() / sxx) if sxx > 0 else 0.0
    return slope, float(ym - slope * xm)


def _binned(level: np.ndarray, n_bins: int, statistic) -> tuple[tuple, tuple, tuple]:
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be an int >= 1, got {n_bins!r}")
    if level.size < 2 * n_bins:
        raise ValueError(f"{level.size} pixels are too few for {n_bins} bins (at least 2 per bin)")
    groups = np.array_split(np.argsort(level, kind="stable"), n_bins)
    merged: list[list] = []                    # [level, value, count]; bins of one mean level are pooled
    for g in groups:
        lev, val, cnt = float(level[g].mean()), float(statistic(g)), int(g.size)
        if merged and lev == merged[-1][0]:    # np.interp needs strictly increasing levels (plateaus, 8-bit data)
            last = merged[-1]
            last[1] = (last[1] * last[2] + val * cnt) / (last[2] + cnt)
            last[2] += cnt
        else:
            merged.append([lev, val, cnt])
    return tuple(m[0] for m in merged), tuple(m[1] for m in merged), tuple(m[2] for m in merged)


def _curve(lev, val, cnt, method: str, confidence: str = "normal") -> VarianceCurve:
    slope, intercept = _line(np.asarray(lev), np.asarray(val), np.asarray(cnt, dtype=np.float64))
    return VarianceCurve(lev, val, cnt, slope, intercept, method, confidence)


# ------------------------------------------------------------------ estimators
def pair_sigma(i1, i2, mask=None, ddof: int = 1) -> NoiseEstimate:
    """sigma_I = std(I1 - I2, ddof) / sqrt(2) over the mask (all pixels by default) (KR-081)."""
    a, b, m = _pair(i1, i2, mask)
    d = (a - b)[m]
    if d.size <= ddof:
        raise ValueError(f"{d.size} pixels are too few for ddof = {ddof}")
    return NoiseEstimate(float(np.std(d, ddof=ddof) / math.sqrt(2.0)), int(ddof), int(d.size),
                         "all" if mask is None else "mask", f"static pair: std(I1 - I2, ddof={ddof}) / sqrt(2)")


def pair_curve(i1, i2, mask=None, n_bins: int = N_BINS, ddof: int = 1) -> VarianceCurve:
    """Variance against grey level from a static pair: var(I1 - I2, ddof) / 2 per equal-count bin of the mean."""
    a, b, m = _pair(i1, i2, mask)
    d, level = (a - b)[m], (0.5 * (a + b))[m]
    lev, val, cnt = _binned(level, n_bins, lambda g: np.var(d[g], ddof=ddof) / 2.0)
    return _curve(lev, val, cnt, f"static pair: var(I1 - I2, ddof={ddof}) / 2 per bin of the pair mean, "
                                 f"{len(lev)} equal-count bins")


def series_curve(frames: Sequence, mask=None, n_bins: int = N_BINS) -> VarianceCurve:
    """Variance against grey level from N >= 2 static frames: the per-pixel temporal variance (ddof 1)."""
    n = 0
    mean = m2 = valid = None
    for k, f in enumerate(frames):             # Welford, one frame in memory at a time, frame order fixed
        x, name = _static(f, f"frame {k}")
        if valid is None:
            valid = _same((x,), mask)
            mean, m2 = np.zeros(x.shape), np.zeros(x.shape)
        elif x.shape != mean.shape:
            raise ValueError(f"frame {k} is {x.shape}, frame 0 is {mean.shape}")
        _finite(x, valid, name, mask)
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    if n < 2:
        raise ValueError(f"a static series needs at least 2 frames, got {n}")
    var, level = (m2 / (n - 1))[valid], mean[valid]
    lev, val, cnt = _binned(level, n_bins, lambda g: var[g].mean())
    return _curve(lev, val, cnt, f"static series of {n} frames: temporal variance (ddof=1) per bin of "
                                 f"the temporal mean, {len(lev)} equal-count bins")


def single_image_curve(image, mask=None, n_bins: int = SINGLE_IMAGE_BINS) -> VarianceCurve:
    """Fallback from one image (lower confidence): Laplacian-difference residual, MAD per bin of the local mean.
    Inside a run's `frame_cache.scope` the curve of an image is computed once (X6-PERF)."""
    img = _image(image, "image")
    return frame_cache.cached("single_image_curve", (img, None if mask is None else np.asarray(mask), n_bins),
                              lambda: _single_image_curve(img, mask, n_bins), keep=frame_cache.NOISE_CURVES)


def _single_image_curve(img: np.ndarray, mask, n_bins) -> VarianceCurve:
    m = _same((img,), mask)
    if min(img.shape) < 3:
        raise ValueError(f"the single-image estimator needs at least 3 x 3 pixels, got {img.shape}")
    r = ndimage.correlate(img, _LAPLACE, mode="mirror")
    local = ndimage.uniform_filter(img, size=3, mode="mirror")
    inner = np.zeros(img.shape, bool)
    inner[1:-1, 1:-1] = True
    sel = m & inner
    res, level = np.abs(r[sel]), local[sel]
    lev, val, cnt = _binned(level, n_bins, lambda g: (_MAD_TO_SIGMA * np.median(res[g])) ** 2)
    return _curve(lev, val, cnt, "single image: Laplacian-difference residual (Immerkaer 1996 mask) / 6, "
                                 f"(1.4826 median|r|)^2 per bin of the 3 x 3 local mean, {len(lev)} equal-count "
                                 "bins; texture leaks into the residual (upper bound)", confidence="lower")


def homoscedastic_curve(sigma: float) -> VarianceCurve:
    """A single sigma_I for every grey level (the last fallback, ARCH 6.4 item 1)."""
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be a finite number >= 0, got {sigma!r}")
    return VarianceCurve((), (), (), 0.0, float(sigma) ** 2, f"homoscedastic: sigma_I = {float(sigma)!r} GL")


def pair_autocorrelation(i1, i2, mask=None, max_lag: int = MAX_LAG) -> Autocorrelation:
    """rho(dx, dy) of the static-pair difference (mean removed) at lags up to max_lag px (KR-223 (a))."""
    if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError(f"max_lag must be an int >= 1, got {max_lag!r}")
    a, b, m = _pair(i1, i2, mask)
    h, w = a.shape
    if max_lag >= min(h, w):
        raise ValueError(f"max_lag {max_lag} needs an image larger than {a.shape}")
    d = a - b
    e = np.where(m, d - d[m].mean(), 0.0)
    lags, rho = [], []
    for dy in range(max_lag + 1):
        for dx in range(-max_lag, max_lag + 1):
            if dy == 0 and dx <= 0:
                continue
            x0, x1 = max(0, -dx), w - max(0, dx)
            p, q = e[:h - dy, x0:x1], e[dy:, x0 + dx:x1 + dx]
            both = m[:h - dy, x0:x1] & m[dy:, x0 + dx:x1 + dx]
            den = math.sqrt(float((p * p)[both].sum()) * float((q * q)[both].sum()))
            lags.append((dx, dy))
            rho.append(float((p * q)[both].sum()) / den if den > 0 else float("nan"))
    finite = [abs(r) for r in rho if math.isfinite(r)]
    max_abs = max(finite) if finite else float("nan")
    return Autocorrelation(tuple(lags), tuple(rho), max_abs, bool(max_abs > RHO_THRESHOLD), RHO_THRESHOLD,
                           int(m.sum()), f"normalised autocorrelation of I1 - I2 (mean removed) on the pixel "
                                         f"pairs inside the {'mask' if mask is not None else 'image'}, lags "
                                         f"up to {max_lag} px")


def _refuse_equal_static(frames: Sequence) -> None:
    """FR-009's duplicate rule on the static frames, compared as the float64 values the estimators take (one
    conversion in memory at a time); raises `kdic.io.images.EqualSamplesError` (a ValueError)."""
    from kdic.io.equal_samples import refuse_equal_samples  # noqa: PLC0415 (keeps the image readers out of import)
    refuse_equal_samples((np.asarray(_data(f), dtype=np.float64) for f in frames), context="the noise model's static images",
                         note=EQUAL_STATIC)


def _source_curve(static, image, mask, n_bins) -> VarianceCurve | None:
    if static is not None:
        frames = list(static)
        _refuse_equal_static(frames)
        if len(frames) == 2:
            return pair_curve(frames[0], frames[1], mask=mask, n_bins=n_bins)
        return series_curve(frames, mask=mask, n_bins=n_bins)
    if image is not None:
        return single_image_curve(image, mask=mask)
    return None


def build_noise_model(*, reference_static=None, current_static=None, reference_image=None, current_image=None,
                      sigma: float | None = None, mask=None, n_bins: int = N_BINS) -> NoiseModel:
    """The noise model with its fallbacks, per image: a static pair or series, else the single image (flagged),
    else one sigma_I. One image without a source of its own takes the other's curve (noted)."""
    ref = _source_curve(reference_static, reference_image, mask, n_bins)
    cur = _source_curve(current_static, current_image, mask, n_bins)
    notes = []
    if ref is None and cur is None:
        if sigma is None:
            raise ValueError("no noise source: give a static pair or series, an image, or sigma")
        ref = cur = homoscedastic_curve(sigma)
    elif ref is None or cur is None:
        missing = "reference" if ref is None else "current"
        notes.append(f"the {missing} image has no noise source of its own; it takes the other image's curve")
        ref = ref or cur
        cur = cur or ref
    static = reference_static if reference_static is not None else current_static
    ac = None
    if static is not None:
        frames = list(static)
        ac = pair_autocorrelation(frames[0], frames[1], mask=mask)
    else:
        notes.append("no static pair: the pixel-noise autocorrelation is not estimated (independent model)")
    return NoiseModel(ref, cur, ac, tuple(notes))


def sample_noise(levels, curve: VarianceCurve, seed: int) -> np.ndarray:
    """Zero-mean Gaussian noise with the curve's variance at each grey level, from a seeded PCG64 generator
    (the caller derives the seed with `kdic.seeds.derive`, ARCH 9.4 D10)."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    x = np.asarray(levels, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    return rng.standard_normal(x.shape) * np.sqrt(curve.variance_at(x))
