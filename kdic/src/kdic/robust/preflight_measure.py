"""What the images show before a robust run: clipped share, light gradient, speckle, contrast, coarse motion (TRAIN8
unit RQ8 (a); D-166, D-167).

Provenance: written by the RQ8 builder from the R8-DATA notes of 11 Nov 2026 (which numbers decided the 11 Nov
records: the clipped share, the light gradient as the 95th over the 5th percentile of block means, the speckle on a
locally normalised image, the local contrast as standard deviation over mean, the whole-image motion) and GPG2 5.2.7
(features per subset); numpy and scipy.ndimage only, no third-party code. T8-PAT (lane robust-q12) builds the pattern
report that sees through uneven light; `speckle` here is this unit's own small measure with the same idea (a locally
normalised image), and the integrator may point `preflight.measure` at T8-PAT's once both are merged.

Every measure is a plain number of the images inside the ROI; none changes an image, a setting or a result.
- clipped share: pixels at the grey full scale (or, on a camera RAW, superpixels with all four photosites near
  white: `ArwImage.clipped`); near-white share: superpixels with any photosite near white (`ArwImage.saturated`).
- light gradient: the 95th over the 5th percentile of the means of blocks a few speckle spacings wide.
- speckle: on the image divided by its local mean and spread (window w, grown until it holds several features), the
  features are the local maxima (bright features; minima for dark ones) where the local spread is not noise alone:
  their number per area gives the spacing 1 / sqrt(density), the feature phase's area per feature the size
  (equivalent diameter). Counting peaks, not connected parts, keeps touching features apart.
- contrast: the median of local standard deviation over local mean (R8-DATA's measure), and the global
  (p95 - p5) / (p95 + p5).
- random error (unit T9-NOISE, TRAIN9 G5): the single-image noise of the reference (`image.noise_model`'s own
  fallback estimator, which the engine also takes without static images) and, per odd subset size S, the median over
  sampled subsets of the predicted translation sigma, core.adaptive_subset's form sigma^2 = 2 v h / (h - c)^2 (h the
  smaller sum of squared gradients, c = NOISE_DIFF_GAIN x the subset's summed noise variance, v its mean), here on
  central differences. Only subsets wholly inside the ROI and free of clipped pixels count.
- motion: a coarse whole-image estimate. Both images are block-averaged by `factor`, divided by their local mean and
  spread, and the reference's ROI part is cross-correlated with the whole other image by FFT; the peak is the shift
  (resolution `factor` px), its height over the next peak the quality. The same on a 3 x 3 split of the ROI gives the
  stretch (the slope of the block shifts over the block centres), when at least two blocks per axis have a clear peak.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

COARSE_SIDE = 512          # the motion estimate works on images block-averaged to at most this many px a side
COARSE_WINDOW = 15         # local normalisation window of the coarse images (coarse px)
PEAK_QUALITY = 1.3         # a correlation peak this many times the next one is clear [prop]
HYSTERESIS = 0.3           # a feature is where the normalised image is this far from its local mean
PEAK_WINDOW = 5            # a feature is a local extremum of the smoothed, normalised image in this window (px)
VALID_SPREAD = 0.25        # a local spread below this share of the ROI's 90th percentile is noise alone
# D-167e's mark for unmarked values (95 % within 0.1 px) as the per-component sigma of a 2-D Gaussian error whose
# length has that 95th percentile: 0.1 / sqrt(-2 ln 0.05) = 0.0408 px (Rayleigh). Derived from the mark, not from a
# K-DIC result (D-22). The preflight's subset rule aims at it (unit T9-NOISE, TRAIN9 G5), and so does the adaptive
# rule the robust profile makes for every point (`robust.matching.adaptive_rule`; unit T9-NOISE-F2, lead ruling
# 294 (b) 1); it lives here because `preflight` imports `matching` [prop].
MARK_P95_PX = 0.1
NOISE_TARGET_PX = MARK_P95_PX / math.sqrt(-2.0 * math.log(0.05))
NOISE_DIFF_GAIN = 0.5      # Var((e[i+1] - e[i-1]) / 2) / Var(e) for white noise: the central difference's own gain
NOISE_CENTRES = 20         # the random error is predicted on at most NOISE_CENTRES x NOISE_CENTRES subsets [prop]
NOISE_METHOD = ("single-image noise of the reference (image.noise_model.single_image_curve on the sampled subsets); "
                "predicted translation sigma sqrt(2 v h) / (h - c), core.adaptive_subset's form, on central "
                "differences, median over the sampled subsets wholly inside the ROI without a clipped pixel")
NOISE_MODEL_METHOD = ("the run's chosen noise model (the first pair's correlated noise, unit T9-NOISE-F); predicted "
                      "translation sigma sqrt(2 v Q) / (h - c) per axis, Q the subset's sum of g (rho * g) with the "
                      "model's rho table, c from rho at 2 px, on central differences, the larger axis, median over "
                      "the sampled subsets wholly inside the ROI without a clipped pixel")


def load(item) -> tuple[np.ndarray, float | None, np.ndarray | None, np.ndarray | None]:
    """(grey float64 (H, W), full scale or None, near-white map or None, clipped map or None) of a path, a
    `LoadedImage` (an `ArwImage` carries the two maps) or a 2-D array."""
    if isinstance(item, (str, Path)):
        from kdic.core.fieldtypes import read_input  # noqa: PLC0415  (the engine's reader and its refusals)
        item = read_input(item)
    if hasattr(item, "data") and hasattr(item, "info"):
        return (np.asarray(item.data, dtype=np.float64), item.info.full_scale, getattr(item, "saturated", None),
                getattr(item, "clipped", None))
    arr = np.asarray(item)
    fs = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else None
    return arr.astype(np.float64), fs, None, None


def clip_mask(grey: np.ndarray, full_scale: float | None, clipped: np.ndarray | None) -> np.ndarray:
    """bool (H, W): the pixels whose grey no longer carries the pattern (at the full scale, or clipped on the RAW)."""
    out = np.zeros(grey.shape, dtype=bool) if clipped is None else np.asarray(clipped, dtype=bool).copy()
    if full_scale is not None:
        out |= grey >= full_scale
    return out


def _roi(roi: np.ndarray | None, shape) -> np.ndarray:
    return np.ones(shape, dtype=bool) if roi is None else np.asarray(roi, dtype=bool)


def _bbox(roi: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.flatnonzero(roi.any(axis=1)), np.flatnonzero(roi.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def normalised(grey: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(z, mean, spread): the image minus its local mean over its local standard deviation in a square window."""
    mean = ndimage.uniform_filter(grey, window, mode="nearest")
    var = ndimage.uniform_filter(grey * grey, window, mode="nearest") - mean * mean
    spread = np.sqrt(np.maximum(var, 0.0))
    floor = max(float(spread.max()) * 1e-9, 1e-300)
    return (grey - mean) / np.maximum(spread, floor), mean, spread


def speckle(grey: np.ndarray, roi: np.ndarray | None = None, clip: np.ndarray | None = None) -> dict:
    """The speckle of one image inside the ROI (module docstring): spacing_px (1 / sqrt(features per px^2)),
    features_per_100px2, feature_px (the equivalent diameter of a feature's mean area), dark_share (pixels below the
    local mean, where the pattern is not noise alone), phase ("bright" or "dark": which the features are, by the
    skewness of the normalised image), window_px. A region without a feature gives spacing_px None."""
    return _speckle(grey, roi, clip)[0]


def feature_map(grey: np.ndarray, roi: np.ndarray | None = None, clip: np.ndarray | None = None) -> np.ndarray:
    """bool (H, W): the features `speckle` counts (the peaks of the window its numbers come from), False outside
    the ROI and on clipped pixels; its sum is that count (unit T8-SPARSE: the features of each subset,
    `robust.subset_info`)."""
    return _speckle(grey, roi, clip)[1]


def _speckle(grey, roi, clip) -> tuple[dict, np.ndarray]:
    """(`speckle`'s numbers, `feature_map`'s map) of one pass."""
    roi = _roi(roi, grey.shape)
    r0, r1, c0, c1 = _bbox(roi)
    g = ndimage.gaussian_filter(grey[r0:r1, c0:c1], 1.0, mode="nearest")
    inside = roi[r0:r1, c0:c1] & (True if clip is None else ~np.asarray(clip, dtype=bool)[r0:r1, c0:c1])
    area = int(np.count_nonzero(inside))
    most = max(3, (min(r1 - r0, c1 - c0) // 2) * 2 - 1)
    window = min(31, most)
    out = {"feature_px": None, "spacing_px": None, "features_per_100px2": 0.0, "phase": None, "dark_share": None,
           "window_px": int(window)}
    found = np.zeros(grey.shape, dtype=bool)
    for _ in range(4):
        z, _, spread = normalised(g, window)
        valid = inside & (spread >= VALID_SPREAD * (np.percentile(spread[inside], 90) if area else 0.0))
        n_valid = int(np.count_nonzero(valid))
        if n_valid == 0:
            break
        sign = 1.0 if float(np.mean(z[valid] ** 3)) >= 0.0 else -1.0
        zs = sign * z
        peaks = (zs == ndimage.maximum_filter(zs, size=PEAK_WINDOW, mode="nearest")) & (zs > HYSTERESIS) & valid
        n = int(np.count_nonzero(peaks))
        out.update(phase="bright" if sign > 0 else "dark", window_px=int(window),
                   dark_share=float(np.count_nonzero((z < 0) & valid) / n_valid))
        if n == 0:
            break
        spacing = math.sqrt(area / n)
        covered = float(np.count_nonzero((zs > 0) & valid))
        out.update(feature_px=float(2.0 * math.sqrt(covered / n / math.pi)), spacing_px=float(spacing),
                   features_per_100px2=float(n / area * 1e4))
        found[:] = False
        found[r0:r1, c0:c1] = peaks                  # the peaks the numbers come from (T8-SPARSE)
        wanted = min(most, int(math.ceil(4.0 * spacing)) | 1)
        if wanted <= window:                    # the window already holds several features across
            break
        window = wanted
    return out, found


def contrast(grey: np.ndarray, roi: np.ndarray | None = None, clip: np.ndarray | None = None, window: int = 31) -> dict:
    """local: the median over the ROI of local standard deviation over local mean; global: (p95 - p5) / (p95 + p5)."""
    roi = _roi(roi, grey.shape)
    inside = roi & (True if clip is None else ~np.asarray(clip, dtype=bool))
    if not inside.any():
        return {"local": None, "global": None}
    _, mean, spread = normalised(grey, window)
    ok = inside & (mean > 0)
    lo, hi = np.percentile(grey[inside], [5, 95])
    return {"local": float(np.median(spread[ok] / mean[ok])) if ok.any() else None,
            "global": float((hi - lo) / (hi + lo)) if hi + lo > 0 else None}


def light_gradient(grey: np.ndarray, roi: np.ndarray | None = None, clip: np.ndarray | None = None,
                   block: int = 64) -> float | None:
    """The 95th over the 5th percentile of the block means inside the ROI (blocks at least half inside it, clipped
    pixels left out); None with fewer than four such blocks or a darkest block at zero."""
    roi = _roi(roi, grey.shape)
    inside = roi & (True if clip is None else ~np.asarray(clip, dtype=bool))
    r0, r1, c0, c1 = _bbox(roi)
    means = []
    for r in range(r0, r1, block):
        for c in range(c0, c1, block):
            part = inside[r:min(r + block, r1), c:min(c + block, c1)]
            if np.count_nonzero(part) >= 0.5 * block * block:
                means.append(float(grey[r:min(r + block, r1), c:min(c + block, c1)][part].mean()))
    if len(means) < 4:
        return None
    lo, hi = np.percentile(means, [5, 95])
    return float(hi / lo) if lo > 0 else None


# ------------------------------------------------------------------ random error (T9-NOISE)
def _patches(grey: np.ndarray, keep: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """(grey, keep) of the (n, 2 half + 1, 2 half + 1) patches centred on an even grid of at most NOISE_CENTRES^2
    points of the image (both 2-D arrays of one shape, at least 2 half + 1 px a side)."""
    h, w = grey.shape
    rows = np.unique(np.linspace(half, h - 1 - half, NOISE_CENTRES).astype(int))
    cols = np.unique(np.linspace(half, w - 1 - half, NOISE_CENTRES).astype(int))
    off = np.arange(-half, half + 1)
    rr = (rows[:, None, None, None] + off[None, None, :, None]).repeat(cols.size, axis=1)
    cc = (cols[None, :, None, None] + off[None, None, None, :]).repeat(rows.size, axis=0)
    rr = np.broadcast_to(rr, (rows.size, cols.size, off.size, off.size)).reshape(-1, off.size, off.size)
    cc = np.broadcast_to(cc, (rows.size, cols.size, off.size, off.size)).reshape(-1, off.size, off.size)
    return grey[rr, cc], keep[rr, cc]


def _box(table: np.ndarray, centre: int, half: int) -> np.ndarray:
    """(n,) sums of the (2 half + 1)^2 box at the centre of each patch from its zero-padded integral `table`."""
    a, b = centre - half, centre + half + 1
    return table[:, b, b] - table[:, a, b] - table[:, b, a] + table[:, a, a]


def _integral(a: np.ndarray) -> np.ndarray:
    out = np.zeros((a.shape[0], a.shape[1] + 1, a.shape[2] + 1))
    out[:, 1:, 1:] = a.cumsum(axis=1).cumsum(axis=2)
    return out


def rho_kernel(autocorrelation) -> np.ndarray:
    """(2 L + 1, 2 L + 1) rho(dx, dy) at [L + dy, L + dx] of a noise model's autocorrelation table (lags up to L px,
    `image.noise_model.Autocorrelation`), on both half planes, 1 at the centre, 0 for a lag whose rho is not finite;
    [[1.0]] (white) for None (unit T9-NOISE-F)."""
    if autocorrelation is None:
        return np.ones((1, 1))
    lag = max(max(abs(dx), abs(dy)) for dx, dy in autocorrelation.lags)
    k = np.zeros((2 * lag + 1, 2 * lag + 1))
    k[lag, lag] = 1.0
    for (dx, dy), r in zip(autocorrelation.lags, autocorrelation.rho):
        if math.isfinite(r):
            k[lag + dy, lag + dx] = k[lag - dy, lag - dx] = float(r)
    return k


def random_error(grey: np.ndarray, roi: np.ndarray | None, clip: np.ndarray | None, target: float,
                 floor: int = 31, top: int = 121, noise=None) -> dict:
    """The noise and the predicted random error by subset size (module docstring): sigma_i_gl (the root mean single-
    image variance over the sampled kept pixels, GL), by_size ([[S, median predicted sigma px or None], ...] for odd
    S from `floor` up, until the first at or below `target` or the largest that fits), size (that first S, else the
    largest S with a prediction), reached (whether `size` meets `target`), target_px, method. sigma_i_gl None and an
    empty by_size when the region is too small or has no texture to measure. noise: a noise model
    (`image.noise_model.NoiseModel`) read instead of the single-image estimate, its pixel correlation allowed for
    (`_correlated_sizes`; unit T9-NOISE-F, lead ruling 284 (b)); None: the single-image estimate, as before."""
    from kdic.image import noise_model  # noqa: PLC0415  (the engine's own single-image estimator)
    roi = _roi(roi, grey.shape)
    r0, r1, c0, c1 = _bbox(roi)
    g = np.asarray(grey, dtype=np.float64)[r0:r1, c0:c1]
    keep = roi[r0:r1, c0:c1] & (True if clip is None else ~np.asarray(clip, dtype=bool)[r0:r1, c0:c1])
    out = {"sigma_i_gl": None, "by_size": [], "size": None, "reached": False, "target_px": float(target),
           "method": NOISE_METHOD if noise is None else NOISE_MODEL_METHOD}
    half = min(top // 2 + 1, (min(g.shape) - 1) // 2)
    if half < floor // 2 + 1:
        return out
    pg, pk = _patches(g, keep, half)
    seam = np.zeros(pk.shape, dtype=bool)
    seam[:, 1:-1, :] = True                        # rows next to another patch in the stacked image leave the estimate
    stacked, used = pg.reshape(-1, pg.shape[2]), (pk & seam).reshape(-1, pk.shape[2])
    if np.count_nonzero(used) < 2 * noise_model.SINGLE_IMAGE_BINS:
        return out
    var = noise_model.single_image_curve(stacked, used).variance_at(pg) if noise is None else 0.5 * (
        noise.reference.variance_at(pg) + noise.current.variance_at(pg))
    out["sigma_i_gl"] = float(math.sqrt(float(np.mean(var[pk]))))
    fy, fx = np.gradient(pg, axis=(1, 2))
    w = pk.astype(np.float64)
    if noise is not None:
        return _correlated_sizes(out, fx * w, fy * w, var * w, w, rho_kernel(noise.autocorrelation), half, floor)
    sxx, syy, sv, n = (_integral(a) for a in (fx * fx * w, fy * fy * w, var * w, w))
    for size in range(floor | 1, 2 * half, 2):     # the box stays off the patch's one-sided gradient ring
        s = size // 2
        full = _box(n, half, s) >= size * size - 0.5
        if not full.any():
            break
        raw = np.minimum(_box(sxx, half, s), _box(syy, half, s))[full]
        noise = _box(sv, half, s)[full]
        net = raw - NOISE_DIFF_GAIN * noise
        with np.errstate(divide="ignore", invalid="ignore"):
            pred = np.where(net > 0.0, np.sqrt(2.0 * (noise / (size * size)) * raw) / net, np.inf)
        med = float(np.median(pred))
        out["by_size"].append([int(size), med if math.isfinite(med) else None])
        if math.isfinite(med):
            out["size"] = int(size)
            if med <= target:
                out["reached"] = True
                break
    return out


def _correlated_sizes(out: dict, gx: np.ndarray, gy: np.ndarray, sv: np.ndarray, w: np.ndarray, k: np.ndarray,
                      half: int, floor: int) -> dict:
    """`random_error`'s by_size under a correlated noise (unit T9-NOISE-F): per axis a, sigma_a^2 = 2 v Q_a /
    (h_a - c_a)^2, h_a the sum of g_a^2 over the subset, Q_a the sum of g_a (k * g_a) (k the noise's rho table, so
    Q_a = h_a for white noise), c_a = (1 - rho(2 px along a)) / 2 times the summed noise variance (the central
    difference's own gain, NOISE_DIFF_GAIN for white noise), v the mean noise variance; the larger of the two axes'.
    gx, gy, sv, w: the patches' gradients, noise variance and kept mask, zero off the kept pixels."""
    c = k.shape[0] // 2
    rho2 = (k[c, c + 2] if c >= 2 else 0.0, k[c + 2, c] if c >= 2 else 0.0)        # rho(2, 0), rho(0, 2)
    kern = k[None, :, :]
    terms = [(_integral(g * g), _integral(g * ndimage.convolve(g, kern, mode="constant")), (1.0 - r) / 2.0)
             for g, r in ((gx, rho2[0]), (gy, rho2[1]))]
    noise_t, n = _integral(sv), _integral(w)
    for size in range(floor | 1, 2 * half, 2):
        s = size // 2
        full = _box(n, half, s) >= size * size - 0.5
        if not full.any():
            break
        noise = _box(noise_t, half, s)[full]
        preds = []
        for hh, qq, gain in terms:
            h, q = _box(hh, half, s)[full], _box(qq, half, s)[full]
            net = h - gain * noise
            with np.errstate(divide="ignore", invalid="ignore"):
                preds.append(np.where((net > 0.0) & (q > 0.0), np.sqrt(2.0 * (noise / (size * size)) * q) / net,
                                      np.inf))
        med = float(np.median(np.maximum(*preds)))
        out["by_size"].append([int(size), med if math.isfinite(med) else None])
        if math.isfinite(med):
            out["size"] = int(size)
            if med <= out["target_px"]:
                out["reached"] = True
                break
    return out


# ------------------------------------------------------------------ coarse motion
def coarse_factor(shape) -> int:
    return max(1, int(math.ceil(max(shape) / COARSE_SIDE)))


def _block_mean(a: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return np.asarray(a, dtype=np.float64)
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return np.asarray(a[:h, :w], dtype=np.float64).reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def coarse(grey: np.ndarray, clip: np.ndarray | None, factor: int) -> np.ndarray:
    """The block-averaged image divided by its local mean and spread, limited to +-3, zero where clipped."""
    z = np.clip(normalised(_block_mean(grey, factor), COARSE_WINDOW)[0], -3.0, 3.0)
    if clip is not None:
        z[_block_mean(np.asarray(clip, dtype=np.float64), factor) > 0.25] = 0.0
    return z


def _correlate(template: np.ndarray, image: np.ndarray, guard: int = 2, centre=None,
               reach=None) -> tuple[int, int, float]:
    """(dy, dx, quality): the shift of `template`'s content inside `image` (both (h, w), the template zero outside
    its part) at the highest cross-correlation, searched within `reach` of `centre` when given; quality: the peak
    over the highest value more than `guard` px away from it, the peak's own lobe (0 when the peak is not positive)."""
    h, w = image.shape
    size = (sfft.next_fast_len(2 * h, real=True), sfft.next_fast_len(2 * w, real=True))
    corr = sfft.irfft2(np.conj(sfft.rfft2(template, size)) * sfft.rfft2(image, size), size)
    dy = np.fft.fftfreq(size[0], 1.0 / size[0])[:, None]
    dx = np.fft.fftfreq(size[1], 1.0 / size[1])[None, :]
    allowed = (np.abs(dy) < h) & (np.abs(dx) < w)
    if centre is not None:
        allowed &= (np.abs(dy - centre[0]) <= reach) & (np.abs(dx - centre[1]) <= reach)
    corr = np.where(allowed, corr, -np.inf)
    i, j = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(corr[i, j])
    if not math.isfinite(peak) or peak <= 0.0:
        return 0, 0, 0.0
    away = (np.abs(dy - dy[i, 0]) > guard) | (np.abs(dx - dx[0, j]) > guard)
    rest = corr[away & allowed]
    second = float(rest.max()) if rest.size else 0.0
    return int(dy[i, 0]), int(dx[0, j]), (peak / second if second > 0 else float("inf"))


def shift(za: np.ndarray, zb: np.ndarray, roi_c: np.ndarray, factor: int, guard: int = 2) -> dict:
    """The coarse shift of the ROI's content from image a to image b (their `coarse` images; roi_c: the ROI block-
    averaged the same way, bool) in full-resolution px, with its quality and the stretch from a 3 x 3 split. guard:
    the half-width of a correlation peak's own lobe in coarse px (about one feature)."""
    dy, dx, quality = _correlate(za * roi_c, zb, guard)
    out = {"dx": float(dx * factor), "dy": float(dy * factor), "quality": float(min(quality, 1e6)), "stretch": None}
    if quality < PEAK_QUALITY:
        return out
    r0, r1, c0, c1 = _bbox(roi_c)
    reach = max(3.0, 0.35 * max(r1 - r0, c1 - c0))
    cells = []
    for i in range(3):
        for j in range(3):
            part = np.zeros_like(roi_c)
            ra, rb = r0 + (r1 - r0) * i // 3, r0 + (r1 - r0) * (i + 1) // 3
            ca, cb = c0 + (c1 - c0) * j // 3, c0 + (c1 - c0) * (j + 1) // 3
            part[ra:rb, ca:cb] = roi_c[ra:rb, ca:cb]
            if np.count_nonzero(part) < 0.3 * (rb - ra) * (cb - ca) or np.count_nonzero(part) < 64:
                continue
            by, bx, q = _correlate(za * part, zb, guard, centre=(dy, dx), reach=reach)
            if q >= PEAK_QUALITY:
                cells.append((0.5 * (ra + rb), 0.5 * (ca + cb), by, bx))
    slopes = []
    for centre, moved in ((1, 3), (0, 2)):                       # du/dx from the columns, dv/dy from the rows
        pos = np.array([c[centre] for c in cells], dtype=np.float64)
        val = np.array([c[moved] for c in cells], dtype=np.float64)
        if np.unique(pos).size >= 2:
            slopes.append(abs(float(np.polyfit(pos, val, 1)[0])))
    if len(slopes) == 2:
        out["stretch"] = float(max(slopes))
    return out
