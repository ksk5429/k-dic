"""Whether the light changed inside subsets between the reference and one photo: the per-pair light check of the
robust profile (TRAIN9 unit T9-SHADOW; D-166b "robust to ... light conditions", D-173 "moving shadows ... the first
work after the landing", D-178b).

Provenance: written by the T9-SHADOW builder from its diagnosis on K-DIC's own moving-shadow fixture
(kdic/tests/_t9_shadow_support.py, a dark band with soft edges crossing the specimen)
and the zero-normalised criterion's own model (one gain and one offset per subset,
`kdic.image.match_prefilter`'s docstring); numpy and scipy.ndimage only, no third-party code.

Why. The preflight decides the high-pass match prefilter once, from the light of the reference alone
(`robust.matching.choose`), so a shadow that arrives in a later photo never turns it on. In that photo the light
changes inside the subsets on the shadow's edges, differently from the reference; the zero-normalised criterion
removes one gain and one offset per subset, not a light that changes across it, so the residual exceeds what the noise
explains and those points are refused (REJECTED_NOISE). On the fixture at the gate's subset 31 px and step 11 px the
medium band (depth 0.7) kept 6 % of its edge points; the band's interior and the rest of the region kept their values.

The measure. Both images (as read: clipped and non-finite pixels and pixels outside the ROI take no part) are
averaged over a window of one subset, and the photo's local mean is divided by the reference's: the light ratio R.
Light that multiplies the whole image, or changes slowly, gives an R that is flat across a subset; a shadow's edge
gives an R that changes across one. The change is |R(p + h) - R(p - h)| / R(p) with h half a subset, along x and y,
on a lattice a quarter of a subset apart; the largest over the region is `largest_change`, and the photo counts as
changed when it reaches `SPAN_SHARE`. Speckle texture moves with the specimen, so the two windows must hold the same
speckle (the last paragraph). A "changed" photo lets the ladder re-solve that photo's lost points with the prefilter
(`robust.matching.for_ladder`); the run's own values are not solved again, and the marks and the stated uncertainty of
a kept value near a re-solved one may move (`robust.marks`' neighbour rules). The measure never raises: images it
cannot compare (other shapes, nothing valid) give a record with no numbers and `changed` False.

The light over one subset (TRAIN9 unit T9-SHADOW-F, lead ruling 294 (b) 2). A photo whose light changed also keeps
the two images' window means at the ladder's own scale (sigma S / 6, `highpass_sigma`: what the ladder's high-pass
takes out), as float32 and only for that photo's ladder (`LightChange.means`; two (H, W) arrays, the cost of four more
Gaussian filters of a third of the check's reach, on changed photos only; never written to a record). `light_over`
reads from them the light ratio at the pixels of ONE point's own subset, the photo's mean taken where that point's own
displacement carries each pixel, so the ratio follows the point and not the photo's median motion. `LightChange.images`
holds the two grey images as the check read them (no copy), for T9-OCCL's detection on that photo
(`robust.light_floor.covered`: the ladder's own pair of a changed photo is high-passed, and the detection reads grey
levels).

The specimen's own motion (TRAIN9 fix unit T9-SHADOW-G; the second review T9-SHADOW-P1R2, HIGH 1, verified by
HV-SHADOW). The two window means compare light only where they hold the same speckle. Told ONE motion for the whole
photo (`shift`, at first the median of the kept values), the measure read every part of a strained or turned specimen
that lay a few pixels from that median as a light change (about 0.016 per px of misalignment at a 31 px subset, the
slope of the pattern's own window mean), and the photo's ladder then solved on high-passed images. So the measure is
told the kept points and their displacements (`motion`) and reads every part of the photo at its own motion: each
node of the check's lattice takes the displacement of the kept point nearest to it, to the whole pixel (as
`light_over` reads one point), each pixel of the region belongs to the lattice node nearest to it, and the photo is
read where that node's motion carries the pixel (`_carried`). What is left between the two windows is the rounding
(half a pixel) and the strain over the distance to the nearest kept point; no number was added, and `SPAN_SHARE`
stands. A photo with no kept value has no known motion: it is not measured (`NO_MOTION`), since light cannot be told
from motion there. The maps kept for T9-SHADOW-F (`means`, `images`) are still made from the one median shift, so
`light_over` reads them as before.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from kdic.robust import preflight_measure as pm

SPAN_SHARE = 0.10              # the light ratio changes by this share across one subset: the photo changed [prop]
LADDER_SIGMA_FRACTION = 6      # the ladder's high-pass sigma is the subset size over this [prop]
MIN_WEIGHT = 0.9               # a window mean needs at least this share of valid pixels [prop]
NO_MOTION = ("no point of this photo kept a value before the ladder, so the specimen's motion is not known and a "
             "change of the light cannot be told from motion")


@dataclass(frozen=True)
class LightChange:
    """The light of one photo against the reference: `largest_change` (the largest relative change of the light
    ratio across one subset, None when not measured), the ratio's 5th and 95th percentiles over the region, the
    position (x, y) px of the largest change, the subset size it was measured at, and whether it reaches
    `threshold` (`changed`). `means` (a changed photo only; no part of the record): (m0, m1, dx, dy), the window means
    of the reference and of the photo at sigma `highpass_sigma(size)`, the photo's moved back by the whole pixels
    (dx, dy) of the measure's `shift`, for `light_over`; `images` (with `means`): the grey images (reference, photo)
    as read. `reason` (no part of the record, whose keys the robust.json contract fixes): why a photo was not
    measured, in plain words; None for a measured photo."""

    largest_change: float | None
    ratio_low: float | None
    ratio_high: float | None
    at: tuple[float, float] | None
    size: int
    threshold: float
    changed: bool
    means: tuple | None = field(default=None, repr=False, compare=False)
    images: tuple | None = field(default=None, repr=False, compare=False)
    reason: str | None = field(default=None, compare=False)

    def to_dict(self) -> dict:
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("means", "images", "reason")}
        out["at"] = None if self.at is None else [float(self.at[0]), float(self.at[1])]
        return out


def _none(size: int, threshold: float, reason: str) -> LightChange:
    return LightChange(None, None, None, None, int(size), float(threshold), False, reason=reason)


def _window_means(greys, valid: np.ndarray, size: int, sigma: float | None = None) -> list[np.ndarray]:
    """The Gaussian-weighted mean (sigma half a subset, or `sigma` px) of the valid pixels of each image of `greys`;
    NaN where the valid pixels hold under MIN_WEIGHT of the weight. A smooth weight lets speckle that moves into the
    window enter with little weight. The images share the one mask, so its weight is filtered once (T9-SHADOW-G:
    the same numbers as one filter per image, a quarter of the check's time less)."""
    sigma = size / 2.0 if sigma is None else float(sigma)
    weight = ndimage.gaussian_filter(valid.astype(np.float64), sigma, mode="mirror", truncate=3.0)
    out = []
    for grey in greys:
        total = ndimage.gaussian_filter(np.where(valid, grey, 0.0), sigma, mode="mirror", truncate=3.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(weight >= MIN_WEIGHT, total / weight, np.nan))
    return out


def _valid(grey: np.ndarray, full_scale, clipped) -> np.ndarray:
    return np.isfinite(grey) & ~pm.clip_mask(np.nan_to_num(grey, nan=-np.inf), full_scale, clipped)


def _shifted(a: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """b(p) = a(p + (dx, dy)), `fill` where p + (dx, dy) lies outside the image."""
    out = np.full(a.shape, fill, dtype=a.dtype)
    h, w = a.shape
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    if abs(dx) < w and abs(dy) < h:
        out[yd, xd] = a[ys, xs]
    return out


def _kept(motion):
    """(x, y, u, v), float64 (n,) each: the kept points of `motion` whose four numbers are finite; None without one."""
    x, y, u, v = (np.asarray(a, dtype=np.float64).ravel() for a in motion)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(u) & np.isfinite(v)
    return (x[ok], y[ok], u[ok], v[ok]) if ok.any() else None


def _carried(arrays, fills, kept, ys: np.ndarray, xs: np.ndarray, stride: int) -> list[np.ndarray]:
    """b(p) = a(p + d(p)) for each array `a` of the photo (its grey, its clipped map): the photo read onto the
    reference's pixels, each pixel p where the motion d of its own part of the specimen carries it; d is the
    displacement, to the whole pixel, of the kept point (`_kept`) nearest to the lattice node (ys, xs; `stride` px
    apart) nearest to p. The array's fill (`fills`) outside the lattice's cells (no pixel of the region lies there)
    and where p + d(p) lies outside the image."""
    h, w = arrays[0].shape
    near = cKDTree(np.c_[kept[0], kept[1]]).query(np.c_[np.tile(xs, ys.size), np.repeat(ys, xs.size)])[1]
    dy, dx = (np.clip(np.rint(d), -n, n).astype(np.int32)[near].reshape(ys.size, xs.size)   # beyond n: off the image
              for d, n in ((kept[3], h), (kept[2], w)))
    rows = np.arange(ys[0], min(h, ys[-1] + stride), dtype=np.int32)
    cols = np.arange(xs[0], min(w, xs[-1] + stride), dtype=np.int32)
    node = np.ix_(np.minimum((rows - ys[0] + stride // 2) // stride, ys.size - 1),
                  np.minimum((cols - xs[0] + stride // 2) // stride, xs.size - 1))
    sy, sx = dy[node] + rows[:, None], dx[node] + cols[None, :]
    inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    source = np.where(inside, sy.astype(np.intp) * w + sx, 0)
    out = []
    for a, fill in zip(arrays, fills):
        out.append(np.full(a.shape, fill, dtype=a.dtype))
        out[-1][rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = np.where(inside, a.ravel()[source], fill)
    return out


def _largest(ratio: np.ndarray, region: np.ndarray, ys: np.ndarray, xs: np.ndarray, h: int):
    """(largest change, its (x, y), the ratio's 5th and 95th percentiles) over the lattice nodes (ys, xs) of the
    region: the change is |R(p + h) - R(p - h)| / R(p) along x and y; None when no node could be measured."""
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    centre = ratio[yy, xx]
    best, at = -1.0, None
    for dy, dx in ((0, h), (h, 0)):
        lo_y, hi_y, lo_x, hi_x = yy - dy, yy + dy, xx - dx, xx + dx
        inside = (lo_y >= 0) & (hi_y < ratio.shape[0]) & (lo_x >= 0) & (hi_x < ratio.shape[1])
        a = np.full(yy.shape, np.nan)
        b = np.full(yy.shape, np.nan)
        a[inside] = ratio[lo_y[inside], lo_x[inside]]
        b[inside] = ratio[hi_y[inside], hi_x[inside]]
        with np.errstate(invalid="ignore", divide="ignore"):
            change = np.abs(b - a) / centre
        change[~region[yy, xx] | ~np.isfinite(change) | ~(centre > 0.0)] = np.nan
        if np.isfinite(change).any():
            k = int(np.nanargmax(change))
            if change.flat[k] > best:
                best, at = float(change.flat[k]), (float(xx.flat[k]), float(yy.flat[k]))
    seen = centre[region[yy, xx] & np.isfinite(centre)]
    if at is None or seen.size == 0 or not math.isfinite(best):
        return None
    low, high = (float(v) for v in np.percentile(seen, [5.0, 95.0]))
    return best, at, low, high


def measure(reference, current, roi=None, size: int = 31, full_scale: float | None = None,
            threshold: float | None = None, shift=None, motion=None) -> LightChange:
    """The light change of `current` against `reference` (module docstring). The images are paths, `LoadedImage`s
    or 2-D arrays (`preflight_measure.load`); roi: bool (H, W) or None (the whole image); size: the run's subset in
    px; full_scale: the grey full scale of float images (clipped pixels take no part); threshold: None for
    `SPAN_SHARE`; motion: (xs, ys, u, v), the reference positions (px) of the points that kept a value and their
    displacements (px) from the reference to the photo, so that every part of the photo is read at its own motion
    and the two windows hold the same speckle (T9-SHADOW-G); a `motion` with no finite value is not measured
    (`NO_MOTION`); shift: (dx, dy) px, one motion for the whole photo (a rigid step; with `motion`, None for the
    median of its displacements, which only the maps kept for `light_over` use); neither: no motion. `at` is in the
    reference's px. A record with no numbers says why in `reason`."""
    threshold = SPAN_SHARE if threshold is None else threshold
    try:
        return _measure(reference, current, roi, int(size), full_scale, float(threshold), shift, motion)
    except (ValueError, TypeError, MemoryError, OSError) as exc:
        return _none(size, threshold, f"the two images could not be compared ({type(exc).__name__})")


def _measure(reference, current, roi, size: int, full_scale, threshold: float, shift, motion) -> LightChange:
    g0, fs0, _, clip0 = pm.load(reference)
    g1, fs1, _, clip1 = pm.load(current)
    if g0.ndim != 2 or g0.shape != g1.shape or size < 3:
        return _none(size, threshold, "the two images have different shapes, or the subset is under 3 px")
    region = np.ones(g0.shape, dtype=bool) if roi is None else np.asarray(roi, dtype=bool)
    if region.shape != g0.shape:
        return _none(size, threshold, "the region has another shape than the images")
    kept = None if motion is None else _kept(motion)
    if motion is not None and kept is None:
        return _none(size, threshold, NO_MOTION)
    if kept is not None and shift is None:
        shift = (float(np.median(kept[2])), float(np.median(kept[3])))
    fs0, fs1 = (full_scale if full_scale is not None else fs for fs in (fs0, fs1))
    told = shift is not None and all(math.isfinite(float(s)) for s in shift)
    moved, read, rigid = (0, 0), g1, (g1, clip1)
    if told or kept is not None:
        clip1 = pm.clip_mask(g1, fs1, clip1)
    if told:
        dx, dy = moved = tuple(int(round(float(s))) for s in shift)
        rigid = _shifted(g1, dx, dy, np.nan), _shifted(clip1, dx, dy, True)
    seen0 = region & _valid(g0, fs0, clip0)
    if not seen0.any():
        return _none(size, threshold, "no pixel of the region is valid in both images")
    h, stride = max(1, size // 2), max(1, size // 4)
    rows, cols = np.flatnonzero(region.any(axis=1)), np.flatnonzero(region.any(axis=0))
    ys = np.arange(rows[0], rows[-1] + 1, stride)
    xs = np.arange(cols[0], cols[-1] + 1, stride)
    g1, clip1 = rigid if kept is None else _carried((g1, clip1), (np.nan, True), kept, ys, xs, stride)
    valid = seen0 & _valid(g1, fs1, clip1)
    if not valid.any():
        return _none(size, threshold, "no pixel of the region is valid in both images")
    m0, m1 = _window_means((g0, g1), valid, size)
    with np.errstate(invalid="ignore", divide="ignore"):
        found = _largest(np.where(m0 > 0.0, m1 / m0, np.nan), region, ys, xs, h)
    if found is None:
        return _none(size, threshold, "the region is too narrow for the window of one subset")
    best, at, low, high = found
    means = images = None
    if best >= threshold:                   # T9-SHADOW-F: the light at the ladder's scale, for this photo's ladder
        if kept is not None:                # its maps stay those of the one median shift (`light_over` reads them)
            g1, valid = rigid[0], seen0 & _valid(rigid[0], fs1, rigid[1])
        means = (*(m.astype(np.float32) for m in _window_means((g0, g1), valid, size, highpass_sigma(size))), *moved)
        images = (g0, read)
    return LightChange(best, low, high, at, size, threshold, best >= threshold, means, images)


def light_over(change: LightChange, x: int, y: int, ox, oy, u: float, v: float) -> np.ndarray:
    """The measured light ratio L (N,) of a changed photo at the pixels (x + ox, y + oy) of one point's own subset
    (reference px; ox, oy the subset's integer offsets), the point displaced by (u, v) px in the photo: the photo's
    window mean where the point's own displacement, to the whole pixel, carries each pixel, over the reference's
    window mean at the pixel. NaN where a mean was not measured (off the image or the region, clipped) and for a
    record without `means`."""
    ox, oy = np.asarray(ox, dtype=np.int64), np.asarray(oy, dtype=np.int64)
    out = np.full(ox.shape, np.nan)
    if change is None or change.means is None or not (math.isfinite(u) and math.isfinite(v)):
        return out
    m0, m1, dx, dy = change.means
    h, w = m0.shape
    px, py = int(x) + ox, int(y) + oy
    qx, qy = px + int(round(u)) - dx, py + int(round(v)) - dy       # m1 is the photo moved back by (dx, dy)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h) & (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
    a, b = m0[py[ok], px[ok]].astype(np.float64), m1[qy[ok], qx[ok]].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[ok] = np.where(a > 0.0, b / a, np.nan)
    return out


def highpass_sigma(size: int) -> float:
    """The sigma (px) of the ladder's high-pass match prefilter for the subset `size`: size / LADDER_SIGMA_FRACTION,
    a blur short enough to follow a shadow's soft edge inside one subset."""
    return float(size) / LADDER_SIGMA_FRACTION


def sentence(change: LightChange, prefilter: str) -> str:
    """The plain sentence of a photo whose lost points the ladder solved again with `prefilter` (its description)."""
    x, y = change.at if change.at is not None else (float("nan"), float("nan"))
    return (f"the light changed inside subsets in this photo against the reference (by up to "
            f"{100.0 * (change.largest_change or 0.0):.0f} % across one subset, near x {x:.0f}, y {y:.0f} px: a "
            f"shadow or a moving lamp); the ladder solved its lost points again with {prefilter}, and the points the "
            "run kept stand as solved")
