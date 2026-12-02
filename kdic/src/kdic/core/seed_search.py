"""FFT-ZNCC full-image search with trial rotations, the uniqueness ratio and the candidate order of seeding (plan S7
track A; KR-042, KR-043, KR-216; ARCH 6 row 12; S7_LAB_TRACKS 2).

Provenance: written by the S7 track A builder from S7_LAB_TRACKS.md 2 and ARCH 6 row 12, 6.1 (specification level).
The FFT form of normalised cross-correlation (a correlation through the FFT for the numerator, running sums for the
window statistics) follows J. P. Lewis, "Fast normalized cross-correlation", Vision Interface 1995. No third-party
code.

- `SearchImage` holds the current image prepared once per pair: its real FFT (`scipy.fft`, workers=1, so no thread
  count enters a value) and the window sums of the grey levels (integral images, centred on the image mean).
- `zncc_map(template)` is the ZNCC of the zero-mean template against every window that lies inside the current image;
  entry [i, j] belongs to the window centred at (x, y) = (j + h, i + h), h = (S - 1) / 2. A window or a template
  without grey-level spread scores 0; a window counts as flat when its sum of squared deviations is at the round-off
  level of the running sums, ROUNDOFF x the image's sum of squares (64 eps: a textured S x S window of a 4 Mpx
  image is about 1e-5 of that sum, 1e10 times above it).
- `template` samples the reference subset at a trial rotation theta: t(e) = f(X + R(-theta) e) for the subset offsets
  e (current-image coordinates), so a material rotation by theta (positive from +x towards +y, ARCH 4.4) maps the
  template onto the current image. theta = 0 takes the pixels as they are; other angles evaluate S5's B-spline
  (`image.bspline`) on a local patch with a margin of `PATCH_MARGIN` px beyond the spline reach (the prefilter of a
  patch differs from the whole image's by about 0.43^margin there: a search template, not a measurement).
- `peak`: the first maximum in raster order; uniqueness = best / second best over the windows whose centre lies
  outside the S x S footprint of the peak (Chebyshev distance > h); inf when nothing positive lies outside, 0 when the
  best is not positive (KR-216). `runner_up` is that second best window (the first maximum outside the footprint in
  raster order), which seeding refines as a possible second match (S7 check 3, CW-3).
- `search`: the trials in `trial_angles` order (0, +step, -step, ..., +-range); a later trial replaces the best only
  when it is strictly higher, so ties keep the earlier trial. `Match.second` is the runner-up window of the winning
  trial. `cancel` is checked before every trial (SC-007).
- Candidate order: descending min(sum f_x^2, sum f_y^2) over the subset (reference gradients at integer pixels), ties
  by node index (S7_LAB_TRACKS 2). The spread order of the second tier (lead ruling 64 (a)): the best of each cell of
  a coarse grid over the nodes, in the same order (`spread_order`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

from kdic.core.fieldtypes import raise_if_cancelled
from kdic.image.bspline import BSplineImage

PATCH_MARGIN = 16          # px beyond the rotated footprint and the spline reach (prefilter edge effect ~0.43^16)
ROUNDOFF = 64 * float(np.finfo(np.float64).eps)   # [num] relative round-off bound of the integral-image sums
_FFT = {"workers": 1}      # one thread: the FFT never depends on the thread count (KR-044)


def trial_angles(range_deg: float, step_deg: float) -> tuple[float, ...]:
    """0, +step, -step, +2 step, -2 step, ... up to +-range (the last pair is +-range itself)."""
    if not range_deg > 0:
        return (0.0,)
    out = [0.0]
    for k in range(1, math.ceil(range_deg / step_deg) + 1):
        a = min(k * step_deg, range_deg)
        out += [a, -a]
    return tuple(out)


def _box(sat: np.ndarray, size: int) -> np.ndarray:
    """Window sums of every size x size window from a zero-padded integral image."""
    return sat[size:, size:] - sat[:-size, size:] - sat[size:, :-size] + sat[:-size, :-size]


def _integral(a: np.ndarray) -> np.ndarray:
    out = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    np.cumsum(np.cumsum(a, axis=0), axis=1, out=out[1:, 1:])
    return out


@dataclass(frozen=True, eq=False)
class SearchImage:
    """The current image prepared for FFT-ZNCC search with S x S templates."""

    size: int
    shape: tuple[int, int]
    fshape: tuple[int, int]
    spectrum: np.ndarray        # rfft2 of the mean-centred image, zero-padded to fshape
    window_var: np.ndarray      # (H - S + 1, W - S + 1): sum over the window of (g - window mean)^2

    @classmethod
    def build(cls, current, size: int) -> SearchImage:
        g = np.asarray(current, dtype=np.float64)
        if g.ndim != 2 or min(g.shape) < size:
            raise ValueError(f"the current image {g.shape} is smaller than one {size} x {size} subset")
        g = g - g.mean()
        h, w = g.shape
        fshape = (sfft.next_fast_len(h, real=True), sfft.next_fast_len(w, real=True))
        s1, s2 = _box(_integral(g), size), _box(_integral(g * g), size)
        var = s2 - s1 * s1 / float(size * size)
        var[var <= ROUNDOFF * float(np.sum(g * g))] = 0.0     # flat at the round-off level of the running sums
        spectrum = sfft.rfft2(g, s=fshape, **_FFT)
        for a in (spectrum, var):
            a.setflags(write=False)
        return cls(int(size), (h, w), fshape, spectrum, var)

    def zncc_map(self, template: np.ndarray) -> np.ndarray:
        t = np.asarray(template, dtype=np.float64)
        if t.shape != (self.size, self.size):
            raise ValueError(f"the template must be {self.size} x {self.size}, got {t.shape}")
        t = t - t.mean()
        energy = float(np.sum(t * t))
        out = np.zeros(self.window_var.shape)
        if not energy > 0:
            return out
        corr = sfft.irfft2(self.spectrum * np.conj(sfft.rfft2(t, s=self.fshape, **_FFT)), s=self.fshape, **_FFT)
        corr = corr[:out.shape[0], :out.shape[1]]
        ok = self.window_var > 0
        out[ok] = corr[ok] / np.sqrt(energy * self.window_var[ok])
        return out


def template(reference, x: int, y: int, size: int, angle_deg: float, degree: int = 5) -> np.ndarray:
    """The S x S reference subset at integer (x, y) seen at the trial rotation angle_deg (module docstring)."""
    f = np.asarray(reference, dtype=np.float64)
    half = size // 2
    if angle_deg == 0.0:
        return f[y - half:y + half + 1, x - half:x + half + 1].copy()
    reach = math.ceil(half * math.sqrt(2.0)) + degree + PATCH_MARGIN
    h, w = f.shape
    y0, y1, x0, x1 = max(y - reach, 0), min(y + reach + 1, h), max(x - reach, 0), min(x + reach + 1, w)
    spline = BSplineImage.from_image(f[y0:y1, x0:x1], degree)
    ey, ex = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return spline.values(x - x0 + c * ex + s * ey, y - y0 - s * ex + c * ey)


def runner_up(zmap: np.ndarray, iy: int, ix: int, half: int) -> tuple[int, int, float] | None:
    """(jy, jx, value) of the best entry whose centre lies outside the footprint of (iy, ix) (Chebyshev distance >
    half), the first maximum in raster order; None when no such entry is positive (module docstring)."""
    rows = np.abs(np.arange(zmap.shape[0]) - iy) > half
    cols = np.abs(np.arange(zmap.shape[1]) - ix) > half
    outside = np.where(rows[:, None] | cols[None, :], zmap, -math.inf)
    jy, jx = divmod(int(np.argmax(outside)), zmap.shape[1])
    value = float(outside[jy, jx])
    return (jy, jx, value) if value > 0 else None


def peak(zmap: np.ndarray, half: int) -> tuple[int, int, float, float]:
    """(iy, ix, best, uniqueness) of a ZNCC map (module docstring)."""
    k = int(np.argmax(zmap))                                 # the first maximum in raster order
    iy, ix = divmod(k, zmap.shape[1])
    best = float(zmap[iy, ix])
    if not best > 0:
        return iy, ix, best, 0.0
    second = runner_up(zmap, iy, ix, half)
    return iy, ix, best, (best / second[2] if second is not None else math.inf)


@dataclass(frozen=True)
class Match:
    """The best integer match of one candidate: window centre (x, y) in the current image, its trial angle; second:
    the window centre (x, y) of the runner-up at that trial, None when none is positive (S7 check 3, CW-3)."""

    x: int
    y: int
    angle_deg: float
    zncc: float
    uniqueness: float
    second: tuple[int, int] | None = None


def search(image: SearchImage, reference, x: int, y: int, size: int, angles, *, degree: int = 5,
           cancel=None) -> Match:
    """The best match of the reference subset at (x, y) over the trial angles (module docstring)."""
    half = size // 2
    best = None
    for angle in angles:
        raise_if_cancelled(cancel)
        zmap = image.zncc_map(template(reference, x, y, size, float(angle), degree))
        iy, ix, z, u = peak(zmap, half)
        if best is None or z > best.zncc:
            nxt = runner_up(zmap, iy, ix, half) if z > 0 else None
            second = None if nxt is None else (nxt[1] + half, nxt[0] + half)
            best = Match(ix + half, iy + half, float(angle), z, u, second)
    if best is None:
        raise ValueError("no trial angle to search")
    return best


def texture_scores(fx: np.ndarray, fy: np.ndarray, geometry, xs, ys) -> np.ndarray:
    """min(sum f_x^2, sum f_y^2) over the subset pixels (`geometry.row_runs`) at integer centres (xs, ys)."""
    xs, ys = np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)
    sums = []
    for grad in (fx, fy):
        prefix = np.zeros((grad.shape[0], grad.shape[1] + 1))
        np.cumsum(np.asarray(grad, dtype=np.float64) ** 2, axis=1, out=prefix[:, 1:])
        total = np.zeros(xs.size)
        for dy, lo, hi in geometry.row_runs:
            total += prefix[ys + dy, xs + hi + 1] - prefix[ys + dy, xs + lo]
        sums.append(total)
    return np.minimum(sums[0], sums[1])


def candidate_order(scores, index, limit: int) -> np.ndarray:
    """`index` values ordered by descending score, ties by index, at most `limit`."""
    scores, index = np.asarray(scores, dtype=np.float64), np.asarray(index, dtype=np.int64)
    return index[np.lexsort((index, -scores))][:limit]


def spread_order(scores, index, xs, ys, cells: int, exclude=()) -> np.ndarray:
    """The second tier of seeding (lead ruling 64 (a)): the entries binned into a cells x cells grid over the bounding
    box of the integer node positions (xs, ys) of all of them (column (x - x_min) * cells // (x_max - x_min + 1), row
    likewise in y); each cell gives its entry of highest score whose `index` is not in `exclude`, ties by index; those
    are ordered as `candidate_order`. Integer binning and stable sorts only, so the order is deterministic; empty when
    cells < 1."""
    scores, index = np.asarray(scores, dtype=np.float64), np.asarray(index, dtype=np.int64)
    xs, ys = np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)
    if cells < 1 or index.size == 0:
        return np.zeros(0, dtype=np.int64)
    col = (xs - xs.min()) * cells // (xs.max() - xs.min() + 1)
    row = (ys - ys.min()) * cells // (ys.max() - ys.min() + 1)
    keep = ~np.isin(index, np.asarray(list(exclude), dtype=np.int64))
    cell, scores, index = (row * cells + col)[keep], scores[keep], index[keep]
    order = np.lexsort((index, -scores, cell))               # by cell, then descending score, then index
    head = np.ones(order.size, dtype=bool)
    head[1:] = cell[order[1:]] != cell[order[:-1]]
    best = order[head]                                         # the first entry of each cell
    return candidate_order(scores[best], index[best], best.size)


def similarity_q(u: float, v: float, angle_deg: float, scale: float) -> np.ndarray:
    """The scaled affine6 warp (u, s u_x, s u_y, v, s v_x, s v_y) of a translation (u, v) and a rotation."""
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return np.array([u, scale * (c - 1), -scale * s, v, scale * s, scale * (c - 1)], dtype=np.float64)


def warp_angle_deg(q, scale: float) -> float:
    """The polar rotation of the affine6 warp q (scaled): atan2(F21 - F12, F11 + F22) of F = I + grad u, in degrees."""
    q = np.asarray(q, dtype=np.float64)
    ux, uy, vx, vy = q[1] / scale, q[2] / scale, q[4] / scale, q[5] / scale
    if not np.all(np.isfinite([ux, uy, vx, vy])):
        return math.nan
    return math.degrees(math.atan2(vx - uy, 2.0 + ux + vy))
