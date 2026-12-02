"""Subset geometry, support inside the image and the ROI, reference-side tables (ARCH 3 `core/subset.py`; KR-027;
ARCH 6.3 rules 1-3).

Provenance: written from KR-027 (support rule), ARCH 6.3 rules 1-3 (reference side tabulated once per image at
integer pixels, exact spline derivatives; a pixel outside the image is never data) and the crossing-number test for
points in a polygon (e.g. Haines, "Point in polygon strategies", Graphics Gems IV, 1994). No third-party code.

Conventions (ARCH 4.4): x = column, y = row, integers at pixel centres. A subset centre is an integer pixel (the
reference side needs no interpolation, ARCH 6.3 rule 1); a non-integer centre is refused, never rounded (KR-026).
Subset pixels are listed in raster order (rows, then columns), which is the summation order of every kernel
(ARCH 6.3 rule 5). Scaled coordinates xi = dx / s, eta = dy / s with s = half = (S - 1)/2 (`core/basis.py`).
`interior` marks the pixels whose eight neighbours are subset pixels (a 3 x 3 stencil centred there lies inside the
subset): the subset without its outer one-pixel ring, on which the translation test of core/screen_noise.py is judged
with Scharr's 3 x 3 derivative (the lead's rulings 16 and 21 (a)).

Support rule (KR-027): by default a subset is used only when every one of its pixels lies inside the image and
inside the ROI; otherwise the point is OUT_OF_BOUNDS (labelled by `core/screen.py`). A polygon ROI holds the pixel
centres inside it by the crossing-number rule with half-open edges (a centre exactly on an edge may fall either
side, deterministically). A mask ROI is a bool image supplied by the caller (its sha256 is checked where it is read).
Truncated support (KR-091, robust profile only; unit T9-EDGE): `edge_keep` gives the ROI pixels a truncated subset
keeps and `kept_share` each subset's share of them; `subset_inside` stays KR-027's default rule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import ndimage

from kdic.core.weights import WeightDescriptor
from kdic.image import grid_eval
from kdic.image.bspline import BSplineImage
from kdic.theory import windows


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class SubsetGeometry:
    """Pixel offsets, scaled coordinates and weights of one subset size, shape and weighting."""

    size: int
    shape: str = "square"
    weighting: str = "uniform"
    half: int = field(init=False)
    dx: np.ndarray = field(init=False)          # int64 (n_pix,), raster order
    dy: np.ndarray = field(init=False)
    xi: np.ndarray = field(init=False)          # float64 dx / half
    eta: np.ndarray = field(init=False)
    weights: np.ndarray = field(init=False)     # float64 (n_pix,), all > 0
    row_runs: tuple = field(init=False)         # ((dy, dx_low, dx_high), ...): each support row is one run
    interior: np.ndarray = field(init=False)    # bool (n_pix,): the eight neighbours are subset pixels

    def __post_init__(self) -> None:
        size = windows.check_size(self.size)
        w = WeightDescriptor(self.weighting, self.shape).values(size)
        eta, xi = windows.offsets(size)
        keep = w.ravel() > 0
        dx = xi.ravel()[keep].astype(np.int64)
        dy = eta.ravel()[keep].astype(np.int64)
        half = size // 2
        runs = []
        for row in np.unique(dy):
            cols = dx[dy == row]
            if not np.array_equal(cols, np.arange(cols[0], cols[-1] + 1)):
                raise ValueError(f"subset row {row} is not one contiguous run")   # cannot happen for the windows
            runs.append((int(row), int(cols[0]), int(cols[-1])))
        pix = np.zeros((size + 2, size + 2), dtype=bool)          # the subset mask with a one-pixel frame
        r, c = dy + half + 1, dx + half + 1
        pix[r, c] = True
        interior = np.ones(r.size, dtype=bool)
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                interior &= pix[r + j, c + i]
        for name, value in (("half", half), ("dx", _ro(dx)), ("dy", _ro(dy)), ("xi", _ro(dx / float(half))),
                            ("eta", _ro(dy / float(half))), ("weights", _ro(w.ravel()[keep].copy())),
                            ("row_runs", tuple(runs)), ("interior", _ro(interior))):
            object.__setattr__(self, name, value)

    @classmethod
    def from_settings(cls, subset) -> SubsetGeometry:
        """From GPG row A6 (`AnalysisSettings.subset`)."""
        return cls(subset.size, subset.shape, subset.weighting)

    @property
    def n_pix(self) -> int:
        return int(self.dx.size)

    @property
    def scale(self) -> float:
        """The coordinate scale s of the scaled parameters (px)."""
        return float(self.half)

    def shape_table(self, basis) -> np.ndarray:
        """Read-only phi (n_pix, n_mono) of a `core.basis.Basis` at the subset pixels."""
        return _ro(basis.shape_table(self.xi, self.eta))


# ------------------------------------------------------------------ support (KR-027)
def _image_shape(shape) -> tuple[int, int]:
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError(f"an image shape is (rows, columns), got {shape!r}")
    return int(shape[0]), int(shape[1])


def _points(xs, ys) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("subset centres must be two 1-D arrays of one length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(x == np.floor(x))
            and np.all(y == np.floor(y))):
        raise ValueError("subset centres must be integer pixels (no rounding is applied, KR-026)")
    return x.astype(np.int64), y.astype(np.int64)


def _mask(roi, shape) -> np.ndarray:
    m = np.asarray(roi)
    if m.dtype != np.bool_ or m.shape != shape:
        raise ValueError(f"an ROI mask must be a bool array of the image shape {shape}, got {m.dtype} {m.shape}")
    return m


def subset_inside(geometry: SubsetGeometry, xs, ys, image_shape, roi=None) -> np.ndarray:
    """bool per centre: every subset pixel lies inside the image and, when an ROI mask is given, inside it."""
    x, y = _points(xs, ys)
    h, w = _image_shape(image_shape)
    m = geometry.half
    ok = (x >= m) & (x <= w - 1 - m) & (y >= m) & (y <= h - 1 - m)
    if roi is None:
        return ok
    mask = _mask(roi, (h, w))
    prefix = np.zeros((h, w + 1), dtype=np.int64)
    np.cumsum(mask, axis=1, out=prefix[:, 1:])
    idx = np.flatnonzero(ok)
    xc, yc = x[idx], y[idx]
    good = np.ones(idx.size, dtype=bool)
    for dy, lo, hi in geometry.row_runs:
        rows = yc + dy
        good &= (prefix[rows, xc + hi + 1] - prefix[rows, xc + lo]) == (hi - lo + 1)
    ok[idx] = good
    return ok


def supported_mask(geometry: SubsetGeometry, image_shape, roi=None) -> np.ndarray:
    """bool (H, W): `subset_inside` at every pixel centre, on whole arrays, without listing the centres (AUD2 CF-1)."""
    h, w = _image_shape(image_shape)
    m = geometry.half
    out = np.zeros((h, w), dtype=bool)
    if h <= 2 * m or w <= 2 * m:
        return out
    good = np.ones((h - 2 * m, w - 2 * m), dtype=bool)
    if roi is not None:
        mask = _mask(roi, (h, w))
        prefix = np.zeros((h, w + 1), dtype=np.int32)
        np.cumsum(mask, axis=1, dtype=np.int32, out=prefix[:, 1:])
        for dy, lo, hi in geometry.row_runs:
            rows = slice(m + dy, h - m + dy)
            good &= (prefix[rows, m + hi + 1:w - m + hi + 1] - prefix[rows, m + lo:w - m + lo]) == (hi - lo + 1)
    out[m:h - m, m:w - m] = good
    return out


def edge_keep(roi, band: int) -> np.ndarray:
    """Read-only bool (H, W): the pixels of the ROI mask `roi` at Chebyshev distance > `band` px from every pixel
    outside it (the image border is not an edge): the pixels a truncated subset keeps (KR-091; robust profile only,
    unit T9-EDGE, `core.pair_prep.truncated`). band 0 keeps the ROI itself."""
    m = np.asarray(roi)
    if m.dtype != np.bool_ or m.ndim != 2:
        raise ValueError(f"an ROI mask must be a 2-D bool array, got {m.dtype} {m.shape}")
    if isinstance(band, bool) or not isinstance(band, (int, np.integer)) or band < 0:
        raise ValueError(f"the edge band must be an integer number of px >= 0, got {band!r}")
    out = ndimage.binary_erosion(m, structure=np.ones((2 * int(band) + 1,) * 2, bool), border_value=1) if band else m
    return _ro(np.array(out, dtype=bool, copy=True))


def kept_share(geometry: SubsetGeometry, xs, ys, image_shape, keep) -> np.ndarray:
    """float64 per centre: the share of the subset's pixels that lie inside the image and on the bool (H, W) map
    `keep` (`edge_keep`; row runs over a prefix sum, as `subset_inside`)."""
    x, y = _points(xs, ys)
    h, w = _image_shape(image_shape)
    mask = _mask(keep, (h, w))
    prefix = np.zeros((h, w + 1), dtype=np.int64)
    np.cumsum(mask, axis=1, out=prefix[:, 1:])
    count = np.zeros(x.size, dtype=np.int64)
    for dy, lo, hi in geometry.row_runs:
        rows = y + dy
        ok = (rows >= 0) & (rows < h)
        r = np.clip(rows, 0, h - 1)
        a, b = np.clip(x + lo, 0, w), np.clip(x + hi + 1, 0, w)
        count += np.where(ok, prefix[r, b] - prefix[r, a], 0)
    return count / float(geometry.n_pix)


def pixel_mask(geometry: SubsetGeometry, xc: int, yc: int, image_shape, roi=None) -> np.ndarray:
    """bool per subset pixel (raster order): inside the image and the ROI (the truncated-support hook, S10.6)."""
    x, y = _points([xc], [yc])
    h, w = _image_shape(image_shape)
    px, py = x[0] + geometry.dx, y[0] + geometry.dy
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if roi is not None:
        mask = _mask(roi, (h, w))
        inside[inside] = mask[py[inside], px[inside]]
    return inside


def polygon_mask(vertices, shape) -> np.ndarray:
    """bool (rows, columns): pixel centres inside a simple polygon of (x, y) vertices (crossing number)."""
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 2 or v.shape[0] < 3 or not np.all(np.isfinite(v)):
        raise ValueError("a polygon needs at least 3 finite (x, y) vertices")
    h, w = _image_shape(shape)
    cols = np.arange(w, dtype=np.float64)
    inside = np.zeros((h, w), dtype=bool)
    for i in range(v.shape[0]):
        (x1, y1), (x2, y2) = v[i], v[(i + 1) % v.shape[0]]
        if y1 == y2:
            continue                                     # a horizontal edge crosses no row
        r0 = max(math.ceil(min(y1, y2)), 0)              # rows y with min <= y < max (half-open)
        r1 = min(math.ceil(max(y1, y2)) - 1, h - 1)
        if r1 < r0:
            continue
        rows = np.arange(r0, r1 + 1, dtype=np.float64)
        crossing = x1 + (rows - y1) * (x2 - x1) / (y2 - y1)
        inside[r0:r1 + 1] ^= cols[None, :] < crossing[:, None]
    return inside


def roi_mask(roi, shape, mask_image=None) -> np.ndarray | None:
    """Read-only bool ROI image of an `AnalysisSettings.roi` (None: no ROI, the whole image)."""
    if roi is None:
        return None
    h, w = _image_shape(shape)
    if roi.kind == "rectangle":
        x0, y0, rw, rh = roi.rect
        if x0 + rw > w or y0 + rh > h:
            raise ValueError(f"ROI rectangle {roi.rect} lies partly outside the {h} x {w} image")
        m = np.zeros((h, w), dtype=bool)
        m[y0:y0 + rh, x0:x0 + rw] = True
    elif roi.kind == "polygon":
        m = polygon_mask(roi.vertices, (h, w))
    else:
        if mask_image is None:
            raise ValueError("a mask ROI needs its mask image")
        m = _mask(mask_image, (h, w)).copy()
    return _ro(m)


# ------------------------------------------------------------------ reference-side tables (ARCH 6.3 rule 1)
@dataclass(frozen=True, eq=False)
class ReferenceTables:
    """f, df/dx, df/dy of the reference image at every integer pixel, from the S5 spline model (exact derivatives)."""

    f: np.ndarray
    fx: np.ndarray
    fy: np.ndarray
    degree: int
    tap_rule: str

    @classmethod
    def from_spline(cls, spline: BSplineImage) -> ReferenceTables:
        if spline.tap_rule == "correct":      # the same numbers on the thread budget (X6-PERF; image/grid_eval.py)
            v, gx, gy = grid_eval.spline_on_grid(spline.coeffs, spline.degree)
            return cls(_ro(v), _ro(gx), _ro(gy), spline.degree, spline.tap_rule)
        h, w = spline.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        v, gx, gy = spline.values_and_gradients(xx, yy)
        return cls(_ro(v), _ro(gx), _ro(gy), spline.degree, spline.tap_rule)

    @classmethod
    def from_image(cls, image, interpolant) -> ReferenceTables:
        """Prefilter once (GPG row A4 `interpolant`) and tabulate."""
        return cls.from_spline(BSplineImage.from_settings(image, interpolant))

    @property
    def shape(self) -> tuple[int, int]:
        return self.f.shape


@njit(nogil=True, cache=True)
def gather(f, fx, fy, xc, yc, dx, dy, out_f, out_fx, out_fy):
    """Reference values and gradients of the subset at integer centre (xc, yc), raster order.

    No bounds check: call it only for centres accepted by `subset_inside`.
    """
    for k in range(dx.size):
        r = yc + dy[k]
        c = xc + dx[k]
        out_f[k] = f[r, c]
        out_fx[k] = fx[r, c]
        out_fy[k] = fy[r, c]
