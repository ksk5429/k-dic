"""Foreign-pixel detection of the per-pixel exclusion rule (robust profile only; TRAIN9 unit T9-OCCL, gaps G3, G4;
D-166b, D-166e, D-167e): steps 3 and 4 of `core.foreign_pixels`'s module docstring.

Provenance: the constants Z_FOREIGN to INVERSE_STEPS and the functions `_warped`, `_back`, `foreign_in_subsets`,
`_off_kept`, `_detect`, `_cut` and `foreign_map` were moved here unchanged from `core/foreign_pixels.py` by unit
T9-INT3 (KR-155: foreign_pixels.py had grown to 425 lines with T9-OCCL-F2's ref_out rule); their provenance is
foreign_pixels.py's (units T9-OCCL, T9-OCCL-F and T9-OCCL-F2; T9-EDGE Q2, lead ruling 283 (b)). No third-party code.
`core/foreign_pixels.py` imports all of them back, so every caller reads them there as before
(`foreign_pixels.foreign_map`, `foreign_pixels.CLOSE_PX` and so on).

Fix unit T9-OCCL-G (the second level-A review's HIGH-1 and HIGH-2; lead ruling 297 (e)) added, robust only as all
of this module: the spread's floor on photos of whole numbers (`spread_floor`, GREY_STEP, NO_FLOOR; `_cut` takes
it), and the work through the candidates in blocks (`_blocks`, `_detect_rows`, BLOCK_BYTES, BYTES_PER_PIXEL,
BLOCK_PIXELS), with the reference's spline made once per pass (`_reference_spline`, `_reference_at`). Every row of
the detection depends on its own candidate only, so the blocks change no value (kdic/tests/test_t9_occl_g_blocks.py).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from kdic.core import pixel_mask

Z_FOREIGN = 4.0           # [prop] a Gaussian pixel is cut with probability about 6e-5 (two-sided, 4 sigma)
SPREAD_QUANTILE = 0.25    # [prop] the quantile of |r| that sets the spread (robust to 75 % contamination)
_GAUSS_Q = 0.31863936396437514   # the 0.25 quantile of |N(0, 1)| (Phi^-1(0.625)), the consistency factor
FIT_ROUNDS = 4            # [prop] rounds of fit and cut per detection
CORR_MIN = 0.9            # [prop] the kept pixels must correlate with the reference this well to say what is foreign
CLOSE_PX = 2              # [prop] the closing of the map (px, Chebyshev)
MIN_REGION_PX = 5         # [prop] the smallest foreign region kept in the map (px, 8-connected)
DETECT_ORDER = 3          # [prop] the reference (never foreign) is sampled by a cubic spline; the current photo is read
                          # at its own pixels, so no sample of a clear pixel reaches into a foreign one (unit notes:
                          # sampling the current photo rang 2-3 px beside a sharp foreign edge); the solve keeps the
                          # pair's own spline
INVERSE_STEPS = 3         # [prop] fixed-point steps of the inverse warp (each gains a factor of the displacement gradient)
GREY_STEP = 1.0           # the grey step of a photo of whole numbers, as a camera file holds them (`spread_floor`)
NO_FLOOR = 1e-12          # the spread's floor on photos that hold fractions: as before unit T9-OCCL-G, it only keeps
                          # the cut away from 0
# The candidates are worked through in blocks (unit T9-OCCL-G, review HIGH-2), as the subset gathers beside this
# module are for the same reason (`pixel_mask.pixel_share`: 2048 points; `residual.parts` and `core.accept`: BLOCK =
# 4096 points, "memory bound"). Those count points, so their memory grows with the subset's area; this one counts
# subset pixels, because under adaptive subsets (31 to 71 px) the area changes fivefold. The memory target of one
# block is the order of `residual.parts`' block at the default 31 px subset (4096 points x 961 px x its six to eight
# 8-byte arrays, 190 to 250 MiB), a sixtieth of KR-122's 16 GB:
BLOCK_BYTES = 256 * 2 ** 20          # the working arrays of one block (bytes)
BYTES_PER_PIXEL = 96                 # their peak per candidate pixel, taken as twelve 8-byte arrays: the unblocked
                                     # code held 91.0 (both reviews, at 31, 61 and 71 px); `_detect_rows` holds 83
                                     # (x, y, cx, cy, rx, ry, g, the sampling's two coordinates and its result, three
                                     # bools; the unit's notes, probe b1)
BLOCK_PIXELS = BLOCK_BYTES // BYTES_PER_PIXEL     # 2,796,202 subset pixels: 2909 subsets of 31 px, 554 of 71 px
_PAD = 12                 # scipy.ndimage's own edge padding before its spline prefilter under mode "nearest"
_WHOLE_PIXELS = 1 << 20   # pixels per step of `_whole` (an 8 MiB temporary whatever the photo's size)


def _warped(geometry, basis, xs, ys, q) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) (n, N) the warped positions of the subset pixels under the scaled warps q (n, n_p)."""
    phi = geometry.shape_table(basis)
    nm = basis.n_mono
    u = np.zeros((xs.size, geometry.dx.size))
    v = np.zeros_like(u)
    for k in range(nm):                                     # one fixed summation order (KR-044)
        u += q[:, k, None] * phi[None, :, k]
        v += q[:, nm + k, None] * phi[None, :, k]
    return xs[:, None] + geometry.dx[None, :] + u, ys[:, None] + geometry.dy[None, :] + v


def _back(basis, geometry, q, px, py) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y) (N,) the reference offsets (px, from the subset centre) that the scaled warp q (n_p,) carries to the
    current offsets (px, py): X + u(X) = px by INVERSE_STEPS fixed-point steps started at px - u(px)."""
    s = float(geometry.scale)
    bx, by = np.asarray(px, dtype=np.float64), np.asarray(py, dtype=np.float64)
    gx, gy = bx.copy(), by.copy()
    for _ in range(INVERSE_STEPS):
        u, v = basis.displacement(q, gx / s, gy / s)
        gx, gy = bx - u, by - v
    return gx, gy


def foreign_in_subsets(pair, geometry, basis, xs, ys, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(foreign, cx, cy): per subset centred at integer (xs, ys) under the scaled warp q (n, n_p), foreign (n, N) bool
    the pixels whose residual far exceeds the subset's spread (module docstring, step 3), and cx, cy (n, N) int64 the
    pixel of the current photo each subset pixel lands on (the nearest one to its warped position). The residual is
    taken at those current pixels themselves, their own grey against the reference spline sampled where the warp
    carries them back from (`_back`): a foreign pixel then marks only itself, never the clear pixel beside it whose
    interpolated sample would reach into it. Pixels outside the image or already left out (`ImagePair.ref_clip`,
    `cur_clip`), and pixels carried back onto `ImagePair.ref_out` (off the ROI's kept region of a truncated subset,
    T9-EDGE Q2), are never foreign."""
    return _detect(pair, geometry, basis, xs, ys, q)[:3]


def _off_kept(pair, rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
    """bool, the shape of rx: the reference positions (rx, ry) whose nearest pixel lies on `ImagePair.ref_out`, the
    reference pixels off the ROI's kept region (truncated subsets, `core.pair_prep.truncated`; robust only): such a
    pixel shows no specimen, so it is never usable (T9-EDGE Q2, lead ruling 283 (b)); all False without the map."""
    if pair.ref_out is None:
        return np.zeros(np.shape(rx), dtype=bool)
    h, w = pair.shape
    return np.asarray(pair.ref_out)[np.clip(np.rint(ry), 0, h - 1).astype(np.int64),
                                    np.clip(np.rint(rx), 0, w - 1).astype(np.int64)] != 0


def _whole(image) -> bool:
    """Whether the image holds whole numbers only: an integer array, or floats without a fraction (a NaN is none)."""
    a = np.asarray(image)
    if a.dtype.kind in "biu":
        return True
    rows = max(1, _WHOLE_PIXELS // max(a.shape[-1], 1))
    return all(np.array_equal(a[i:i + rows], np.rint(a[i:i + rows])) for i in range(0, a.shape[0], rows))


def spread_floor(pair) -> float:
    """The floor of `_cut`'s spread for the pair (grey levels): NO_FLOOR unless BOTH photos hold whole numbers only
    (`_whole`), then (GREY_STEP / 2) / _GAUSS_Q = 1.569 grey steps (unit T9-OCCL-G; review HIGH-1).

    Why. When two whole-number photos show the specimen at rest (or moved by whole pixels), r is, up to the fit, a
    difference of two whole numbers. A pixel that repeats its grey has r = 0, and once SPREAD_QUANTILE (a quarter)
    of a subset's pixels repeat, the quantile of |r| reads 0: the spread collapsed, and every clear pixel one grey
    level off was cut. A quarter repeat for every spread of that difference up to 1.65 steps (noise up to 1.1 GL per
    photo; the unit's notes, probe a1), so a reading of 0 says no more than "at most 1.65".

    Which floor (derived, not fitted). A recorded |r| of 0 stands for a value below half a step, so a quantile that
    reads 0 is only known to lie below GREY_STEP / 2, and the largest Gaussian spread that agrees with that is
    (GREY_STEP / 2) / _GAUSS_Q. Flooring at this largest spread keeps the rule's own promise wherever the quantile
    is blind: the cut Z_FOREIGN x 1.569 = 6.28 steps is 3.8 spreads at the band's end and more below it, and a
    clear pixel is cut with probability 6e-5 or less (probe a1: 5.7e-5 at 1.13 GL, 7e-6 at 1.0 GL). The
    smallest spread such a difference has after a sub-pixel motion, the quantisation noise step / sqrt(6) of two
    independently rounded values (each rounding error is uniform with variance step^2 / 12, a difference of two
    carries step^2 / 6), is too small a floor: its cut of 1.63 steps removes every pixel 2 grey levels off, 15 % of
    the clear pixels at 0.7 GL of noise and 30 % at 1.0 GL (probe a1), and at rest it is not even a lower bound (both
    photos round alike). The price of the floor: on whole-number photos of low noise a foreign pixel within 6.28
    grey steps of what it hides stays in the correlation, as it would on a float photo with 1.1 GL of noise.

    Whole-number photos only: float images (the fixtures and every digest built from them) are read exactly as
    before. Whole numbers on a coarser grid (8-bit data in a 16-bit file) are taken as step 1 (a named limit)."""
    if _whole(pair.reference) and _whole(pair.current):
        return (GREY_STEP / 2.0) / _GAUSS_Q
    return NO_FLOOR


def _reference_spline(reference) -> np.ndarray:
    """The cubic-spline coefficients of the reference exactly as `ndimage.map_coordinates(order=DETECT_ORDER,
    mode="nearest")` makes them inside every call (the image padded by _PAD edge pixels, then `spline_filter`): made
    once per detection pass, so a block does not filter the whole photo again (`_reference_at` samples them)."""
    padded = np.pad(np.asarray(reference, dtype=np.float64), _PAD, mode="edge")
    return ndimage.spline_filter(padded, DETECT_ORDER, output=np.float64, mode="nearest")


def _reference_at(spline: np.ndarray, ry: np.ndarray, rx: np.ndarray) -> np.ndarray:
    """The reference at the positions (ry, rx) (arrays of one shape, which the result takes) from
    `_reference_spline`'s coefficients: bit for bit `ndimage.map_coordinates(reference, [ry, rx],
    order=DETECT_ORDER, mode="nearest")`, which adds its padding to the coordinates in the same way
    (kdic/tests/test_t9_occl_g_blocks.py holds the equality)."""
    at = np.empty((2, *np.shape(ry)))
    np.add(ry, _PAD, out=at[0])
    np.add(rx, _PAD, out=at[1])
    return ndimage.map_coordinates(spline, at, order=DETECT_ORDER, mode="nearest", prefilter=False)


def _blocks(pair, geometry, basis, xs, ys, q):
    """Yields (foreign, cx, cy, off) of `_detect` for the candidates in their order, at most BLOCK_PIXELS subset
    pixels at a time (at least one candidate; one empty block without a candidate). What does not depend on the
    candidate is made once: the reference's spline and the spread's floor."""
    xs, ys = np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)
    q = np.asarray(q, dtype=np.float64)
    spline, floor = _reference_spline(pair.reference), spread_floor(pair)
    rows = max(1, BLOCK_PIXELS // geometry.dx.size)
    for start in range(0, max(xs.size, 1), rows):
        sl = slice(start, start + rows)
        yield _detect_rows(pair, geometry, basis, xs[sl], ys[sl], q[sl], spline, floor)


def _detect(pair, geometry, basis, xs, ys, q) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(foreign, cx, cy, off) of `foreign_in_subsets`, with off (n, N) bool the pixels carried back onto
    `ImagePair.ref_out` (`_off_kept`). Worked in blocks (`_blocks`); the four (n, N) arrays returned are 18 bytes per
    candidate pixel, so a caller with many candidates reads the blocks instead (`foreign_map`)."""
    parts = list(_blocks(pair, geometry, basis, xs, ys, q))
    return parts[0] if len(parts) == 1 else tuple(np.concatenate(col) for col in zip(*parts))


def _detect_rows(pair, geometry, basis, xs, ys, q, spline, floor) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                          np.ndarray]:
    """`_detect` for one block of candidates: xs, ys int64 (n,), q float64 (n, n_p), `spline` the reference's
    coefficients (`_reference_spline`), `floor` the spread's floor (`spread_floor`). Every row depends on its own
    candidate only."""
    h, w = pair.shape
    x, y = _warped(geometry, basis, xs, ys, q)
    with np.errstate(invalid="ignore"):
        inside = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (y >= 0.0) & (x <= w - 1.0) & (y <= h - 1.0)
    cx = np.clip(np.rint(np.where(inside, x, 0.0)), 0, w - 1).astype(np.int64)
    cy = np.clip(np.rint(np.where(inside, y, 0.0)), 0, h - 1).astype(np.int64)
    rx, ry = np.zeros(x.shape), np.zeros(y.shape)
    for i in range(xs.size):
        if np.all(np.isfinite(q[i])):
            bx, by = _back(basis, geometry, q[i], cx[i] - xs[i], cy[i] - ys[i])
            rx[i], ry[i] = xs[i] + bx, ys[i] + by
        else:
            inside[i] = False
    inside &= (rx >= 0.0) & (ry >= 0.0) & (rx <= w - 1.0) & (ry <= h - 1.0)
    usable = inside.copy()
    if pair.ref_clip is not None:
        usable &= np.asarray(pair.ref_clip)[np.clip(np.rint(ry), 0, h - 1).astype(np.int64),
                                            np.clip(np.rint(rx), 0, w - 1).astype(np.int64)] == 0
    off = _off_kept(pair, rx, ry)
    usable &= ~off
    if pair.cur_clip is not None:
        usable &= np.asarray(pair.cur_clip)[cy, cx] == 0
    g = np.asarray(pair.current, dtype=np.float64)[cy, cx]
    ry[~inside], rx[~inside] = 0.0, 0.0                 # as np.where(inside, ., 0.0), without two more (n, N) arrays
    f = _reference_at(spline, ry, rx)
    foreign = np.zeros(x.shape, dtype=bool)
    for i in range(xs.size):
        foreign[i] = _cut(f[i], g[i], usable[i], floor)
    return foreign, cx, cy, off


def _cut(f: np.ndarray, g: np.ndarray, usable: np.ndarray, floor: float = NO_FLOOR) -> np.ndarray:
    """bool (N,): the usable pixels whose residual after the grey-level fit exceeds Z_FOREIGN robust spreads, the
    spread never taken below `floor` (`spread_floor`: NO_FLOOR on photos with fractions, as before)."""
    keep = usable.copy()
    if keep.sum() < 3:
        return np.zeros(f.size, dtype=bool)
    a, b = 1.0, float(np.median(g[keep] - f[keep]))
    for _ in range(FIT_ROUNDS):
        r = g - (a * f + b)
        spread = float(np.quantile(np.abs(r[keep]), SPREAD_QUANTILE)) / _GAUSS_Q
        new = usable & (np.abs(r) <= Z_FOREIGN * max(spread, floor))
        if new.sum() < 3 or np.array_equal(new, keep):
            keep = new if new.sum() >= 3 else keep
            break
        keep = new
        fk, gk = f[keep], g[keep]
        var = float(np.var(fk))
        if var > 0.0:
            a = float(np.mean((fk - fk.mean()) * (gk - gk.mean()))) / var
        b = float(gk.mean() - a * fk.mean())
    r = g - (a * f + b)
    spread = float(np.quantile(np.abs(r[keep]), SPREAD_QUANTILE)) / _GAUSS_Q
    fk, gk = f[keep], g[keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = float(np.corrcoef(fk, gk)[0, 1]) if fk.size >= 3 else np.nan
    if not corr >= CORR_MIN:            # the kept pixels are not the reference's pattern (a flat object won the fit)
        return np.zeros(f.size, dtype=bool)
    return usable & (np.abs(r) > Z_FOREIGN * max(spread, floor))


def foreign_map(pair, geometry, basis, xs, ys, q) -> np.ndarray:
    """bool (H, W) of the current photo: the foreign pixels of the subsets centred at (xs, ys) under the scaled warps
    q (`foreign_in_subsets`), drawn only by the subsets found foreign on less than `pixel_mask.MIN_USABLE_SHARE` of
    their pixels, at the current pixels they were found on; regions of fewer than MIN_REGION_PX pixels (8-connected)
    leave the map (a noise pixel beyond Z_FOREIGN spreads is not an object, and widened by the tap reach it would cost
    a neighbour 81 pixels); closed by CLOSE_PX (module docstring, step 4). With `ImagePair.ref_out` the share counts
    over the subset's pixels off it only (T9-EDGE Q2: those pixels are never usable, so they never vote for the
    specimen's side). The candidates are drawn block by block (`_blocks`), so the memory of a pass does not grow
    with their number (unit T9-OCCL-G)."""
    m = np.zeros(pair.shape, dtype=bool)
    blocks = _blocks(pair, geometry, basis, xs, ys, q)
    for block in blocks:
        _draw(m, pair, *block)
        del block                       # the next block is made before the name is bound again: free this one first
    del blocks                          # and the reference's spline before the map's own image-sized arrays
    if not m.any():
        return m
    labels, n = ndimage.label(m, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    m = (sizes >= MIN_REGION_PX)[labels] & m
    if not m.any():
        return m
    k = np.ones((2 * CLOSE_PX + 1,) * 2, dtype=bool)
    return m | ndimage.binary_closing(m, structure=k)


def _draw(m: np.ndarray, pair, foreign, cx, cy, off) -> None:
    """Draws one block's foreign pixels into the map m, by the subsets found foreign on less than
    `pixel_mask.MIN_USABLE_SHARE` of their pixels (`foreign_map`)."""
    if pair.ref_out is None:
        part = foreign.mean(axis=1)
    else:
        part = foreign.sum(axis=1) / np.maximum(np.count_nonzero(~off, axis=1), 1)
    foreign &= (part < pixel_mask.MIN_USABLE_SHARE)[:, None]
    m[cy[foreign], cx[foreign]] = True
