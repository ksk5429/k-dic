"""The exclusion margin around non-finite and masked pixels, and the saturation rule (plan S7b track M; C10, D-75c,
D-81b; rule 7; loosened by D-166e).

Provenance: interface written by the S7b I0 agent and bodies by the S7b track M builder, from plans/S7B_TRACKS.md
section 2 (stubs, rule 7) and section 1 ("Order inside after_dense") (specification level); the prefilter's impulse
response is derived from the definition of the B-spline and of its inverse filter (Unser 1999, the textbook form);
no third-party code. A signature change is the lead's, announced by notes file.

Rule 7: the margin around a non-finite pixel is tap_reach(degree) + m, m the least integer with
W(m) = H1^2 - (sum over |k| < m of |h_k|)^2 <= w_max, h_k the 1-D impulse response of the degree-n B-spline
prefilter (the inverse of the sampled B-spline) and H1 = sum |h_k|: the largest total weight that pixels at Chebyshev
distance >= m can have on one coefficient of the separable 2-D prefilter, for any mask and any fill error. w_max is
an algorithm constant in `validation/criteria/provisional/s7b_mask_margin.json`, shipped as package data
(`kdic/core/provisional/`, a copy its test checks against the source; risk 12) and read only by `load_w_max`, never
from step_tolerances.json. The margin widens the non-finite pixels (`widen`).

Saturation, loosened by D-166e (author, 2026-11-11; supersedes the strict reading of D-75c and rule 7's margin
around saturated pixels): the clipped pixels, filled before the prefilter (`fill_clipped`), leave the correlation
with weight 0 together with their interpolation reach (`ImagePair.ref_clip`, `cur_clip` from `core.pair_prep.
prepare_pair`, read by the solvers); a point is MASKED with flag SATURATED only when fewer than MIN_USABLE_SHARE of its
subset's pixels remain (`pixel_share` of those maps, over the reference footprint and the final warped footprint,
pixel by pixel); a kept point whose subset holds a saturated pixel (the maps of `core.pair_prep.saturation_maps`) or
a left-out one carries flag SATURATED and its share of such pixels (`judge`). Callers (I0): `core.pair_prep.
prepare_pair` (`load_w_max`, `exclusion_margin`, `widen`, `fill_clipped`), `core.frame_hooks.after_dense` and
`kdic.solve_points` (`judge` on the dense points and on the guide nodes, `saturation_status`).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from kdic.core.clip_fill import fill_clipped  # noqa: F401  (moved for KR-155; read here as before)
from kdic.core.screen import tap_reach
from kdic.robust import profile as robust_profile
from kdic.status import Flag, Status

if TYPE_CHECKING:
    from kdic.core.basis import Basis
    from kdic.core.screen import ImagePair
    from kdic.core.subset import SubsetGeometry

STATE = "built"
STUBS = ()
SCHEMA = "kdic-provisional-mask-margin/1"
DATA_PATH = Path(__file__).resolve().parent / "provisional" / "s7b_mask_margin.json"   # package data (risk 12)
DEGREES = range(2, 10)          # spline degrees with a prefilter; settings take 3 and 5 (7 and 9: S10.6, KR-032)
# D-166e [prop]: a point is MASKED when fewer than half of its subset's pixels remain after the clipped ones leave:
# with half the pixels left on one side the random error is already 2.2 to 3.0 times a full subset's (THEORY E2,
# measured; not sqrt(2): the warp's gradient terms are extrapolated from one side), and a majority keeps the warp set by
# texture. The stated sigma of such a point is the kept pixels' (`metrology.uncertainty`, unit SIGMA).
MIN_USABLE_SHARE = 0.5
_TAIL = 400                     # h_k terms per side: |z1|^400 underflows at every degree up to 9


@dataclass(frozen=True)
class ProvisionalWMax:
    """w_max with its state ("PROVISIONAL" or "stub"), basis and source file."""

    w_max: float | None
    state: str
    basis: str
    source: str | None


def _sampled_bspline(degree: int) -> list[float]:
    """b(k), k = -p..p: the centred B-spline of the degree at the integers, exact (truncated-power form)."""
    half = degree // 2 + 1
    values = []
    for k in range(-half, half + 1):
        x = Fraction(k) + Fraction(degree + 1, 2)
        s = sum((-1) ** j * math.comb(degree + 1, j) * (x - j) ** degree for j in range(degree + 2) if x - j > 0)
        values.append(Fraction(s) / math.factorial(degree))
    while values[0] == 0:                   # the support ends inside [-half, half]: drop the zero ends in pairs
        values = values[1:-1]
    return [float(v) for v in values]


@functools.cache
def _abs_impulse_response(degree: int) -> np.ndarray:
    """|h_k|, k = 0.._TAIL: h_k = sum over the poles z of P inside the unit circle of z^(k + p - 1) / P'(z), with
    P(q) = q^p B(q) the polynomial of the sampled B-spline (residues of q^(k-1) / B(q), k >= 0; h_-k = h_k)."""
    b = _sampled_bspline(degree)
    p = (len(b) - 1) // 2
    poly = np.polynomial.Polynomial(b)                    # coefficients b(-p), ..., b(p) of q^0 ... q^2p
    deriv = poly.deriv()
    k = np.arange(_TAIL + 1)
    h = np.zeros(_TAIL + 1)
    for z in poly.roots():
        if abs(z) < 1.0:
            h += np.real(z ** (k + p - 1) / deriv(z))
    out = np.abs(h)
    out.setflags(write=False)
    return out


def tail_weight(degree: int, m: int) -> float:
    """W(m) = H1^2 - (sum over |k| < m of |h_k|)^2 = T (2 H1 - T), T the weight of |h_k| at |k| >= m (rule 7)."""
    a = _abs_impulse_response(degree)
    total = float(a[0] + 2.0 * a[1:].sum())
    near = float(a[0] + 2.0 * a[1:m].sum()) if m >= 1 else 0.0
    t = total - near
    return t * (2.0 * total - t)


def _check(degree, w_max) -> tuple[int, float]:
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) not in DEGREES:
        raise ValueError(f"the spline degree must be an integer from {DEGREES.start} to {DEGREES.stop - 1}, "
                         f"got {degree!r}")
    if isinstance(w_max, bool) or not isinstance(w_max, (int, float)) or not (0.0 < w_max < 1.0):
        raise ValueError(f"w_max must be a weight in (0, 1) (plan S7b rule 7; the PROVISIONAL file "
                         f"s7b_mask_margin.json), got {w_max!r}")
    return int(degree), float(w_max)


@functools.cache
def _margin(degree: int, w_max: float) -> int:
    m = 1
    while tail_weight(degree, m) > w_max:
        m += 1
    return tap_reach(degree) + m


def exclusion_margin(degree: int, w_max: float | None) -> int:
    """tap_reach(degree) + m, m the least integer with W(m) <= w_max (rule 7), in px (19 at degree 5 and 11 at degree
    3 for w_max = 1e-3). Raises ValueError for a degree without a prefilter or a w_max outside (0, 1)."""
    return _margin(*_check(degree, w_max))


@functools.cache
def _load(path: str) -> ProvisionalWMax:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"the provisional w_max file {p} is absent (plan S7b rule 7: "
                                "validation/criteria/provisional/s7b_mask_margin.json, shipped as package data); "
                                "please reinstall K-DIC")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA or doc.get("state") != "PROVISIONAL":
        raise ValueError(f"{p} is not a {SCHEMA} file in state PROVISIONAL")
    value = doc.get("w_max")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 < value < 1.0):
        raise ValueError(f"{p}: w_max must be a weight in (0, 1), got {value!r}")
    return ProvisionalWMax(float(value), doc["state"], str(doc.get("basis", "")), str(p))


def load_w_max(path=None) -> ProvisionalWMax:
    """w_max from `provisional/s7b_mask_margin.json` (kdic-provisional-mask-margin/1): the packaged copy, or the
    file at `path`; read once per path. Raises FileNotFoundError when the file is absent and ValueError when it is
    not a PROVISIONAL file of that schema with a w_max in (0, 1)."""
    return _load(str(Path(path) if path is not None else DATA_PATH))


def _dilated(bad: np.ndarray, by: int) -> np.ndarray:
    """uint8 (H, W): `bad` dilated by a (2 by + 1)^2 square (Chebyshev distance <= by), read-only; separable, so
    equal to S6's `screen._dilated` square dilation (outside pixels count as good)."""
    out = ndimage.maximum_filter1d(np.asarray(bad, dtype=np.uint8), 2 * by + 1, axis=0, mode="constant", cval=0)
    out = ndimage.maximum_filter1d(out, 2 * by + 1, axis=1, mode="constant", cval=0)
    out.setflags(write=False)
    return out


def widen(pair: ImagePair, margin: int) -> ImagePair:
    """The pair with ref_bad and cur_bad dilated so that each holds the non-finite pixels dilated by `margin` px
    (Chebyshev; rule 7's exclusion margin): S6's `ImagePair.build` dilates them by tap_reach(degree), so `widen` adds
    margin - tap_reach. A replaced copy (`dataclasses.replace`; S6's screen.py is not edited): the image bytes, the
    tables and the coefficients are the same objects. The same pair when it holds no bad pixel or when the margin
    is not wider than the reach. Raises ValueError for a margin that is not an integer >= 0."""
    if isinstance(margin, bool) or not isinstance(margin, (int, np.integer)) or margin < 0:
        raise ValueError(f"the exclusion margin must be an integer number of px >= 0, got {margin!r}")
    extra = int(margin) - tap_reach(pair.degree)
    if extra <= 0 or not (pair.ref_bad.any() or pair.cur_bad.any()):
        return pair
    return dataclasses.replace(pair, ref_bad=_dilated(pair.ref_bad, extra), cur_bad=_dilated(pair.cur_bad, extra))


def saturated_points(xs, ys, geometry: SubsetGeometry, sat_ref: np.ndarray | None, sat_cur_warped: np.ndarray | None,
                     reach_plus_m: int, *, warp: tuple[np.ndarray, Basis] | None = None) -> np.ndarray:
    """bool (n,): the subsets centred at the reference positions (xs, ys) whose reference footprint plus
    `reach_plus_m` px touches a pixel of `sat_ref`, or whose final warped footprint plus the same margin touches a
    pixel of `sat_cur_warped` (the current image's map); a map None has no saturated pixel. warp: (params, basis),
    each point's final warp in true-derivative parameters (n, n_p) (`SolvedBatch.params`) and its `Basis`, which maps
    the footprint into the current image; NaN parameters (no solution) map nowhere; warp None: the current footprint
    at the reference position. `core.frame_hooks.after_dense` calls it for the dense points and for the guide nodes,
    with both maps and the warp.

    "Touches" is Chebyshev distance <= reach_plus_m, from the footprint pixels inside the image; on the current side
    from the pixel floor(x), floor(y) of each warped footprint position inside the image, the pixel S6's solver
    checks against `cur_bad` (`screen.nb_evaluate`). Each point is judged on its own centre and warp (rule 1); the
    displacement is summed per monomial in a fixed order (no BLAS), so the result does not depend on the thread
    count (KR-044). Raises ValueError for a margin that is not an integer >= 0, a centre that is not an integer
    pixel, or a map that is not a bool image of one shape."""
    xs, ys = _centres(xs, ys)
    if isinstance(reach_plus_m, bool) or not isinstance(reach_plus_m, (int, np.integer)) or reach_plus_m < 0:
        raise ValueError(f"the exclusion margin must be an integer number of px >= 0, got {reach_plus_m!r}")
    maps = [_map(m, name) for m, name in ((sat_ref, "reference"), (sat_cur_warped, "current"))]
    shapes = {m.shape for m in maps if m is not None}
    if len(shapes) > 1:
        raise ValueError(f"the reference and current saturation maps must have one shape, got {sorted(shapes)}")
    out = np.zeros(xs.size, bool)
    if xs.size == 0:
        return out
    r = int(reach_plus_m)
    if maps[0] is not None and maps[0].any():
        out |= _footprint_hits(_dilated(maps[0], r) != 0, geometry, xs, ys)
    if maps[1] is not None and maps[1].any():
        out |= _warped_hits(_dilated(maps[1], r) != 0, geometry, xs, ys, warp)
    return out


def pixel_share(xs, ys, geometry: SubsetGeometry, map_ref: np.ndarray | None, map_cur: np.ndarray | None, *,
                warp: tuple[np.ndarray, Basis] | None = None) -> np.ndarray:
    """float64 (n,): per subset, the share of its pixels k that lie on `map_ref` (reference pixel x + dx_k, y + dy_k)
    or whose floor pixel under the final warp lies on `map_cur` (as `saturated_points`, no margin); a map None has no
    pixel; NaN parameters map nowhere. Used with the clip maps (MASKED below MIN_USABLE_SHARE kept) and with the
    saturation maps (the reported `saturated_share`, D-166e)."""
    xs, ys = _centres(xs, ys)
    maps = [None if m is None else np.asarray(m) != 0 for m in (map_ref, map_cur)]
    out = np.zeros(xs.size)
    if xs.size == 0 or not any(m is not None and m.any() for m in maps):
        return out
    shape = next(m.shape for m in maps if m is not None)
    h, w = shape
    dx, dy = geometry.dx.astype(np.int64), geometry.dy.astype(np.int64)
    params = None
    if warp is not None and maps[1] is not None:
        params, basis = np.asarray(warp[0], dtype=np.float64), warp[1]
        phi = geometry.shape_table(basis)
        order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
        q = params * geometry.scale ** order
        nm = basis.n_mono
    for start in range(0, xs.size, 2048):
        sl = slice(start, start + 2048)
        on = np.zeros((xs[sl].size, dx.size), bool)
        if maps[0] is not None:
            px, py = xs[sl, None] + dx[None, :], ys[sl, None] + dy[None, :]
            inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            on |= inside & maps[0][np.clip(py, 0, h - 1), np.clip(px, 0, w - 1)]
        if maps[1] is not None:
            if params is None:
                u = v = np.zeros((xs[sl].size, dx.size))
            else:
                u = np.zeros((xs[sl].size, dx.size))
                v = np.zeros_like(u)
                for k in range(nm):                                # one fixed summation order (KR-044)
                    u += q[sl, k, None] * phi[None, :, k]
                    v += q[sl, nm + k, None] * phi[None, :, k]
            x, y = xs[sl, None] + dx[None, :] + u, ys[sl, None] + dy[None, :] + v
            with np.errstate(invalid="ignore"):
                ok = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (y >= 0.0) & (x <= w - 1.0) & (y <= h - 1.0)
            cx = np.floor(np.where(ok, x, 0.0)).astype(np.int64)
            cy = np.floor(np.where(ok, y, 0.0)).astype(np.int64)
            on |= ok & maps[1][cy, cx]
        out[sl] = on.mean(axis=1)
    return out


def _centres(xs, ys) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(xs, dtype=np.float64).reshape(-1), np.asarray(ys, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(x == np.floor(x))
                                  and np.all(y == np.floor(y))):
        raise ValueError("subset centres must be two arrays of one length of integer pixels (non-integer points: "
                         "not in this build)")
    return x.astype(np.int64), y.astype(np.int64)


def _map(m, name: str) -> np.ndarray | None:
    if m is None:
        return None
    a = np.asarray(m)
    if a.dtype != np.bool_ or a.ndim != 2:
        raise ValueError(f"the {name} saturation map must be a 2-D bool image, got {a.dtype} {a.shape}")
    return a


def _footprint_hits(near: np.ndarray, geometry: SubsetGeometry, xs, ys) -> np.ndarray:
    """bool per centre: a footprint pixel inside the image lies on `near` (row runs over a per-row prefix sum)."""
    h, w = near.shape
    prefix = np.zeros((h, w + 1), dtype=np.int64)
    np.cumsum(near, axis=1, out=prefix[:, 1:])
    out = np.zeros(xs.size, bool)
    for dy, lo, hi in geometry.row_runs:
        rows = ys + dy
        ok = (rows >= 0) & (rows < h)
        r = np.clip(rows, 0, h - 1)
        a, b = np.clip(xs + lo, 0, w), np.clip(xs + hi + 1, 0, w)
        out |= ok & (prefix[r, b] > prefix[r, a])
    return out


def _warped_hits(near: np.ndarray, geometry: SubsetGeometry, xs, ys, warp, block: int = 2048) -> np.ndarray:
    """bool per centre: the floor pixel of a warped footprint position inside the image lies on `near`."""
    h, w = near.shape
    dx, dy = geometry.dx.astype(np.float64), geometry.dy.astype(np.float64)
    out = np.zeros(xs.size, bool)
    if warp is None:
        return _footprint_hits(near, geometry, xs, ys)
    params, basis = warp
    params = np.asarray(params, dtype=np.float64)
    if params.shape != (xs.size, basis.n_params):
        raise ValueError(f"the warp parameters must have shape ({xs.size}, {basis.n_params}) ({basis.family}), "
                         f"got {params.shape}")
    phi = geometry.shape_table(basis)                              # (N, n_mono) at xi = dx / s, eta = dy / s
    order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
    q = params * geometry.scale ** order                           # true derivatives -> scaled parameters (px)
    nm = basis.n_mono
    for start in range(0, xs.size, block):
        sl = slice(start, start + block)
        u = np.zeros((q[sl].shape[0], dx.size))
        v = np.zeros_like(u)
        for k in range(nm):                                        # one fixed summation order (KR-044)
            u += q[sl, k, None] * phi[None, :, k]
            v += q[sl, nm + k, None] * phi[None, :, k]
        x = xs[sl, None] + dx[None, :] + u
        y = ys[sl, None] + dy[None, :] + v
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (y >= 0.0) & (x <= w - 1.0) & (y <= h - 1.0)
        cx = np.floor(np.where(ok, x, 0.0)).astype(np.int64)
        cy = np.floor(np.where(ok, y, 0.0)).astype(np.int64)
        out[sl] = np.any(ok & near[cy, cx], axis=1)
    return out


# ------------------------------------------------------------------ kdic.solve_points (track M's S6 hook)
def _union(a, b) -> np.ndarray | None:
    if a is None or b is None:
        return None if a is None and b is None else np.asarray(b if a is None else a) != 0
    return (np.asarray(a) != 0) | (np.asarray(b) != 0)


def judge(xs, ys, geometry: SubsetGeometry, maps, clips, warp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(masked, flagged, share) of the D-166e rule at the points: share, the share of subset pixels that are saturated
    (the saturation `maps`) or left out (the `clips`: clipped pixels and their reach, `ImagePair.ref_clip`,
    `cur_clip`), by `pixel_share`; flagged, the subset holds such a pixel (`saturated_points` on the same union, margin
    0), or is masked; masked, fewer than MIN_USABLE_SHARE of its pixels are off the clips. maps, clips: (reference,
    current) pairs, each a 2-D image or None; warp: (params, basis) as `saturated_points` takes it."""
    maps, clips = tuple(maps), tuple(clips)
    union = tuple(_union(m, c) for m, c in zip(maps, clips))
    share = pixel_share(xs, ys, geometry, *union, warp=warp)
    if union[0] is None and union[1] is None:
        flagged = np.zeros(share.shape, bool)
    else:
        flagged = np.asarray(saturated_points(xs, ys, geometry, *union, 0, warp=warp), dtype=bool)
    masked = 1.0 - pixel_share(xs, ys, geometry, *clips, warp=warp) < MIN_USABLE_SHARE
    return masked, flagged | masked, share


def saturation_status(status, maps, settings, geometry: SubsetGeometry, basis: Basis, xs, ys, q, zncc,
                      clips=(None, None), profile=None) -> tuple[np.ndarray, np.ndarray]:
    """(status, flagged) for `kdic.solve_points`, as `core.frame_hooks.after_dense` judges the field path (`judge`):
    MASKED where fewer than MIN_USABLE_SHARE of the subset's pixels are off the clip maps, whatever the solver
    status; flagged, every point whose subset touches a pixel of the saturation maps (`core.pair_prep.
    saturation_maps`), MASKED or kept (D-166e). q: the solver's scaled parameters (n, n_p); zncc: its ZNCC, NaN where
    the point was never evaluated, whose parameters then map nowhere (S7's `PairSolver.solve`). `settings` is kept
    for the callers' signature (the margin no longer applies to saturated pixels). profile: the run's (None: the one
    default); under the strict profile the rule is 998e21cb's (D-75c, rule 7: MASKED where a footprint plus the
    exclusion margin of `settings` touches a saturated pixel, flagged exactly there; FIX-GATE, ruling 240 D1)."""
    status = np.asarray(status)
    order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)
    evaluated = np.isfinite(np.asarray(zncc, dtype=np.float64))
    params = np.where(evaluated[:, None], np.asarray(q, dtype=np.float64), np.nan) / geometry.scale ** order
    if not robust_profile.is_robust(profile):
        margin = exclusion_margin(settings.interpolant.degree, load_w_max().w_max)
        hit = saturated_points(xs, ys, geometry, maps[0], maps[1], margin, warp=(params, basis))
        return np.where(hit, np.int8(Status.MASKED), status).astype(status.dtype), hit
    masked, flagged, _ = judge(xs, ys, geometry, maps, clips, (params, basis))
    return np.where(masked, np.int8(Status.MASKED), status).astype(status.dtype), flagged


def flag_saturated(result, hit: np.ndarray):
    """`kdic.solve_points`'s result with flag SATURATED at the flagged points (`saturation_status`), its
    `result_digest` taken over the reported arrays with the flags (as the field path's); the result itself when no
    point is flagged (S6's result, which carries no flags)."""
    hit = np.asarray(hit, dtype=bool)
    if not hit.any():
        return result
    from kdic.core.field import REPORTED    # noqa: PLC0415  (field imports the frame loop, which imports this)
    from kdic.io.schema import result_digest  # noqa: PLC0415
    flags = np.where(hit, np.uint16(Flag.SATURATED), np.uint16(0))[None, :].astype(np.uint16)
    out = dataclasses.replace(result, flags=flags)
    present = {k: getattr(out, k) for k in REPORTED if getattr(out, k, None) is not None}
    return dataclasses.replace(out, blocks={**out.blocks, "result_digest": result_digest(present)})
