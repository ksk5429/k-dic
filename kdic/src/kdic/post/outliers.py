"""Outlier marking on a displacement field: the normalised median test (RQ6 (b); D-166, D-166e).

Provenance: written by the TRAIN8 RQ6 builder from D-166 to D-166e and from the published test, J. Westerweel and
F. Scarano, "Universal outlier detection for PIV data", Experiments in Fluids 39 (2005) 1096-1100 (the statistic,
the threshold of about 2 and the fluctuation level 0.1 px are theirs; the paper as recalled by the builder, not a
checked copy: the lead may ask for the reference to be verified); no oracle or third-party code.

A point is marked OUTLIER (`post.quality.PostFlag`) and nothing else happens to it: its value stays in every array
and export, it is shown with its mark, and by default it enters no strain fit (`metrology.strain_robust`).

The test, per frame and per component (u, then v; the larger ratio decides):
- classic (`detrend="none"`): r = |c - med(n_i)| / (med|n_i - med(n_i)| + eps), c the centre value and n_i its
  neighbours' in the (2 radius + 1)^2 square;
- default (`detrend="plane"`): the least-squares plane through the neighbours is removed first. With e_0 the
  centre's residual against the plane's value at the centre and e_i the neighbours' residuals,
  r = (|e_0| / sqrt(1 + h_0)) / (med(|e_i| / sqrt(1 - h_i)) + eps), h the leverages of the fit (h_0 = a_0' M^-1 a_0
  for the centre, which is not in the fit), so that every residual is on the scale of one point's noise whatever
  the shape of the neighbourhood. On a complete neighbourhood of an affine field both forms agree that nothing is
  an outlier; beside a hole the classic form mistakes a strain gradient for one (15 % strain at step 11 px moves a
  neighbour by 1.65 px), and the default does not.
A point is an outlier when r > `threshold`. A verdict needs `min_neighbours` neighbours with a value. For the plane
form the default is 5 [num]: with 5 or more neighbours in the 3 x 3 ring, one grossly wrong neighbour cannot get a
healthy centre marked (every subset is enumerated in test_rq6_outliers.py; the largest ratio it can cause is about
1.34), while with 4 it can (4 is accepted when asked for, and is not the default for that reason).
The wider ring (TRAIN8 fix unit FIX-STRAIN, review RQ6R B1): a point the 3 x 3 ring could not judge (a lattice
corner has 3 neighbours, a point on the rim of a hole often 4 or fewer) is judged once more, with the same statistic,
threshold and minimum, on the (2 radius + 3)^2 square, against the neighbours not marked by then (`wider=True`, the
default). Without it a gross value at a lattice corner had no verdict, kept weight 1 and entered the complete strain
window of a node two steps in with no flag (du/dx +109 %, RQ6R's probe). A point with too few neighbours on both
rings is OUTLIER_UNTESTED: no verdict, value kept; the robust strain takes it as a doubtful input
(`post.robust_fields`).
Passes: neighbours marked in the pass before are left out of the next one, so a gross outlier cannot hide a smaller
one beside it; a point keeps the verdict of the last pass in which it could be tested. A block of wrong values
wider than the neighbourhood agrees with itself and is not found by any local test.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from kdic.post.quality import PostFlag, measured_points

THRESHOLD = 2.0                  # [lit] Westerweel and Scarano 2005
EPS_PX = 0.1                     # [lit] the same paper's acceptable fluctuation level, px
RADIUS = 1                       # the 3 x 3 neighbourhood
MIN_NEIGHBOURS = 5               # [num] the default of the plane form (module docstring)
MIN_NEIGHBOURS_PLANE_LEAST = 4   # a plane has 3 unknowns: 4 leave one residual; accepted when asked for, not safe
MIN_NEIGHBOURS_CLASSIC = 3
PASSES = 3                       # [prop] at most this many passes; stops when no verdict changes
_LEVERAGE_EPS = 1e-9
STATEMENT = ("normalised median test; an OUTLIER point is kept with its value and its flag, shown and exported, "
             "never deleted, and by default enters no strain fit")


@dataclass(frozen=True, eq=False)
class OutlierGrid:
    """Per node (and frame): `ratio` (NaN without a verdict), `outlier`, `tested`, `n_neighbours` (with a value,
    first pass) and `post_flags` (OUTLIER, OUTLIER_UNTESTED)."""

    ratio: np.ndarray
    outlier: np.ndarray
    tested: np.ndarray
    n_neighbours: np.ndarray
    post_flags: np.ndarray
    parameters: dict


@dataclass(frozen=True, eq=False)
class OutlierResult:
    """The (F, P) form of `OutlierGrid` for a `DisplacementResult`, with `document` for metadata."""

    ratio: np.ndarray
    outlier: np.ndarray
    tested: np.ndarray
    post_flags: np.ndarray
    document: dict


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _check(threshold, eps_px, radius, min_neighbours, detrend, passes) -> None:
    if detrend not in ("plane", "none"):
        raise ValueError(f"detrend must be 'plane' or 'none', got {detrend!r}")
    least = MIN_NEIGHBOURS_PLANE_LEAST if detrend == "plane" else MIN_NEIGHBOURS_CLASSIC
    for name, value, ok in (("threshold", threshold, threshold > 0), ("eps_px", eps_px, eps_px >= 0),
                            ("radius", radius, isinstance(radius, (int, np.integer)) and radius >= 1),
                            ("passes", passes, isinstance(passes, (int, np.integer)) and passes >= 1),
                            ("min_neighbours", min_neighbours, isinstance(min_neighbours, (int, np.integer))
                             and min_neighbours >= least)):
        if not ok:
            raise ValueError(f"{name} = {value!r} is outside its range (threshold > 0, eps_px >= 0, radius >= 1, "
                             f"passes >= 1, min_neighbours >= {least} for detrend {detrend!r})")


def _shifted(a: np.ndarray, radius: int, fill) -> np.ndarray:
    """(K, ny, nx): the neighbours of every node, K = (2 radius + 1)^2 - 1, `fill` outside the grid."""
    ny, nx = a.shape
    pad = np.pad(a, radius, constant_values=fill)
    return np.stack([pad[radius + dy:radius + dy + ny, radius + dx:radius + dx + nx]
                     for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if (dx, dy) != (0, 0)])


def _offsets(radius: int) -> tuple[np.ndarray, np.ndarray]:
    d = [(dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1) if (dx, dy) != (0, 0)]
    return np.array([p[0] for p in d], float), np.array([p[1] for p in d], float)


def _nanmedian(a: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # an all-NaN column gives NaN, which is wanted
        return np.nanmedian(a, axis=0)


def _classic(c, nb, nb_ok, eps):
    vals = np.where(nb_ok, nb, np.nan)
    med = _nanmedian(vals)
    return np.abs(c - med) / (_nanmedian(np.abs(vals - med)) + eps)


def _plane(c, nb, nb_ok, sel, minv, dx, dy, eps):
    """The studentised ratio at the nodes `sel` (R of them; `minv` (R, 3, 3) their inverse normal matrices)."""
    ok = nb_ok[:, sel].astype(float)                               # (K, R)
    val = np.where(nb_ok[:, sel], nb[:, sel], 0.0)
    a = np.stack([np.ones_like(dx), dx, dy], axis=1)               # (K, 3)
    rhs = np.einsum("kr,kc->rc", ok * val, a)                      # (R, 3)
    beta = np.einsum("rcd,rd->rc", minv, rhs)
    resid = val - np.einsum("kc,rc->kr", a, beta)
    lever = 1.0 - np.einsum("kc,rcd,kd->kr", a, minv, a)
    use = (ok > 0) & (lever > _LEVERAGE_EPS)
    with np.errstate(all="ignore"):
        scaled = np.where(use, np.abs(resid) / np.sqrt(np.where(use, lever, 1.0)), np.nan)
    e0 = np.abs(c[sel] - beta[:, 0]) / np.sqrt(1.0 + minv[:, 0, 0])
    return e0 / (_nanmedian(scaled) + eps)


def _pass(u, v, ok, nb_ok2d, radius, min_neighbours, detrend, eps):
    """(ratio, tested, n) of one frame: `ok` the nodes with a value, `nb_ok2d` those that may serve as neighbours."""
    nb_ok = _shifted(nb_ok2d, radius, False)
    n = nb_ok.sum(axis=0)
    tested = ok & (n >= min_neighbours)
    ratio = np.full(u.shape, np.nan)
    nbs = [_shifted(np.where(nb_ok2d, f, 0.0), radius, 0.0) for f in (u, v)]
    if detrend == "none":
        with np.errstate(all="ignore"):
            r = np.fmax(_classic(u, nbs[0], nb_ok, eps), _classic(v, nbs[1], nb_ok, eps))
        ratio[tested] = r[tested]
        return ratio, tested, n
    dx, dy = _offsets(radius)
    a = np.stack([np.ones_like(dx), dx, dy], axis=1)
    m = np.einsum("kij,kc,kd->ijcd", nb_ok.astype(float), a, a)
    det = np.linalg.det(m)
    tested &= det > 0.5              # integer offsets: a rank-3 normal matrix has an integer determinant >= 1
    if tested.any():
        minv = np.linalg.inv(m[tested])
        ratio[tested] = np.fmax(_plane(u, nbs[0], nb_ok, tested, minv, dx, dy, eps),
                                _plane(v, nbs[1], nb_ok, tested, minv, dx, dy, eps))
    return ratio, tested, n


def _frame(u, v, ok, threshold, eps, radius, min_neighbours, detrend, passes, wider):
    ratio = np.full(ok.shape, np.nan)
    tested = np.zeros(ok.shape, bool)
    flagged = np.zeros(ok.shape, bool)
    n_first = None
    for _ in range(passes):
        r, t, n = _pass(u, v, ok, ok & ~flagged, radius, min_neighbours, detrend, eps)
        n_first = n if n_first is None else n_first
        new = np.where(t, r > threshold, flagged)          # untestable now: the earlier verdict stands
        ratio = np.where(t, r, ratio)
        tested |= t
        if np.array_equal(new, flagged):                   # no verdict changed: done
            break
        flagged = new
    if wider and not tested[ok].all():                     # the wider ring, for the points still without a verdict
        r, t, _ = _pass(u, v, ok, ok & ~flagged, radius + 1, min_neighbours, detrend, eps)
        extra = t & ~tested
        flagged = flagged | (extra & (r > threshold))
        ratio = np.where(extra, r, ratio)
        tested = tested | extra
    return ratio, flagged, tested, n_first


def normalised_median(u, v, ok, *, threshold: float = THRESHOLD, eps_px: float = EPS_PX, radius: int = RADIUS,
                      min_neighbours: int | None = None, detrend: str = "plane", passes: int = PASSES,
                      wider: bool = True) -> OutlierGrid:
    """The test on lattice arrays (ny, nx) or (F, ny, nx): `ok` marks the nodes with a measured value. Nothing is
    changed or removed; the verdicts come back as arrays. Frames are independent."""
    if min_neighbours is None:
        min_neighbours = MIN_NEIGHBOURS if detrend == "plane" else MIN_NEIGHBOURS_CLASSIC
    _check(threshold, eps_px, radius, min_neighbours, detrend, passes)
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    ok = np.asarray(ok, dtype=bool) & np.isfinite(u) & np.isfinite(v)
    if u.shape != v.shape or u.shape != ok.shape or u.ndim not in (2, 3):
        raise ValueError(f"u, v and ok must share one shape (ny, nx) or (F, ny, nx), got {u.shape}, {v.shape}, "
                         f"{ok.shape}")
    shape2 = u.shape[-2:]
    frames = [_frame(fu, fv, fo, threshold, eps_px, radius, min_neighbours, detrend, passes, wider)
              for fu, fv, fo in zip(u.reshape((-1,) + shape2), v.reshape((-1,) + shape2), ok.reshape((-1,) + shape2))]
    ratio, outlier, tested, n = (np.stack([f[k] for f in frames]).reshape(u.shape) for k in range(4))
    flags = np.where(outlier, int(PostFlag.OUTLIER), 0) | np.where(ok & ~tested, int(PostFlag.OUTLIER_UNTESTED), 0)
    params = {"test": "normalised median", "detrend": detrend, "threshold": float(threshold),
              "eps_px": float(eps_px), "radius": int(radius), "min_neighbours": int(min_neighbours),
              "passes": int(passes), "wider_radius": int(radius) + 1 if wider else None}
    return OutlierGrid(_ro(ratio), _ro(outlier), _ro(tested), _ro(n.astype(np.int16)), _ro(flags.astype(np.uint16)),
                       params)


def outliers_for_result(result, settings, **parameters) -> OutlierResult:
    """The test on a `DisplacementResult` whose points form the lattice or band of `settings` (row A7); a line or
    an explicit point list has no lattice neighbours and is left untested, with the reason in the document."""
    from kdic.metrology.strain import lattice_indices, to_grid  # noqa: PLC0415  (scipy loads with strain only)
    measured = measured_points(result)
    pts = settings.points
    shape = measured.shape
    doc = {"test": "normalised median", "statement": STATEMENT, "not_tested": None}
    if pts.kind not in ("lattice", "band") or (pts.kind == "band" and pts.spacing != 1 and pts.m > 0):
        why = (f"row A7 is a {pts.kind}: no lattice of one step in x and y, so no point has the neighbours the "
               "test needs; every measured point is OUTLIER_UNTESTED")
        flags = np.where(measured, int(PostFlag.OUTLIER_UNTESTED), 0).astype(np.uint16)
        counts = [{"outlier": 0, "tested": 0, "untested": int(m.sum())} for m in measured]
        return OutlierResult(_ro(np.full(shape, np.nan)), _ro(np.zeros(shape, bool)), _ro(np.zeros(shape, bool)),
                             _ro(flags), {**doc, "not_tested": why, "counts": counts})
    ix, iy, grid = lattice_indices(result.x, result.y, pts.spacing)
    put = lambda a: to_grid(a, ix, iy, grid)  # noqa: E731
    out = normalised_median(put(result.u), put(result.v), put(measured) > 0.5, **parameters)
    take = lambda a: a[..., iy, ix]  # noqa: E731
    outlier, tested = take(out.outlier), take(out.tested)
    counts = [{"outlier": int(o.sum()), "tested": int(t.sum()), "untested": int((m & ~t).sum())}
              for o, t, m in zip(outlier, tested, measured)]
    return OutlierResult(_ro(take(out.ratio)), _ro(outlier), _ro(tested), _ro(take(out.post_flags)),
                         {**doc, **out.parameters, "counts": counts})
