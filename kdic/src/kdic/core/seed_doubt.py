"""A seed that only the noise rule refuses is kept, marked SEED_DOUBTFUL (TRAIN8 unit T8-SEED item (c); D-166,
D-167b; KR-011, KR-042).

Provenance: written by the TRAIN8 unit T8-SEED builder from plans/train8/TRAIN8_PLAN.md 2.2, the author's decision
D-167b ("a match that correlates well and agrees with its neighbours but is noisier than camera noise explains is
kept with a doubtful mark and a larger error bar") and R8-DATA's measurements (specification level). No third-party
code.

Why. The acceptance compares a subset's ZNSSD with what the camera noise predicts (ARCH 6.1). On 11 Nov 2026 the
dog-bone's large steps gave seeds at ZNCC 0.98 whose ZNSSD was 4 to 40 times that prediction (limit 1.83): the
specimen stretched and the glare changed between two photos, which is not sensor noise. Every seed was refused, the
frame had no point, and the chain ended (KR-042).

What. Only with `Seeding.rescue.doubtful_zncc_min` set (off by default, so the default settings never keep such a
seed), and only when a component has no seed the solver accepted at all. `doubtful` then examines the failed attempts
whose ZNCC is at least that minimum and whose match was not ambiguous, best ZNCC first (at most DOUBT_CHECKS), and
keeps the first that passes every test:
1. solved again from its own warp, the solver converges and the only refusal is the noise rule (`noise_only`);
2. the whole-image search with the reference window under the seed's own refined shape lands on the seed (within
   `agree_px`) and is unique there (KR-216's ratio);
3. at least `agree_windows` of the four neighbouring windows (one window width away in +x, -x, +y, -y; inside the
   image and the ROI), searched over the whole image under the same shape, land within `agree_px` px of where the
   seed's warp sends them (`agreeing`): a look-alike that stands alone is refused;
4. no second place also passes, by the acceptance or by test 1, more than S // 2 px away.
The kept seed is a `seed_stretch.RescuedSeed` with doubtful = True; it is not refused, so the guide grows from it.

A pair with a doubtful seed is then judged the same way (`lenient`): in the components that seed starts, a guide node
or point the solver converged and only the noise rule refused is kept when its ZNCC is at least the minimum. Its
status is CONVERGED, and its stated uncertainty is the noise prediction scaled by sqrt(znssd_ratio) (the covariance
by znssd_ratio): the residual it really left, not the residual the camera noise predicts. That scaling treats the
extra residual as white noise, which a change of light is not: on a rendered 15 % step with a 10 % smooth light
change it covered 81 % of the errors at 3 sigma. So `widened` also measures the field's own point-to-point scatter
(`scatter`: each point against the plane through the points one to two subset widths away, whose subsets share no
pixel with it; 1.4826 x the median absolute deviation) and a kept point states at least that. Every reached point
of such a component carries Flag.SEED_DOUBTFUL (`core.dense`), whether it passed the noise rule itself or not, so
nothing that descends from a doubtful seed is presented as good. Points of other components are judged as before.

In a chained reference a frame's total displacement is its reference frame's plus the increment, so the mark is
carried: SEED_DOUBTFUL is one of `status.CHAIN_FLAGS`, which `core.reference.chain_marks` keeps on a point for the
rest of its chain, until it is measured again against image 0 (`core.recover`, rule (3), which resets a point's
marks). (T8-SEED's own carry of its one bit, `inherit`, was replaced by that register-wide one at the merge, unit
MERGE3A.)

Beside clipped pixels (TRAIN9 G22c, lead ruling 282 (b); robust profile only). Every guide and dense solve takes its
solver through `lenient`, so `lenient` first gives it `clip_judged`'s view: on a pair whose current image has clipped
pixels the interpolation term of ZNSSD0 is `core.accept`'s smaller term of the two photos (see there). Without it a
clipped highlight inflated ZNSSD0, so a match bent by its halo was accepted and a kept noise-only point's factor
(its znssd_ratio, `keep`) stayed 1. The robust ladder's rungs take the same view (`robust.ladder.grow`).
"""
from __future__ import annotations

import dataclasses
import math
import weakref

import numpy as np
from scipy.spatial import cKDTree

from kdic.core import accept as acc
from kdic.core import seed_search as ss
from kdic.core import seed_stretch
from kdic.core.fieldtypes import Seed, SolvedBatch, raise_if_cancelled
from kdic.core.pairsolve import PairSolver
from kdic.status import Flag, Status

DOUBT_CHECKS = 4                                        # failed attempts examined per component, best ZNCC first [prop]
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))         # the neighbouring windows, in window widths
RING_POINTS = 6                                         # points a plane of `scatter` needs (3 unknowns) [prop]
SCATTER_POINTS = 20                                     # deviations a scatter estimate needs [prop]


def noise_only(batch: SolvedBatch, zncc_min: float) -> np.ndarray:
    """bool (n,): the solver converged, only the noise rule refused the subset, and its ZNCC is at least zncc_min."""
    with np.errstate(invalid="ignore"):
        return ((batch.exit_reason == Status.CONVERGED) & (batch.status == Status.REJECTED_NOISE)
                & (batch.zncc >= zncc_min))


def _sent(at: tuple[int, int], q: np.ndarray, f: np.ndarray, where: tuple[int, int]) -> tuple[float, float]:
    """Where the warp q at node `at` (shape f) sends the reference point `where`."""
    dx, dy = float(where[0] - at[0]), float(where[1] - at[1])
    return (where[0] + float(q[0]) + (f[0, 0] - 1.0) * dx + f[0, 1] * dy,
            where[1] + float(q[3]) + f[1, 0] * dx + (f[1, 1] - 1.0) * dy)


def _lands(ctx, at, q, f, where, agree_px: float, cancel) -> tuple[bool, ss.Match]:
    """(the window centred at `where`, searched over the whole image under the shape f, lands within agree_px of
    where the seed's warp sends it; its match)."""
    solver = ctx.solver
    match, _ = seed_stretch.search(ctx.image, solver.pair.reference, where[0], where[1], ctx.window, (f,),
                                   degree=solver.pair.degree, cancel=cancel)
    px, py = _sent(at, q, f, where)
    return match.zncc > 0 and max(abs(match.x - px), abs(match.y - py)) <= agree_px, match


def agreeing(ctx, at: tuple[int, int], q, rescue, cancel=None) -> int:
    """How many of the four neighbouring windows of node `at` land where its warp q sends them (module docstring,
    test 3). A window that leaves the image, or whose centre lies outside the ROI, is not counted."""
    solver = ctx.solver
    q = np.asarray(q, dtype=np.float64)
    f = seed_stretch.shape_of(q, solver.geometry.scale)
    h, w = np.shape(solver.pair.current)
    half, roi, n = ctx.window // 2, solver.roi_mask, 0
    for ox, oy in NEIGHBOURS:
        cx, cy = at[0] + ox * ctx.window, at[1] + oy * ctx.window
        if not (half <= cx < w - half and half <= cy < h - half) or (roi is not None and not roi[cy, cx]):
            continue
        n += int(_lands(ctx, at, q, f, (cx, cy), rescue.agree_px, cancel)[0])
    return n


def _examine(ctx, nodes, failed: Seed, rescue, cancel) -> Seed | None:
    """The doubtful seed of one failed attempt, or None when a test of the module docstring fails."""
    from kdic.core import seed  # noqa: PLC0415  (core.seed imports this module)
    solver, zmin = ctx.solver, rescue.doubtful_zncc_min
    at = (int(nodes.xs[failed.node]), int(nodes.ys[failed.node]))
    raise_if_cancelled(cancel)
    batch = solver.solve(np.array([float(at[0])]), np.array([float(at[1])]), np.asarray(failed.q)[None, :], guide=True)
    if not bool(noise_only(batch, zmin)[0]):                                       # test 1
        return None
    q, scale = np.asarray(batch.q[0], dtype=np.float64), solver.geometry.scale
    f = seed_stretch.shape_of(q, scale)
    if not (np.all(np.isfinite(f)) and np.linalg.det(f) > 0):
        return None
    centre = seed._centre(ctx, *at)
    lands, match = _lands(ctx, at, q, f, centre, rescue.agree_px, cancel)          # test 2
    if not lands or match.uniqueness < ctx.flag:
        return None
    if agreeing(ctx, at, q, rescue, cancel) < rescue.agree_windows:                # test 3
        return None
    if seed_stretch.second_match(ctx, at, centre, q, match.second, f, cancel,     # test 4
                                 passes=lambda b: b.accepted | noise_only(b, zmin)) is not None:
        return None
    angle = ss.warp_angle_deg(q, scale)
    return seed_stretch.RescuedSeed(
        failed.node, q, float(batch.zncc[0]), match.uniqueness, failed.angle_deg if math.isnan(angle) else angle,
        failed.method, failed.component, False, False, trial=getattr(failed, "trial", ()),
        predicted=getattr(failed, "predicted", False), doubtful=True)


def doubtful(ctx, nodes, failed, cancel=None) -> Seed | None:
    """The doubtful seed of a component whose attempts `failed` (Seeds the solver did not accept, in attempt order)
    all failed, or None (module docstring). None without `Seeding.rescue.doubtful_zncc_min`."""
    rescue = ctx.seeding.rescue
    if rescue is None or rescue.doubtful_zncc_min is None:
        return None
    able = [s for s in failed if s.node >= 0 and not s.ambiguous and math.isfinite(s.zncc)
            and s.zncc >= rescue.doubtful_zncc_min and np.all(np.isfinite(s.q))]
    for s in sorted(able, key=lambda s: -s.zncc)[:DOUBT_CHECKS]:          # a stable sort: ties keep the attempt order
        kept = _examine(ctx, nodes, s, rescue, cancel)
        if kept is not None:
            return kept
    return None


# ------------------------------------------------------------------ the pair of a doubtful seed
def keep(batch: SolvedBatch, zncc_min: float, where=None) -> SolvedBatch:
    """`batch` with its `noise_only` subsets (those of `where`, bool (n,), when given) kept: status CONVERGED, sigma_u
    and sigma_v scaled by sqrt(znssd_ratio), cov_uv and the WG block by znssd_ratio (a ratio that is not above 1, or
    not finite, scales nothing). The same batch when there is none."""
    kept = noise_only(batch, zncc_min) if where is None else noise_only(batch, zncc_min) & np.asarray(where, bool)
    if not kept.any():
        return batch
    status = np.array(batch.status)
    status[kept] = Status.CONVERGED
    with np.errstate(invalid="ignore"):
        factor = np.where(kept & (batch.znssd_ratio > 1.0), batch.znssd_ratio, 1.0)
    root = np.sqrt(factor)
    return dataclasses.replace(batch, status=status, sigma_u=batch.sigma_u * root, sigma_v=batch.sigma_v * root,
                               cov_uv=batch.cov_uv * factor, gradient_cov=batch.gradient_cov * factor[:, None, None])


class Lenient:
    """A pair solver as the components of a doubtful seed see it: every attribute is the solver's own, and `solve`
    keeps the subsets centred on `mask` (bool (H, W)) that only the noise rule refused (`keep`). kept_at (H, W)
    bool: the centres of the subsets a solve kept."""

    def __init__(self, solver, zncc_min: float, mask: np.ndarray) -> None:
        self._solver, self._zncc_min, self._mask = solver, float(zncc_min), mask
        self.kept_at = np.zeros(mask.shape, dtype=bool)

    def __getattr__(self, name):
        return getattr(self._solver, name)

    def solve(self, xs, ys, q0, *, guide=False, uncertainty=False) -> SolvedBatch:
        batch = self._solver.solve(xs, ys, q0, guide=guide, uncertainty=uncertainty)
        iy, ix = batch.ys.astype(np.int64), batch.xs.astype(np.int64)
        out = keep(batch, self._zncc_min, self._mask[iy, ix])
        self.kept_at[iy, ix] = out.status != batch.status
        return out


def scatter(xs, ys, values, size: int) -> float:
    """The point-to-point scatter (px) of one displacement component over the points (xs, ys): each point's
    deviation from the plane fitted to the points between one and two subset widths `size` away (Chebyshev distance
    at least `size`: their subsets share no pixel with its own, so their errors are independent of it), then
    1.4826 x the median absolute deviation. NaN with fewer than SCATTER_POINTS deviations. A real curvature of the
    field over two subset widths adds to it, which only makes the stated uncertainty larger."""
    pts = np.column_stack([np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)])
    values = np.asarray(values, dtype=np.float64)
    dev = []
    for i, near in enumerate(cKDTree(pts).query_ball_point(pts, 2.0 * size) if pts.shape[0] else ()):
        near = np.asarray(sorted(near), dtype=np.int64)
        off = pts[near] - pts[i]
        ring = np.abs(off).max(axis=1) >= size
        if np.count_nonzero(ring) < RING_POINTS:
            continue
        a = np.column_stack([np.ones(np.count_nonzero(ring)), off[ring]])
        coef, _, rank, _ = np.linalg.lstsq(a, values[near[ring]], rcond=None)
        if rank == 3:
            dev.append(values[i] - coef[0])
    if len(dev) < SCATTER_POINTS:
        return math.nan
    dev = np.asarray(dev)
    return float(1.4826 * np.median(np.abs(dev - np.median(dev))))


def widened(solver, batch: SolvedBatch, comp) -> SolvedBatch:
    """The dense solution `batch` (components `comp`) of a `Lenient` solver with the kept points' sigma_u and
    sigma_v raised to the scatter of their component's field (module docstring); `batch` itself for any other solver
    or when nothing was kept."""
    kept_at = getattr(solver, "kept_at", None)
    if kept_at is None:
        return batch
    ok = np.asarray(batch.status) == Status.CONVERGED
    kept = ok & kept_at[batch.ys.astype(np.int64), batch.xs.astype(np.int64)]
    if not kept.any():
        return batch
    m = solver.basis.n_mono
    sigma = {"sigma_u": np.array(batch.sigma_u), "sigma_v": np.array(batch.sigma_v)}
    for c in np.unique(np.asarray(comp)[kept]):
        sel = ok & (np.asarray(comp) == c)
        for name, column in (("sigma_u", 0), ("sigma_v", m)):
            s = scatter(batch.xs[sel], batch.ys[sel], batch.params[sel, column], int(solver.geometry.size))
            if math.isfinite(s):
                mine = kept & sel
                sigma[name][mine] = np.fmax(sigma[name][mine], s)
    return dataclasses.replace(batch, **sigma)


def marked(seeds, comp) -> np.ndarray:
    """bool (n,): the entries of `comp` (ROI component per point or node) that a doubtful seed of `seeds` starts."""
    mine = [s.component for s in seeds if getattr(s, "doubtful", False)]
    return np.isin(np.asarray(comp), mine) if mine else np.zeros(np.shape(comp), dtype=bool)


def flagged(seeds, comp) -> np.ndarray:
    """bool (n,): the entries of `comp` whose seed's place is in doubt, so that every reached point there carries
    SEED_DOUBTFUL (`core.dense`): a doubtful seed (item (c), `marked`), a rescued seed after an ordinary search that
    gave only ambiguous seeds (`seed_stretch.after`) and a seed from the tracked points after an ambiguous search
    (`core.seed_track`, T8-NS). Only the first makes its components lenient (`lenient`): the order of the two keep
    rules (unit MERGE3A) is that a component started by a doubtful seed is this module's (SEED_DOUBTFUL, its own
    sigma), and a REJECTED_NOISE point elsewhere is RQ5 (d)'s and RQ8's rung 5's (KEPT_LOW_QUALITY), which run after
    the dense solve; a point both reach carries both bits and the larger sigma."""
    mine = [s.component for s in seeds if not s.refused and (
        getattr(s, "doubtful", False) or getattr(s, "after_ambiguous", False) or s.method == "track")]
    return np.isin(np.asarray(comp), mine) if mine else np.zeros(np.shape(comp), dtype=bool)


@dataclasses.dataclass(frozen=True, eq=False)
class ClipJudged(PairSolver):
    """A `PairSolver` whose interpolation term of ZNSSD0 is `core.accept`'s rule beside clipped pixels (G22c): the
    smaller of the current image's term (the solver's own gather) and the reference image's (`_ref_interp`, the
    `accept.reference_table` of the pair). Every other field and step is the solver's own (the same arrays)."""

    _ref_interp: np.ndarray | None = dataclasses.field(default=None, repr=False)

    def _interpolation_variance(self, xs, ys, u, v, solved) -> np.ndarray:
        out = super()._interpolation_variance(xs, ys, u, v, solved)
        return np.fmin(out, acc.reference_interpolation_variance(self._ref_interp, self.geometry, xs, ys, solved))


_REFERENCE_TABLES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()   # PairSolver -> its reference table


def clip_judged(solver):
    """`solver` with G22c's rule (`ClipJudged`) when it is a plain `PairSolver` of a pair whose current image has
    clipped pixels and a noise model (`accept.clip_judged`: the robust profile only), or a view that keeps such a
    solver as `_solver` (`guide.Predicted`, this module's `Lenient`), then a copy of the view over the judged solver;
    `solver` itself otherwise (the strict profile, a robust pair without clipped pixels, adaptive subsets)."""
    if type(solver) is PairSolver:
        if solver._interp_table is None or not acc.clip_judged(solver.pair):
            return solver
        table = _REFERENCE_TABLES.get(solver)
        if table is None:                                  # once per pair solver (its guide, dense and ladder solves)
            table = _REFERENCE_TABLES[solver] = acc.reference_table(solver.pair, solver._model)
            table.setflags(write=False)
        own = {f.name: getattr(solver, f.name) for f in dataclasses.fields(PairSolver)}
        return ClipJudged(**own, _ref_interp=table)
    inner = getattr(solver, "__dict__", {}).get("_solver")
    judged = inner if inner is None else clip_judged(inner)
    if judged is inner:
        return solver
    view = object.__new__(type(solver))                # no __init__, no __getattr__: the view's own state, copied
    vars(view).update(vars(solver), _solver=judged)
    return view


def lenient(solver, seeds, settings, xs, ys, comp):
    """The solver for a guide or a dense solve at centres (xs, ys) of components `comp`: `solver` with G22c's rule
    (`clip_judged`), and that unless a seed of `seeds` is doubtful, else its `Lenient` view over those seeds'
    components (module docstring)."""
    solver = clip_judged(solver)
    hit = marked(seeds, comp)
    if not hit.any():
        return solver
    mask = np.zeros(solver.shape, dtype=bool)
    mask[np.asarray(ys, dtype=np.int64)[hit], np.asarray(xs, dtype=np.int64)[hit]] = True
    return Lenient(solver, settings.seeding.rescue.doubtful_zncc_min, mask)


def note(frame: int, seeds) -> str | None:
    """The frame's sentence(s) for the seeds the rescue found (labels["warnings"]), None when there is none."""
    out = []
    for s in seeds:
        where = f"frame {frame}, ROI component {s.component}"
        if getattr(s, "doubtful", False):
            out.append(f"{where}: the seed was kept although the noise rule refused it (ZNCC {s.zncc:.3g}, uniqueness "
                       f"{s.uniqueness:.3g}; its neighbouring windows agree with its warp), so every point of this "
                       "component carries SEED_DOUBTFUL in this frame and in every later frame solved against it (a "
                       "chained reference), and a point kept the same way states its sigma scaled by "
                       "sqrt(znssd_ratio) (D-167b); check this frame's field before using it")
        elif getattr(s, "after_ambiguous", False):
            out.append(f"{where}: the ordinary seed search found only ambiguous seeds (a repeating pattern: several "
                       "places fit as well); this seed was found with a trial stretch and is unique there, but which "
                       "place is right stays unknown (lead ruling 11), so every point of this component carries "
                       "SEED_DOUBTFUL; check this frame's field before using it")
        elif getattr(s, "trial", ()) and not s.refused:
            how = ("the shape predicted from the previous increment" if s.predicted else
                   "a trial stretch of the search window")
            out.append(f"{where}: the ordinary seed search found no seed; this seed was found with {how} and passed "
                       "the same acceptance (Seeding.rescue)")
    return "; ".join(out) or None


def with_note(base):
    """`base` (core.seed_lattice.neighbour_note) with the rescue's sentence joined to its own."""
    def neighbour_note(frame, seen, nodes, seeding, seeds):
        parts = [p for p in (base(frame, seen, nodes, seeding, seeds), note(frame, seeds)) if p]
        return "; ".join(parts) or None
    return neighbour_note
