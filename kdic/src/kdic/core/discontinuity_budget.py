"""The realistic error budget of level-1 test (a), and the kept "jump" points (TRAIN8 unit T8-DISC; D-166b, D-167c).

Provenance: written by the T8-DISC builder from the author's D-166b ("i want k-dic to analyze and give results robustly
even if raw images are bad"), D-167c (points beside a crack, hole edge or jump "are shown and exported with a 'jump'
mark and stay out of strain"), TRAIN8_PLAN.md section 2.2 and the unit's own measurements on the 11 Nov 2026 open-hole
record (notes T8-DISC); no third-party code. Both options are off in the strict profile (`Discontinuity.budget` and
`Discontinuity.keep` are None), which is 998e21cb's rule to the bit; `robust` turns both on, and the robust profile
calls it (`kdic.robust.profile.engine_settings`, unit MERGE3A). Where it meets the fix round: a robust run that sets a
stated noise aside (`kdic.robust.noise_choice`, FIX-STATIC and FIX-SEED3) solves with a single-image noise estimate,
under which tests (a) and (b) are not run (ruling 103 (a)): the budget then reads "not applied: test (a) is not run"
and `keep` acts on test (c)'s flags alone; S6's acceptance never takes the budget (the lead's answer of 12 Nov 2026).

Why (item (a)). Test (a) of `core.discontinuity` compares a point's residual beyond a smooth warp with the sensor
noise alone: r_a = mean e'^2 / (s1 + s2 + s_i) against a chi-square quantile. On real photos an intact subset's
residual also holds interpolation error, shape mismatch and the change of light and glare between two photos. With a
single-image noise estimate tests (a) and (b) are not run (ruling 103 (a)), so this stays hidden; with a measured
noise floor they run, and on the open-hole record 442 of 4303 intact points exceeded test (a)'s bound in one pair
(r_a median 1.18, 95th percentile 2.74, bound 2.18).

The budget (item (b)). The reference population is the guide lattice, a function of the settings and the ROI only,
so rule 1 of plan S7b and KR-060 (a) hold as before (a point's flag does not depend on the other requested points)
and a line cut along a crack still has a two-dimensional reference. For every guide node with a converged solve,
accepted or refused as noise (the accepted ones alone have a ratio of at most k_acc by construction), r_n = mean e^2 /
(s1 + s2 + s_i), test (a)'s own form at the node (`node_ratios`). A node the guide never reached is solved here from
its nearest accepted node, as the dense solver starts a point: where the mismatch is everywhere the guide stops at
its first refused nodes (14 of 280 nodes solved on this unit's 0.08 px ripple) while the dense points are solved
from the few accepted ones, and a reference of 14 nodes is none. For a point p, over the nodes at Chebyshev distance
in [g, ceil(RADIUS_SUBSETS x S)] (never p's own nodes, those nearer than the lattice step g, whose subsets share most
of p's pixels and so its residual):

    factor(p) = max(median r_n + SPREAD_K x 1.4826 x MAD r_n, 1)

and test (a) fires when r_a > t_a x factor: its reference is (s1 + s2 + s_i) x factor, the sensor noise plus a budget
of (factor - 1) times it for interpolation and shape mismatch, estimated robustly from p's neighbours. A point with
fewer than MIN_NODES such nodes has factor 1: where there is no reference the strict test stands. A straight step
line holds about a quarter of the nodes of a neighbourhood of radius 2 S and two crossing lines under a half, so the
median stays with the intact nodes. Every value is a per-point function of the guide, so a batch split or a thread
count changes nothing (KR-044).

The kept points (item (c)). KR-024 gives a value to no status but CONVERGED (`result.DisplacementResult`), so under
`Discontinuity.keep` a flagged point, whose solve converged whatever S6's acceptance said, keeps its value with status
CONVERGED and Flag.JUMP (`mark`); its prior status and the test that fired stay in the diagnostics;
`status.STRAIN_EXCLUDED_FLAGS` keeps it out of every strain window; and its sigma grows by the jump's reach
(`jump_reach`), so the stated uncertainty covers a value fitted across a jump. In the chained references the point
stays alive and `core.reference.chain_marks` keeps the mark for the rest of its chain.
"""
from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from kdic.core import discontinuity_sides as sides_mod, residual
from kdic.status import Flag, Status

if TYPE_CHECKING:
    from kdic.core.discontinuity import GuidePredictors
    from kdic.core.fieldtypes import DenseSolution, Guide, SolvedBatch
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import AnalysisSettings

NEIGHBOURS = "neighbours"            # `Discontinuity.budget`
RADIUS_SUBSETS = 2.0                 # [prop] the neighbourhood's Chebyshev radius in subset sizes
SPREAD_K = 3.0                       # [prop] robust standard deviations of the neighbours' ratios above their median
MIN_NODES = 8                        # [prop] fewer neighbour nodes with a value: no budget (the sensor noise alone)
MAD_TO_SIGMA = 1.4826                # the normal distribution's standard deviation over its median absolute deviation
RULE = ("T8-DISC (D-166b): test (a) fires when r_a > t_a x factor, factor = max(median + SPREAD_K x 1.4826 x MAD, 1) "
        "of r_n = mean e^2 / (s1 + s2 + s_i) over the guide nodes with a converged solve at Chebyshev distance from "
        "the lattice step to radius_px of the point; fewer than min_nodes such nodes: factor 1 (the sensor noise "
        "alone)")
NOT_APPLIED = "not applied: test (a) is not run"


def robust(settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` with T8-DISC's robust options on: the neighbours' budget and the kept, marked jump points. The one
    call of the robust profile for this unit; nothing here chooses which profile is the default (T8-DEFAULT)."""
    return dataclasses.replace(settings, discontinuity=dataclasses.replace(settings.discontinuity, budget=NEIGHBOURS,
                                                                           keep=True))


def node_solves(guide: Guide, solver: PairSolver) -> SolvedBatch | None:
    """The guide as a batch at its nodes (`field._guide_batch`) with exit_reason CONVERGED at every node with a
    converged solve: status CONVERGED or REJECTED_NOISE (a finite warp), or a valid node the guide never reached,
    solved here with the guide family from its component's nearest accepted node (`dense._candidates`), whose own
    exit reason it keeps; q and the true-derivative params at those nodes. None without an image pair (S7's fakes)."""
    from kdic.core import dense as _dense, field as _field   # field imports frame_hooks, which imports this module
    if getattr(solver, "pair", None) is None:
        return None
    nodes = guide.nodes
    gb = _field._guide_batch(guide, solver.guide_basis, solver.geometry.scale)
    solved = np.isin(guide.status, (Status.CONVERGED, Status.REJECTED_NOISE))
    q, reason = np.array(gb.q, copy=True), np.where(solved, Status.CONVERGED, gb.exit_reason).astype(np.int8)
    todo = np.flatnonzero(np.asarray(nodes.valid, dtype=bool) & (guide.status == Status.NOT_REACHED))
    if todo.size:
        xs, ys = nodes.xs[todo].astype(np.float64), nodes.ys[todo].astype(np.float64)
        parent = _dense._candidates(guide, np.asarray(nodes.component)[todo], xs, ys, 1)[:, 0]
        ok = parent >= 0
        if ok.any():
            p = parent[ok]
            b = solver.solve(xs[ok], ys[ok], solver.transport(guide.q[p], xs[ok] - nodes.xs[p], ys[ok] - nodes.ys[p],
                                                              into="guide"), guide=True)
            q[todo[ok]], reason[todo[ok]] = b.q, b.exit_reason
    basis = solver.guide_basis
    order = np.concatenate([basis.mono_ex + basis.mono_ey] * 2).astype(float)      # as `field._guide_batch`
    return dataclasses.replace(gb, q=q, params=q / solver.geometry.scale ** order, exit_reason=reason)


def reach_predictors(pred: GuidePredictors, guide: Guide, solver: PairSolver,
                     nodes: SolvedBatch | None = None) -> GuidePredictors:
    """The predictors of `jump_reach`: `pred` with every guide node with a converged solve (`node_solves`; a node S6
    refused as noise included: its warp is a fit, and where light change or shape mismatch is everywhere the guide
    accepts few nodes, so the accepted ones alone leave most kept points with no face on one side). nodes: the
    frame's `node_solves` when already made. Without an image pair: `pred` itself."""
    from kdic.core.discontinuity import GUIDE_ORDER
    nodes = node_solves(guide, solver) if nodes is None else nodes
    if nodes is None:
        return pred
    order = [solver.guide_basis.param_names.index(name) for name in GUIDE_ORDER]
    usable = (nodes.exit_reason == Status.CONVERGED) & np.all(np.isfinite(nodes.params), axis=1)
    return dataclasses.replace(pred, usable=usable, params=nodes.params[:, order], cov=None)


def node_ratios(guide: Guide, solver: PairSolver, nodes: SolvedBatch | None = None) -> np.ndarray:
    """(n,) r_n = mean e^2 / (s1 + s2 + s_i) of every guide node with a converged solve (`node_solves`; nodes: the
    frame's, when already made), over the subset pixels beyond the ROI edge's margin (`residual.roi_keep`, as test
    (a)); NaN at every other node (a node the saturation rule marked MASKED included) and without a noise model or
    an image pair (S7's fakes)."""
    out = np.full(guide.nodes.n, np.nan)
    if getattr(solver, "_model", None) is None:
        return out
    gb = node_solves(guide, solver) if nodes is None else nodes
    if gb is None:
        return out
    part = residual.parts(solver, gb)
    idx = part.idx
    if idx.size:
        nm = solver.guide_basis.n_mono
        si = solver._interpolation_variance(gb.xs[idx], gb.ys[idx], gb.q[idx, 0], gb.q[idx, nm],
                                            np.ones(idx.size, bool))
        keep = residual.roi_keep(solver, gb, idx)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = residual.kept_mean(part.e ** 2, keep) / (part.var_ref + part.var_cur + si)
    return out


def _factor(xs, ys, node_x, node_y, ratios, g: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """(factor (n,), has (n,) bool: the point has MIN_NODES neighbour nodes or more)."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    out, has = np.ones(xs.size), np.zeros(xs.size, bool)
    ok = np.isfinite(ratios)
    if not ok.any():
        return out, has
    nx, ny = np.asarray(node_x, dtype=np.float64)[ok], np.asarray(node_y, dtype=np.float64)[ok]
    value = np.asarray(ratios, dtype=np.float64)[ok]
    for i, near in enumerate(cKDTree(np.c_[nx, ny]).query_ball_point(np.c_[xs, ys], r=radius + 1e-9, p=np.inf)):
        near = np.asarray(near, dtype=np.int64)
        near = near[np.maximum(np.abs(nx[near] - xs[i]), np.abs(ny[near] - ys[i])) >= g]     # never its own nodes
        if near.size >= MIN_NODES:
            v = value[near]
            med = float(np.median(v))
            out[i], has[i] = max(med + SPREAD_K * MAD_TO_SIGMA * float(np.median(np.abs(v - med))), 1.0), True
    return out, has


def factor(xs, ys, node_x, node_y, ratios, g: int, radius: int) -> np.ndarray:
    """(n,) the budget factor (>= 1) of the points (xs, ys) from the nodes (node_x, node_y) with `ratios` (NaN: no
    value), the lattice step g and the neighbourhood radius in px (module docstring)."""
    return _factor(xs, ys, node_x, node_y, ratios, g, radius)[0]


def apply(settings: AnalysisSettings, guide: Guide, solver: PairSolver, b: SolvedBatch,
          runs: bool) -> tuple[np.ndarray | None, dict, SolvedBatch | None]:
    """(factor (P,) or None, the frame's discontinuity items, the frame's `node_solves` or None): under
    `Discontinuity.budget` the factor of every point of `b` (None otherwise, and when test (a) is not run: `runs`
    False) and the "budget" item that states the rule, its named values and what it did in this frame. guide: the
    guide whose masked nodes are MASKED."""
    if settings.discontinuity.budget != NEIGHBOURS:
        return None, {}, None
    radius = int(math.ceil(RADIUS_SUBSETS * solver.geometry.size))
    item = {"rule": RULE, "radius_px": radius, "spread_k": SPREAD_K, "min_nodes": MIN_NODES,
            "state": "applied" if runs else NOT_APPLIED}
    if not runs:
        return None, {"budget": item}, None
    nodes = node_solves(guide, solver)
    ratios = node_ratios(guide, solver, nodes)
    out, has = _factor(b.xs, b.ys, guide.nodes.xs, guide.nodes.ys, ratios, sides_mod.lattice_step(guide), radius)
    tried = np.asarray(b.exit_reason) == Status.CONVERGED
    known = np.isfinite(ratios)
    item.update(nodes=int(np.count_nonzero(known)),
                node_ratio_median=float(np.median(ratios[known])) if known.any() else None,
                factor_median=float(np.median(out[tried])) if tried.any() else None,
                factor_max=float(np.max(out[tried])) if tried.any() else None,
                points_without_budget=int(np.count_nonzero(tried & ~has)))
    return out, {"budget": item}, nodes


def jump_reach(pred: GuidePredictors, b: SolvedBatch, kept: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(reach_u, reach_v) (n,) px at the `kept` points, 0 elsewhere: the largest distance between the point's u (v)
    and its first-order prediction (value and gradient) by a usable node of `pred` (`reach_predictors`: every guide
    node with a converged solve) at axial distance >= S on either side along x and along y
    (`discontinuity_sides.side_nodes`, test (c)'s search). At a subset fitted across a jump
    the predictions of the two faces bracket the fitted value, so the reach bounds its distance from either face.
    Without any such node: half the subset size times the point's own |d/dx| + |d/dy|, the spread of its own fit
    over its subset."""
    nm = b.params.shape[1] // 2
    value = (b.params[:, 0], b.params[:, nm])
    reach, seen = np.zeros((2, b.n)), np.zeros(b.n, bool)
    for axis in (0, 1):
        for nodes in sides_mod.side_nodes(pred, b, axis):
            i = np.flatnonzero(kept & (nodes >= 0))
            if i.size == 0:
                continue
            n_ = nodes[i]
            d = np.c_[np.ones(i.size), b.xs[i] - pred.xs[n_], b.ys[i] - pred.ys[n_]]
            seen[i] = True
            for c, blk in enumerate((slice(0, 3), slice(3, 6))):
                miss = np.abs(np.einsum("ij,ij->i", pred.params[n_][:, blk], d) - value[c][i])
                reach[c, i] = np.maximum(reach[c, i], miss)
    for c in (0, 1):
        own = 0.5 * size * (np.abs(b.params[:, c * nm + 1]) + np.abs(b.params[:, c * nm + 2]))
        reach[c] = np.where(kept, np.where(seen, reach[c], own), 0.0)
    return reach[0], reach[1]


def mark(sol: DenseSolution, kept: np.ndarray, pred: GuidePredictors, size: int) -> DenseSolution:
    """`sol` with the `kept` points (flagged by a level-1 test, their values not withheld) as status CONVERGED with
    Flag.JUMP and sigma_u, sigma_v grown by the jump's reach in quadrature (`jump_reach`); a sigma the solver
    withheld (NaN: FA-GN, no noise model) stays NaN."""
    b = sol.batch
    reach_u, reach_v = jump_reach(pred, b, kept, size)
    with np.errstate(invalid="ignore"):
        sigma_u = np.where(kept, np.sqrt(b.sigma_u ** 2 + reach_u ** 2), b.sigma_u)
        sigma_v = np.where(kept, np.sqrt(b.sigma_v ** 2 + reach_v ** 2), b.sigma_v)
    batch = dataclasses.replace(b, status=np.where(kept, Status.CONVERGED, b.status).astype(np.int8), sigma_u=sigma_u,
                                sigma_v=sigma_v)
    flags = np.where(kept, sol.flags | np.uint16(Flag.JUMP), sol.flags).astype(np.uint16)
    return dataclasses.replace(sol, batch=batch, flags=flags)
