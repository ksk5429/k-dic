"""Test (c)'s predicting nodes and their smooth-field allowance (plan S7b track D, rule 2 (c); lead ruling 78 (a)).

Provenance: `lattice_line` and `side_nodes` moved here unchanged from `core.discontinuity` (`_rows`, `_side_nodes`,
written by the S7b track D builder; that module keeps both names) when the allowance was added, and `fires_c` (same
author; that module keeps the name) in STEPI-DISC3 round 5, so that each module stays within KR-155's 400 lines.
`beyond`, `allowance` and `hessian` (test (a)'s gate, see `core.discontinuity` `_stat_a`) were written by the step-I
fixer for track D (lane stepi-disc) from ruling 78 (a) and rule 2 (c)'s derivation in
validation/criteria/provisional/s7b_discontinuity.json (specification level); no third-party code.

The allowance (step I class 6). Test (c) predicts p's displacement from a guide node at axial distance >= S by the
node's value and gradient (first order). An intact field with curvature misses that prediction by its second-order
term d^T H d / 2, whose sign flips across an inflection, so the two sides miss with opposite signs: (c) read S8 B's
intact sinusoidal VSG fixtures (wavelengths 2.3 S and 4.6 S) as a jump, and a saddle where a node lies off p's row
(u_xy d_a d_b). The allowance is that term estimated from the predicting node's own side only: the gradient
difference between the node and the next usable node beyond it in the same lattice row (axis 0) or column (axis 1)
gives the Hessian's column along the axis, (h_aa, h_ab), and

    s = |h_aa| d_a^2 / 2 + |h_ab d_a d_b|        (d = p - node; |d_b| <= g / 2, so h_bb d_b^2 / 2 is not estimated)

Test (c) then fires on a miss beyond z sigma_pred + s. Both nodes of the estimate lie on the node's side of p, so a
jump between p and the node never enters s: the faces of a step, rigid or affine, give s = 0 and (c)'s power there is
unchanged. A node without a usable node beyond it has no allowance and does not predict, so that side, and the axis
at that point, is not tested (on S8 B's fixtures the guide rejects the curved nodes, and an unprotected prediction
from the ROI's edge node over 37 to 55 px missed by up to 5.8 px).

Option B (lead ruling 118 (a)(4); STEPI-DISC3's option (ii), plans/logs/STEPI_DISC3.md sections 6 and 8.2): the miss
is the Taylor remainder over the prediction distance, whose curvature varies along it, so |h_aa| and |h_ab| are the
largest that consecutive usable nodes show on the node's own side, from the node outwards over the same distance
|d_a| (a mirror window: never towards p, so the step faces still give s = 0). It cleared VD-SY-SIN S49 (236 flags to
0), VD-SY-CHIRP S29 (15 to 0) and lowered VD-C2-ST4 S19 (270 to 49) and the Star rows' frame 2, with D6-D8 and D13's
detections unchanged. It is partial: it bounds no field whose curvature on p's side exceeds the node's side's (a
sinusoid of 3 to 3.5 S still fires on the fakes), and it leaves every test-(a) flag.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.discontinuity import GuidePredictors

# Lead ruling 118 (a)(1): the single-image path's cost, verbatim, in the record's diagnostics (tests (a) and (b)'s
# state, `core.discontinuity.SINGLE_IMAGE`) and in the run report (`commands.report`); the window shows it too
# (GUI-RELEASE-B). "about 0.1 px" is the measured synthetic maximum: on VD-SY-CRACK with no noise model, the straddlers
# DISC2's gate returned to CONVERGED have |v - v_true| up to 0.076 px on V1's b9 case and 0.091 px on D0's ROI, frame 1
# (plans/logs/STEPI_DISC3.md section 9; the review's err_newly_out.txt). (a)(6): the own-node flag (`own_unsolved`)
# carries no test bit, so the same state names it in words.
CRACK_REDUCED = ("crack detection reduced: tests (a) and (b) need a noise measurement from a static pair; on this run "
                 "points beside a crack may be reported valid, with errors up to about 0.1 px in the synthetic check; "
                 "measure the noise from a static pair for crack work.")
OWN_UNSOLVED = ("own guide nodes unsolved: a point S6 accepted whose own guide nodes are all unsolved or unreached is "
                "withheld as DISCONTINUITY with no test bit, where the guide solved a node in its neighbourhood (in "
                "its subset, among its own nodes or their lattice neighbours; a node refused as noise does not "
                "count).")
# Lead ruling 123 (a), with the points it covers named by lead ruling 125 (c), verbatim: a frame where that rule spared
# K accepted points because the guide solved no node in their neighbourhood (the guide never spread there) states this
# in tests (a) and (b)'s state (`core.frame_hooks`).
NOT_SPREAD = "crack check by the guide not available for {k} points: the guide reached {n} of {m} nodes"
SINGLE_IMAGE = ("not run: single-image noise estimate (S5's fallback; no bound on its error). "
                f"{CRACK_REDUCED} {OWN_UNSOLVED}")


def lattice_step(guide) -> int:
    """The guide lattice's step: the median Chebyshev distance between neighbour nodes (moved here unchanged from
    `core.discontinuity._lattice_step`, which keeps the name, for KR-155's 400 lines)."""
    nodes = guide.nodes
    i = np.repeat(np.arange(nodes.n), nodes.neighbours.shape[1])
    j = nodes.neighbours.ravel()
    ok = j >= 0
    d = np.maximum(np.abs(nodes.xs[i[ok]] - nodes.xs[j[ok]]), np.abs(nodes.ys[i[ok]] - nodes.ys[j[ok]]))
    return max(int(np.rint(np.median(d))), 1) if d.size else 1


def _own_nodes(pred: GuidePredictors, b, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unsolved, hole) bool (n,): the `candidates` whose own guide nodes, the nodes at Chebyshev distance < g (its
    node at a node; its cell's corners in a cell), exist and are all unsolved or unreached (`pred.unsolved`), and of
    those the ones where the guide solved a node in the point's neighbourhood: a node at Chebyshev distance < S / 2
    (inside its subset), an own node or a lattice neighbour of one (`pred.neighbours`, the guide's own spread), whose
    status is CONVERGED or a solve that failed (not NOT_REACHED, REJECTED_NOISE or MASKED). Without node statuses
    (`pred.status` None) every such point is a hole (lead ruling 112 (c)(1)'s rule).

    All candidates at once (unit T8-RESP2, lead ruling 255 (b)): the k-d tree counts the nodes of a kind within a
    radius of every point (`_within`), so a point's own nodes are all unsolved when it has as many unsolved ones as
    nodes, and it is a hole when a node that is solved, or has a solved lattice neighbour, is one of its own nodes or
    a solved node lies inside its subset. The same answers as one point at a time; that loop (an `np.all` per point,
    an `np.r_` and an `np.any` per unsolved one, twice a frame) held the window's screen thread off the interpreter
    lock for the whole of its 0.1 to 0.3 s on a series with losses (plans/logs/T8-RESP2.md)."""
    unsolved, hole = np.zeros(b.n, bool), np.zeros(b.n, bool)
    idx = np.flatnonzero(candidates)
    if pred.unsolved is None or idx.size == 0 or not np.any(pred.unsolved):
        return unsolved, hole
    nodes, at = np.c_[pred.xs, pred.ys], np.c_[b.xs[idx], b.ys[idx]]
    bad = np.asarray(pred.unsolved, dtype=bool)
    own = _within(nodes, at, pred.g - 1e-9)
    unsolved[idx] = (own > 0) & (_within(nodes[bad], at, pred.g - 1e-9) == own)
    some = idx[unsolved[idx]]
    if pred.status is None or some.size == 0:
        hole[some] = True
        return unsolved, hole
    solved = ~np.isin(pred.status, (Status.NOT_REACHED, Status.REJECTED_NOISE, Status.MASKED))
    beside = solved
    if pred.neighbours is not None:                        # a node that is solved or has a solved lattice neighbour
        nb = np.asarray(pred.neighbours)
        beside = solved | np.any(solved[np.where(nb >= 0, nb, 0)] & (nb >= 0), axis=1)
    at = np.c_[b.xs[some], b.ys[some]]
    inside = _within(nodes[solved], at, pred.size / 2 - 1e-9)
    hole[some] = (_within(nodes[beside], at, pred.g - 1e-9) > 0) | (inside > 0)
    return unsolved, hole


def _within(nodes: np.ndarray, at: np.ndarray, radius: float) -> np.ndarray:
    """(len(at),) int: how many of `nodes` (m, 2) lie within Chebyshev distance `radius` of each point of `at`
    (k, 2): one k-d tree query that returns the counts, no list of indices per point (T8-RESP2)."""
    if nodes.shape[0] == 0:
        return np.zeros(at.shape[0], dtype=np.intp)
    return np.asarray(cKDTree(nodes).query_ball_point(at, r=radius, p=np.inf, return_length=True), dtype=np.intp)


def own_unsolved(pred: GuidePredictors, b, candidates: np.ndarray) -> np.ndarray:
    """bool (n,): the `candidates` among the points of `b` whose own guide nodes exist and are all unsolved or
    unreached, where the guide solved a node in the point's neighbourhood (`_own_nodes`).

    Lead ruling 112 (c)(1), STEPI-DISC3: on the single-image path tests (a) and (b) are not run (ruling 103 (a)), and
    a point beside a crack that S6 accepted was reported CONVERGED although the guide never reached its own node (V1's
    test_b9: VD-SY-CRACK, guide step 1, (384, 296) and (384, 300), own nodes NOT_REACHED, v -0.010 and 0.012 px between
    the faces' -0.06 to -0.03 px at y = 292 and 0.05 to 0.10 px at y = 308). `core.discontinuity.point_tests`
    withholds such a CONVERGED point as DISCONTINUITY with no test bit (its prior status CONVERGED kept). A node
    refused as noise (REJECTED_NOISE) does not count: on that path S6's noise judgement has no bound (plans/logs/
    STEPI_DISC2.md); on the real crop p25 three accepted points whose own nodes are all refused each have a
    REJECTED_NOISE one, and with "any own node refused" intact VD-SY-4PB S49 would lose 129 to 195 points a frame
    (plans/logs/STEPI_DISC3.md, round 2).

    Lead ruling 123 (a): an unsolved or unreached own node is a local hole only where the guide solved a node in the
    point's neighbourhood, not where the guide never spread. On the full 26 Oct photos the guide left 4098 and 4095
    of 4103 nodes NOT_REACHED (its nodes refused as noise stop the spread) and the rule had withheld 285 of 289 and
    586 of 590 accepted points; on the controlled series' static pair 136. At b9's points the guide accepted nodes 7
    and 8 px away, inside the 21-px subset (plans/logs/STEPI_DISC3.md, round 5)."""
    unsolved, hole = _own_nodes(pred, b, candidates)
    return unsolved & hole


def guide_not_spread(pred: GuidePredictors, b, candidates: np.ndarray) -> str | None:
    """Lead ruling 123 (a)'s sentence (`NOT_SPREAD`; K the spared points, lead ruling 125 (c); N the guide nodes not
    NOT_REACHED or MASKED, M all its nodes) when, on the single-image path, the own-node rule spared one or more
    `candidates` (CONVERGED points) because the guide solved no node in their neighbourhood; else None."""
    if pred.status is None or pred.run.get("a") != SINGLE_IMAGE:
        return None
    unsolved, hole = _own_nodes(pred, b, candidates)
    spared = int(np.count_nonzero(unsolved & ~hole))
    if not spared:
        return None
    reached = int(np.count_nonzero(~np.isin(pred.status, (Status.NOT_REACHED, Status.MASKED))))
    return NOT_SPREAD.format(k=spared, n=reached, m=int(np.size(pred.status)))


def fires_c(m1, s1, m2, s2, z) -> np.ndarray:
    """Both predictions miss beyond z sigma_pred with opposite signs (either sign pattern; rule 2 (c))."""
    m1, s1, m2, s2 = (np.asarray(a, dtype=np.float64) for a in (m1, s1, m2, s2))
    return ((m1 > z * s1) & (m2 < -z * s2)) | ((m1 < -z * s1) & (m2 > z * s2))


def lattice_line(coord: np.ndarray, g: int) -> np.ndarray:
    """The lattice index of a coordinate, a tie at exactly half a step to the lower index (rule 2)."""
    return np.ceil(np.asarray(coord, dtype=np.float64) / g - 0.5).astype(np.int64)


def _usable(pred: GuidePredictors) -> np.ndarray:
    usable = pred.usable & np.all(np.isfinite(pred.params), axis=1)
    if pred.cov is not None:
        usable &= np.all(np.isfinite(pred.cov.reshape(pred.cov.shape[0], -1)), axis=1)
    return usable


def side_nodes(pred: GuidePredictors, b, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """(left, right): per point the nearest usable node at axial distance >= S on each side along `axis` (0: x, in
    the point's lattice row; 1: y, in its column), ties by node index; -1 where none."""
    along, across = (pred.xs, pred.ys) if axis == 0 else (pred.ys, pred.xs)
    p_along, p_across = (b.xs, b.ys) if axis == 0 else (b.ys, b.xs)
    usable = _usable(pred)
    lines = lattice_line(across, pred.g)
    left, right = np.full(b.n, -1), np.full(b.n, -1)
    p_line = lattice_line(p_across, pred.g)
    for line in np.unique(p_line):
        cand = np.flatnonzero(usable & (lines == line))
        if cand.size == 0:
            continue
        cand = cand[np.lexsort((cand, along[cand]))]           # by position, then by index
        pos = along[cand]
        pts = np.flatnonzero(p_line == line)
        lo = np.searchsorted(pos, p_along[pts] - pred.size, side="right") - 1
        hi = np.searchsorted(pos, p_along[pts] + pred.size, side="left")
        has_lo, has_hi = lo >= 0, hi < pos.size
        # the nearest on the left is the last at that position; ties by index take the first of an equal run
        lo_first = np.searchsorted(pos, pos[np.clip(lo, 0, None)], side="left")
        left[pts[has_lo]] = cand[lo_first[has_lo]]
        right[pts[has_hi]] = cand[hi[has_hi]]
    return left, right


def beyond(pred: GuidePredictors, nodes: np.ndarray, axis: int, sign: int) -> np.ndarray:
    """Per entry of `nodes` (-1: none) the nearest usable node beyond it, away from p (sign -1: towards smaller
    coordinates, a left node; +1: larger, a right node), in its own lattice row (axis 0) or column (axis 1), ties by
    node index; -1 where none."""
    along, across = (pred.xs, pred.ys) if axis == 0 else (pred.ys, pred.xs)
    usable = _usable(pred)
    lines = lattice_line(across, pred.g)
    out = np.full(np.shape(nodes), -1)
    has = np.flatnonzero(np.asarray(nodes) >= 0)
    for line in np.unique(lines[nodes[has]]):
        cand = np.flatnonzero(usable & (lines == line))
        cand = cand[np.lexsort((cand, along[cand]))]
        pos = along[cand]
        at = has[lines[nodes[has]] == line]
        here = along[nodes[at]]
        if sign > 0:
            k = np.searchsorted(pos, here, side="right")           # the first strictly beyond
            ok = k < pos.size
        else:
            k = np.searchsorted(pos, here, side="left") - 1        # the last strictly before: first of its run
            ok = k >= 0
            k = np.searchsorted(pos, pos[np.clip(k, 0, None)], side="left")
        out[at[ok]] = cand[k[ok]]
    return out


def hessian(pred: GuidePredictors, b) -> np.ndarray:
    """(n, 2, 3): per point and component (u, v) the true-unit h_xx, h_xy, h_yy that the guide shows across it: the
    gradient difference of its left and right predicting nodes (`side_nodes`) over their distance, along x (h_xx and
    one h_xy) and along y (h_yy and the other; h_xy is the mean of those present); NaN where an axis has no pair. The
    faces of a step, rigid or affine with one gradient, give 0; an intact curved field gives its curvature. Test (a)
    reads the residual beyond a smooth warp where the misfit this predicts is not negligible (ruling 78 (a))."""
    out = np.full((b.n, 2, 3), np.nan)
    cross = np.full((b.n, 2, 2), np.nan)
    for axis in (0, 1):
        left, right = side_nodes(pred, b, axis)
        ok = np.flatnonzero((left >= 0) & (right >= 0))
        if ok.size == 0:
            continue
        n, m = right[ok], left[ok]
        step = (pred.xs if axis == 0 else pred.ys)[n] - (pred.xs if axis == 0 else pred.ys)[m]
        for c, (gx, gy) in enumerate(((1, 2), (4, 5))):
            along, other = (gx, gy) if axis == 0 else (gy, gx)
            out[ok, c, 2 * axis] = (pred.params[n, along] - pred.params[m, along]) / step
            cross[ok, c, axis] = (pred.params[n, other] - pred.params[m, other]) / step
    with np.errstate(invalid="ignore"):
        has = np.isfinite(cross)
        out[:, :, 1] = np.where(has.any(axis=2), np.nansum(cross, axis=2) / np.maximum(has.sum(axis=2), 1), np.nan)
    return out


def allowance(pred: GuidePredictors, px, py, nodes: np.ndarray, far: np.ndarray, axis: int, blk: slice) -> np.ndarray:
    """s (len(nodes),) of the component block `blk` of GUIDE_ORDER (slice(0, 3): u, u_x, u_y; slice(3, 6): v) for
    points (px, py) predicted by `nodes` along `axis`, with `far` = `beyond` of those nodes (test (c) calls it only
    where far >= 0; 0 where far is -1). Option B (lead ruling 118 (a)(4)): |h_aa| and |h_ab| are the largest over the
    pairs of consecutive usable nodes on the node's own side, from (node, far) outwards while the outer node lies
    within the prediction distance |d_a| of the node (the first pair always)."""
    s = np.zeros(np.shape(nodes))
    ok = np.flatnonzero(np.asarray(far) >= 0)
    if ok.size == 0:
        return s
    n, outer = np.asarray(nodes)[ok], np.asarray(far)[ok]
    pos = np.c_[pred.xs, pred.ys]
    a, o = axis, 1 - axis
    d = np.c_[np.asarray(px)[ok] - pred.xs[n], np.asarray(py)[ok] - pred.ys[n]]
    reach = np.abs(d[:, a])
    out = np.sign(pos[outer, a] - pos[n, a]).astype(int)            # -1: a left node's side, +1: a right node's
    use, step = np.flatnonzero(_usable(pred)), {}                  # every outer node is usable (`beyond`)
    for sg in (-1, 1):
        if np.any(out == sg):
            step[sg] = np.full(pred.xs.size, -1, dtype=np.int64)
            step[sg][use] = beyond(pred, use, axis, sg)
    h_a, h_o = np.zeros(ok.size), np.zeros(ok.size)
    inner, live = n.copy(), np.ones(ok.size, bool)
    while live.any():
        i = np.flatnonzero(live)
        grad_i, grad_m = pred.params[inner[i]][:, blk][:, 1:], pred.params[outer[i]][:, blk][:, 1:]
        h = (grad_i - grad_m) / (pos[inner[i], a] - pos[outer[i], a])[:, None]   # the Hessian's column `axis`
        h_a[i], h_o[i] = np.maximum(h_a[i], np.abs(h[:, a])), np.maximum(h_o[i], np.abs(h[:, o]))
        nxt = np.full(i.size, -1, dtype=np.int64)
        for sg, table in step.items():
            on = out[i] == sg
            nxt[on] = table[outer[i][on]]
        inner[i] = outer[i]
        go = nxt >= 0
        go[go] = np.abs(pos[nxt[go], a] - pos[n[i][go], a]) <= reach[i][go]
        outer[i[go]] = nxt[go]
        live[i[~go]] = False
    s[ok] = 0.5 * h_a * d[:, a] ** 2 + h_o * np.abs(d[:, a] * d[:, o])
    return s
