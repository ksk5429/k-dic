"""Level 2: independent dense solves from transported guide warps with a retry ladder (plan S7; KR-012 (c), KR-044,
KR-060; ARCH 6.2).

Provenance: written by the S7 interface builder (step I0) and completed by the S7 track B builder from
plans/S7_LAB_TRACKS.md sections 1-3 and KDIC_ARCHITECTURE.md 6.2 (specification level); no third-party code. A
signature change is the lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins them).

Rules (S7_LAB_TRACKS 2): each point starts from the nearest accepted guide node of its own ROI component (Chebyshev
distance, ties by node index), then up to `Propagation.retry_ladder` more in (distance, index) order; the first
accepted attempt is reported (RETRY_USED when it is not the nearest node), and when none is accepted the nearest
node's attempt is reported with its status. GUIDE_FAR when the reported node lies farther than g. A point with no
accepted node in its component is NOT_REACHED, with NaN values, parent and rank -1. A point depends only on (images,
settings, guide), so a line cut equals a full field at shared points (KR-060) and the block size never changes a
value.

The component of a point: track A's guide components are the connected sets of lattice 4-neighbour nodes (S7 log,
track A decision 2), so one ROI pixel component may hold several. A point takes the component of its nearest material
node (Chebyshev, ties by index) among the nodes in its own 4-connected ROI pixel component (`scipy.ndimage.label`,
the cross structure, at the integer centres); a point outside the ROI, or in a pixel component without a material
node, has none, so it never borrows a guide across an ROI gap. Without an ROI mask the whole image is one pixel
component; this serves the moved frame-0 nodes of an incremental pair, whose ROI is applied in frame 0 only
(S7_LAB_TRACKS 2, a recorded Lab limitation).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from kdic.core import seed_doubt
from kdic.core.fieldtypes import DenseSolution, SolvedBatch, raise_if_cancelled
from kdic.status import Flag, Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import Guide, GuideNodes
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import AnalysisSettings

_FIELDS = ("q", "params", "exit_reason", "status", "zncc", "znssd_ratio", "iterations", "sigma_u", "sigma_v", "cov_uv")
_MARGIN = 8                                   # extra neighbours fetched so that distance ties are resolved by index


class _Nearest:
    """The k nearest of a fixed node set by (Chebyshev distance, node index), exact for integer coordinates."""

    def __init__(self, ids: np.ndarray, xs: np.ndarray, ys: np.ndarray):
        self.ids, self.xy = ids, np.c_[xs, ys].astype(np.float64)
        self.tree = cKDTree(self.xy) if ids.size else None

    def query(self, px: np.ndarray, py: np.ndarray, k: int) -> np.ndarray:
        """(n, k) node ids (-1 where fewer than k nodes exist).

        The tree returns the kq nearest in arbitrary order among equal distances; a row is exact once its kq-th
        distance exceeds its k-th (every node at the k-th distance was then fetched) or kq is every node. Rows not
        yet exact are fetched again with twice kq (lattice ties come in rings of 8 r nodes)."""
        out = np.full((px.size, k), -1, dtype=np.int64)
        m = self.ids.size
        if m == 0 or px.size == 0:
            return out
        kk, kq = min(k, m), min(k + _MARGIN, m)
        rows = np.arange(px.size)
        while rows.size:
            pts = np.c_[px[rows], py[rows]]
            j = self.tree.query(pts, k=kq, p=np.inf)[1].reshape(rows.size, kq)
            d = np.max(np.abs(self.xy[j] - pts[:, None, :]), axis=2)
            ids = self.ids[j]
            order = np.lexsort((ids, d), axis=-1)
            d, ids = np.take_along_axis(d, order, 1), np.take_along_axis(ids, order, 1)
            exact = np.full(rows.size, kq == m) | (d[:, -1] > d[:, kk - 1])
            out[rows[exact], :kk] = ids[exact, :kk]
            rows, kq = rows[~exact], min(2 * kq, m)
        return out


def _pixel_labels(mask, xs, ys) -> np.ndarray:
    """The 4-connected ROI pixel component (1, 2, ...) at each integer position; 0 outside the ROI or the image."""
    labels = ndimage.label(np.asarray(mask, dtype=bool))[0]
    h, w = labels.shape
    xi, yi = np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.zeros(xi.size, dtype=np.int64)
    out[inside] = labels[yi[inside], xi[inside]]
    return out


def _components(solver, nodes: GuideNodes, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """(n,) the guide component of each point (-1: none), in the numbering of `nodes.component`: the component of
    the nearest material node (Chebyshev, ties by index) within the point's ROI pixel component."""
    material = np.flatnonzero(np.asarray(nodes.material, dtype=bool) & (nodes.component >= 0))
    if solver.roi_mask is None:
        node_lab, point_lab = np.ones(material.size, np.int64), np.ones(xs.size, np.int64)
    else:
        node_lab = _pixel_labels(solver.roi_mask, nodes.xs[material], nodes.ys[material])
        point_lab = _pixel_labels(solver.roi_mask, xs, ys)
    out = np.full(xs.size, -1, dtype=np.int64)
    for lab in np.unique(point_lab[point_lab > 0]):
        mats = material[node_lab == lab]
        sel = np.flatnonzero(point_lab == lab)
        near = _Nearest(mats, nodes.xs[mats], nodes.ys[mats]).query(xs[sel], ys[sel], 1)[:, 0]
        out[sel[near >= 0]] = np.asarray(nodes.component)[near[near >= 0]]
    return out


def _candidates(guide: Guide, comp: np.ndarray, xs, ys, k: int) -> np.ndarray:
    """(n, k) accepted guide nodes of each point's component in (distance, index) order, -1 padded."""
    nodes = guide.nodes
    accepted = np.asarray(guide.status == Status.CONVERGED) & np.asarray(nodes.valid, dtype=bool)
    out = np.full((xs.size, k), -1, dtype=np.int64)
    for c in np.unique(comp[comp >= 0]):
        ids = np.flatnonzero(accepted & (nodes.component == c))
        sel = np.flatnonzero(comp == c)
        out[sel] = _Nearest(ids, nodes.xs[ids], nodes.ys[ids]).query(xs[sel], ys[sel], k)
    return out


def _block(solver, guide: Guide, xs, ys, comp, settings, cancel=None) -> tuple[dict, np.ndarray, np.ndarray]:
    """Solve one block of points with its retry ladder; (reported arrays, parent, rank). `cancel` is checked before
    each rung after the first (SC-007; S7 review r1, GW-1)."""
    n, n_p = xs.size, solver.basis.n_params
    cand = _candidates(guide, comp, xs, ys, 1 + settings.propagation.retry_ladder)
    rep = {"q": np.full((n, n_p), np.nan), "params": np.full((n, n_p), np.nan),
           "exit_reason": np.full(n, int(Status.NOT_REACHED), np.int8),
           "status": np.full(n, int(Status.NOT_REACHED), np.int8), "iterations": np.zeros(n, np.int32)}
    for name in ("zncc", "znssd_ratio", "sigma_u", "sigma_v", "cov_uv"):
        rep[name] = np.full(n, np.nan)
    k = 6 if getattr(solver, "keeps_gradient", False) else 0     # A-H1: the WG block rides in the batch
    rep["gradient_cov"] = np.full((n, k, k), np.nan)
    parent, rank = np.full(n, -1, np.int64), np.full(n, -1, np.int16)
    accepted = np.zeros(n, bool)
    nodes = guide.nodes
    for r in range(cand.shape[1]):
        todo = np.flatnonzero(~accepted & (cand[:, r] >= 0))
        if todo.size == 0:
            break
        if r:
            raise_if_cancelled(cancel)
        node = cand[todo, r]
        q0 = solver.transport(guide.q[node], xs[todo] - nodes.xs[node], ys[todo] - nodes.ys[node], into="run")
        b: SolvedBatch = solver.solve(xs[todo], ys[todo], q0, uncertainty=True)
        write = b.accepted | (r == 0)
        idx = todo[write]
        for name in _FIELDS + ("gradient_cov",):
            rep[name][idx] = getattr(b, name)[write]
        parent[idx], rank[idx] = node[write], r
        accepted[todo] |= b.accepted
    return rep, parent, rank


def solve_dense(solver: PairSolver, guide: Guide, xs, ys, settings: AnalysisSettings, *, progress=None, cancel=None,
                block: int = 16384) -> DenseSolution:
    """Solve the requested points (xs, ys) of the pair with the run's basis and the uncertainty (KR-080).

    block: points per solve call [prop] (memory: only sigma_u, sigma_v and cov_uv of S6's covariances are kept per
    block; `core.field.dense_block` scales it with the threads); progress: None or progress(done, total) after each
    block; cancel: checked between blocks and between the rungs of the retry ladder (`Cancelled`).
    """
    xs = np.ascontiguousarray(np.asarray(xs, dtype=np.float64).reshape(-1))
    ys = np.ascontiguousarray(np.asarray(ys, dtype=np.float64).reshape(-1))
    if xs.shape != ys.shape:
        raise ValueError(f"xs and ys must have one length, got {xs.size} and {ys.size}")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(xs == np.rint(xs))
            and np.all(ys == np.rint(ys))):
        raise ValueError("dense points must be integer pixel positions (non-integer points: not in this build)")
    if isinstance(block, bool) or not isinstance(block, int) or block < 1:
        raise ValueError(f"block must be an int >= 1, got {block!r}")
    n = xs.size
    comp = _components(solver, guide.nodes, xs, ys)
    solver = seed_doubt.lenient(solver, guide.seeds, settings, xs, ys, comp)       # T8-SEED (c): a doubtful seed
    parts, starts = [], range(0, n, block)
    for i, start in enumerate(starts):
        raise_if_cancelled(cancel)
        sl = slice(start, start + block)
        parts.append(_block(solver, guide, xs[sl], ys[sl], comp[sl], settings, cancel))
        if progress is not None:
            progress(i + 1, len(starts))
    n_p = solver.basis.n_params
    rep = {name: (np.concatenate([p[0][name] for p in parts]) if parts else
                  np.zeros((0, n_p) if name in ("q", "params") else 0)) for name in _FIELDS}
    parent = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.int64)
    rank = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.int16)
    flags = np.zeros(n, np.uint16)
    flags[rank > 0] |= int(Flag.RETRY_USED)
    has = parent >= 0
    far = np.zeros(n, bool)
    far[has] = np.maximum(np.abs(xs[has] - guide.nodes.xs[parent[has]]),
                          np.abs(ys[has] - guide.nodes.ys[parent[has]])) > settings.guide_step
    flags[far] |= int(Flag.GUIDE_FAR)
    flags[has & seed_doubt.flagged(guide.seeds, comp)] |= int(Flag.SEED_DOUBTFUL)  # a seed whose place is in doubt
    k = 6 if getattr(solver, "keeps_gradient", False) else 0     # RQ1 (D-166e): no point alive keeps a (0, 6, 6)
    gc = np.concatenate([p[0]["gradient_cov"] for p in parts]) if parts else np.zeros((0, k, k))   # WG block
    batch = SolvedBatch(xs, ys, rep["q"], rep["params"], rep["exit_reason"], rep["status"], rep["zncc"],
                        rep["znssd_ratio"], rep["iterations"], rep["sigma_u"], rep["sigma_v"], rep["cov_uv"],
                        gradient_cov=gc)
    return DenseSolution(seed_doubt.widened(solver, batch, comp), parent, rank, flags)
