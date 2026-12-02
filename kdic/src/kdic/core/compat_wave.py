"""Breadth-first 8-neighbour waves that inherit the parent warp: OpteCAL 1.0.8's propagation (KR-140; plan S7b track
X, X1; `Propagation.breadth_first`, and teeth T5).

Provenance: written by the S7b X author from OPERATION_SPEC.md (OS) C28 and its verifier's note V4 at specification
level, through the extracted brief plans/briefs/S7B_X_BRIEF.md; no OpteCAL source or output, no third-party code.
Owner: the X author alone. `core.guide.build_guide` calls it in place of the reliability-guided propagation.

The waves (OS C28): the accepted seeds are solved first (round 0, parent -1; a refused seed starts nothing and its
node stays a candidate). After each wave, every node of it that converged (status CONVERGED, the ARCH 6.1
acceptance) queues, in the wave's order, its neighbours still candidates, in the order left, top, right, bottom,
then the diagonals (`WAVE_ORDER`; the diagonal order is not in OS, [Inf]); a node is queued once per wave, by the
first node that reaches it, and starts from that parent's warp itself (inherited, not transported). The queued
nodes are the next wave, solved in one `PairSolver.solve(..., guide=True)` batch. A node that does not converge
starts nothing and stays a candidate, so a later converged neighbour queues it again from its own warp (V4); the
guide keeps its last attempt. Only valid nodes are candidates. The waves end when one leaves nothing queued.
The nodes carry 8 neighbour columns (`Propagation.neighbourhood` 8, which `core.reference.scope_refusals` asks for
with breadth_first); with 4 (teeth T5 on a default run) the waves use left, top, right and bottom only.
`progress(done, total)` after each wave (done: nodes solved so far, seeds included, each node once); `cancel` is
checked before each wave. The guide is a pure function of its key (no thread count, no requested point).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import grid
from kdic.core.fieldtypes import Guide, raise_if_cancelled
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import GuideNodes, Seed
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import AnalysisSettings

WAVE_ORDER = ((-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))     # (dx, dy), OS C28
_REACHED, _UNREACHED = int(Status.CONVERGED), int(Status.NOT_REACHED)


def _columns(n_columns: int) -> list[int]:
    """The neighbour columns of `core.grid.OFFSETS[n_columns]` in `WAVE_ORDER`."""
    if n_columns not in grid.OFFSETS:
        raise ValueError(f"propagation: breadth_first waves need 4 or 8 neighbour columns, got {n_columns}; fix: "
                         "build the nodes with core.grid.guide_nodes")
    offsets = grid.OFFSETS[n_columns]
    return [offsets.index(o) for o in WAVE_ORDER if o in offsets]


def _grown(nodes: GuideNodes, seeds) -> list[Seed]:
    """The accepted seeds in their order, checked as `core.guide` checks them."""
    grow, seen = [], set()
    for s in seeds:
        if s.refused:
            continue
        if not 0 <= s.node < nodes.n or not nodes.valid[s.node]:
            raise ValueError(f"seed node {s.node} is not a valid node of this pair")
        if s.node in seen:
            raise ValueError(f"node {s.node} is seeded twice")
        if not (math.isfinite(s.zncc) and np.all(np.isfinite(s.q))):
            raise ValueError(f"the accepted seed at node {s.node} has a non-finite warp or ZNCC")
        seen.add(s.node)
        grow.append(s)
    return grow


def breadth_first_guide(solver: PairSolver, nodes: GuideNodes, seeds: tuple[Seed, ...], settings: AnalysisSettings,
                        *, key: str, progress=None, cancel=None) -> Guide:
    """The guide grown in breadth-first waves from the accepted `seeds` (module docstring)."""
    del settings                                   # the waves read the nodes and seeds only (the key covers the rest)
    seeds = tuple(seeds)
    columns = _columns(nodes.neighbours.shape[1])
    grow = _grown(nodes, seeds)
    n = nodes.n
    q, zncc = np.full((n, 6), np.nan), np.full(n, np.nan)
    status, parent, rnd = np.full(n, _UNREACHED, np.int8), np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    candidate = np.asarray(nodes.valid, dtype=bool).copy()
    solved = np.zeros(n, bool)
    for s in grow:
        q[s.node], zncc[s.node], status[s.node], rnd[s.node] = s.q, s.zncc, _REACHED, 0
        candidate[s.node], solved[s.node] = False, True
    wave = [s.node for s in grow]
    total, r = int(np.count_nonzero(nodes.valid)), 0
    neighbours, xs, ys = nodes.neighbours, nodes.xs, nodes.ys
    while True:
        queued, parents = [], []
        mark = np.zeros(n, bool)
        for p in wave:
            for c in neighbours[p, columns].tolist():
                if c >= 0 and candidate[c] and not mark[c]:
                    mark[c] = True
                    queued.append(c)
                    parents.append(p)
        if not queued:
            break
        raise_if_cancelled(cancel)
        r += 1
        ch, pa = np.array(queued), np.array(parents)
        b = solver.solve(xs[ch].astype(np.float64), ys[ch].astype(np.float64), q[pa].copy(), guide=True)
        q[ch], zncc[ch], status[ch], parent[ch], rnd[ch] = b.q, b.zncc, b.status, pa, r
        ok = np.asarray(b.accepted, dtype=bool)
        candidate[ch[ok]] = False
        solved[ch] = True
        wave = ch[ok].tolist()
        if progress is not None:
            progress(int(np.count_nonzero(solved)), total)
    return Guide(nodes, q, status, zncc, parent, rnd, seeds, key)
