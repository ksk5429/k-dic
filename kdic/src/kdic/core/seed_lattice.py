"""Seeding's given positions on the guide lattice: snapping, the guide-neighbour fallback's rings (D-92a item C, lead
ruling 35 (c), L3) and the run's sentence for a seed found by it (lead ruling 72 (f)). Internal to core/seed.py, which
imports every name back, so `kdic.core.seed._snap`, `_neighbours` and `neighbour_note` stay where they were; and the
seed's initial warp at a node from a window match (`_start`, moved by unit MERGE3A for KR-155).

Provenance: moved unchanged from core/seed.py (KR-155's 400-line limit, plan invariant I10; the TRAIN3 fixer, lead
ruling 77 (e)); written there by the S7 interface builder, the S7 track A builder and lane lowc-land from
plans/S7_LAB_TRACKS.md sections 1-2 and lead rulings 35 (c) and 72 (f) (specification level); no third-party code.
The rules are core/seed.py's docstring ("Guide-neighbour fallback").
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import seed_search as ss
from kdic.core.grid import OFFSETS

if TYPE_CHECKING:
    from kdic.core.fieldtypes import GuideNodes
    from kdic.core.seed import Attempts
    from kdic.settings import Seeding


def neighbour_note(frame: int, attempts: Attempts, nodes: GuideNodes, seeding: Seeding, seeds) -> str | None:
    """The run's sentence for each seed of `seeds` (found through `attempts`) that came from the guide-neighbour
    fallback (L3; lead ruling 72 (f)): the node used, the given position whose node the solver accepted at no attempt
    and whose ring held it (the first such, in the order given, as `_with_neighbours` builds the rings); None when no
    seed did."""
    valid = np.flatnonzero(nodes.valid & (nodes.component >= 0))
    origin, out = _origins(nodes, valid, seeding.positions), []
    for s in seeds:
        if s.refused or s.node < 0 or s.node in origin:
            continue
        failed = [k for k in origin if nodes.component[k] == s.component and
                  (int(nodes.xs[k]), int(nodes.ys[k])) not in attempts.accepted]
        k = next((k for k in failed if s.node in _neighbours(nodes, k, origin[k])), None)
        if k is not None:
            px, py = origin[k]
            out.append(f"frame {frame}, ROI component {s.component}: the seed is guide node {s.node} at "
                       f"({int(nodes.xs[s.node])}, {int(nodes.ys[s.node])}), from the guide-neighbour fallback (L3, "
                       f"KR-042) of the given position ({px:g}, {py:g}): the solver accepted no seed at its node {k} "
                       f"at ({int(nodes.xs[k])}, {int(nodes.ys[k])})")
    return "; ".join(out) or None


def _snap(nodes: GuideNodes, valid: np.ndarray, positions) -> list[int]:
    """Each position's nearest valid node (Chebyshev, ties by index), in the order given, without repeats."""
    out: list[int] = []
    if valid.size == 0:
        return out
    vx, vy = nodes.xs[valid].astype(np.float64), nodes.ys[valid].astype(np.float64)
    for px, py in positions:
        k = int(valid[int(np.argmin(np.maximum(np.abs(vx - px), np.abs(vy - py))))])
        if k not in out:
            out.append(k)
    return out


def _origins(nodes: GuideNodes, valid: np.ndarray, positions) -> dict[int, tuple[float, float]]:
    """Given node -> the first position that snapped to it, in the order given (L3's ring order)."""
    origin: dict[int, tuple[float, float]] = {}
    for p in positions if valid.size else ():
        origin.setdefault(_snap(nodes, valid, [p])[0], (float(p[0]), float(p[1])))
    return origin


def _cells(nodes: GuideNodes, node: int) -> dict[tuple[int, int], int]:
    """Lattice cell (column, row) relative to `node` -> node index, for the nodes 4-connected to it: the frame-0
    lattice read from the orthogonal columns of `GuideNodes.neighbours` (moved centres in incremental mode do not
    change it)."""
    offsets = enumerate(OFFSETS[nodes.neighbours.shape[1]])
    ortho = [(col, off) for col, off in offsets if abs(off[0]) + abs(off[1]) == 1]
    cell, queue = {node: (0, 0)}, [node]
    for k in queue:
        cx, cy = cell[k]
        for col, (dx, dy) in ortho:
            n = int(nodes.neighbours[k, col])
            if n >= 0 and n not in cell:
                cell[n] = (cx + dx, cy + dy)
                queue.append(n)
    return {c: k for k, c in cell.items()}


def _neighbours(nodes: GuideNodes, node: int, position: tuple[float, float]) -> list[int]:
    """The eight guide-lattice neighbours of `node` (L3): valid, in its component, by Chebyshev distance from
    `position` to their centres, ties by index. Each is read directly from the lattice (lead ruling 72 (f)): its
    column of `GuideNodes.neighbours` (OFFSETS order) where the table has one, else (four columns, a diagonal) its
    lattice cell, so a diagonal is found when both orthogonal nodes between are missing (an ROI notch)."""
    step = {off: col for col, off in enumerate(OFFSETS[nodes.neighbours.shape[1]])}
    cells = None
    ring = set()
    for off in OFFSETS[8]:
        if off in step:
            k = int(nodes.neighbours[node, step[off]])
        else:
            cells = _cells(nodes, node) if cells is None else cells
            k = cells.get(off, -1)
        if k >= 0 and k != node and nodes.valid[k] and nodes.component[k] == nodes.component[node]:
            ring.add(k)
    px, py = position
    return sorted(ring, key=lambda k: (max(abs(float(nodes.xs[k]) - px), abs(float(nodes.ys[k]) - py)), k))


def _start(mx: int, my: int, cx: int, cy: int, x: int, y: int, angle_deg: float, scale: float) -> np.ndarray:
    """The initial warp at node (x, y) of the integer match (mx, my) of the window centred at (cx, cy), at the trial
    rotation: d(x) = (m - c) + (R - I)(x - c); at the window centre itself, today's (m - x) unchanged."""
    if (cx, cy) == (x, y):
        return ss.similarity_q(float(mx - x), float(my - y), angle_deg, scale)
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    dx, dy = float(x - cx), float(y - cy)
    return ss.similarity_q(float(mx - cx) + (c - 1.0) * dx - s * dy, float(my - cy) + s * dx + (c - 1.0) * dy,
                           angle_deg, scale)
