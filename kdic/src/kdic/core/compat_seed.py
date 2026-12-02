"""The integer TM_SQDIFF_NORMED seed in a 500 px box: OpteCAL 1.0.8's seed (KR-140; plan S7b track X, X1;
`Compat.tm_sqdiff_seed`).

Provenance: written by the S7b X author from OPERATION_SPEC.md (OS) C30, C16, C20 and C28 at specification level,
through the extracted brief plans/briefs/S7B_X_BRIEF.md; no OpteCAL source or output, no third-party code (OpenCV's
`matchTemplate`, a declared runtime dependency, KR-151, computes the score). Owner: the X author alone.

The match (OS C30): the S x S template around the node (x, y) in the reference is matched with TM_SQDIFF_NORMED
inside a square window of the current image centred on the node, 2 floor(W/2) px wide (OS C20, its verifier's note;
W the box, 500 px, OS C16), its first column x - floor(W/2) ([Inf]: the side of the odd pixel is not in OS),
clipped to the image; the best integer location (the smallest score, the first in raster order on a tie) is the
translation guess. Both images are matched as float32 (OS C13: OpteCAL converts the images to float). OpenCV runs
with one thread under `seed_features`' lock, as S7's ORB path (determinism, KR-044).
The seed: the guess (u, v) with zero gradients is refined and accepted by K-DIC's solver (`PairSolver.solve(...,
guide=True)`, the ARCH 6.1 acceptance), as every seed of core/seed.py; method "tm_sqdiff"; no trial rotation and no
uniqueness score (NaN; OpteCAL computes none, so no ambiguity test). `find_seeds` gives one seed per ROI component
from the candidates `core.seed` picks (the given positions snapped to nodes, else the automatic texture order): the
first accepted, else the first attempt, refused (`core.seed.find_seeds`' rules without the FFT search, the
uniqueness and the feature fallback).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from kdic.core import seed as kseed
from kdic.core import seed_features as sf
from kdic.core import seed_search as ss
from kdic.core.fieldtypes import Seed, raise_if_cancelled

if TYPE_CHECKING:
    from kdic.core.fieldtypes import GuideNodes
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import Seeding

SEED_BOX = 500               # the search box's default width (OS C16, C22)
METHOD = "tm_sqdiff"


def tm_sqdiff_match(reference, current, x: int, y: int, size: int, *, box: int = SEED_BOX) -> tuple[int, int]:
    """(mx, my): the integer centre in `current` of the best TM_SQDIFF_NORMED match of the `size` x `size` template
    of `reference` centred on (x, y), searched in the window of width 2 floor(box / 2) centred on (x, y) and clipped
    to the image (module docstring)."""
    ref = np.asarray(reference, dtype=np.float32)
    cur = np.asarray(current, dtype=np.float32)
    h, w = cur.shape
    half, x, y = int(size) // 2, int(x), int(y)
    if 2 * (int(box) // 2) <= int(size):
        raise ValueError(f"seeding: the TM_SQDIFF_NORMED box {box} px is not wider than the subset {size} px "
                         "(OS C30); fix: give a box of at least the subset size + 1 (the default 500)")
    if not (half <= x < ref.shape[1] - half and half <= y < ref.shape[0] - half):
        raise ValueError(f"seeding: the template at ({x}, {y}) leaves the reference image; fix: seed a node whose "
                         "subset lies inside the image")
    template = np.ascontiguousarray(ref[y - half:y + half + 1, x - half:x + half + 1])
    b = int(box) // 2
    x0, x1, y0, y1 = max(x - b, 0), min(x + b, w), max(y - b, 0), min(y + b, h)
    if x1 - x0 < size or y1 - y0 < size:
        raise ValueError(f"seeding: the TM_SQDIFF_NORMED window at ({x}, {y}) clipped to the image is smaller than "
                         f"the subset {size} px; fix: use a smaller subset or another seed node")
    window = np.ascontiguousarray(cur[y0:y1, x0:x1])
    with sf._CV_LOCK:
        previous = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            score = cv2.matchTemplate(window, template, cv2.TM_SQDIFF_NORMED)
        finally:
            cv2.setNumThreads(previous)
    flat = int(np.argmin(np.where(np.isfinite(score), score, np.inf)))      # first minimum in raster order
    ry, rx = divmod(flat, score.shape[1])
    return x0 + rx + half, y0 + ry + half


def tm_sqdiff_seed(solver: PairSolver, nodes: GuideNodes, node: int, *, box: int = SEED_BOX,
                   cancel=None) -> tuple[Seed, bool]:
    """(seed, accepted by the solver) of one node: the integer match refined by `solver.solve(..., guide=True)`."""
    x, y = int(nodes.xs[node]), int(nodes.ys[node])
    pair = solver.pair
    mx, my = tm_sqdiff_match(pair.reference, pair.current, x, y, int(solver.geometry.size), box=box)
    raise_if_cancelled(cancel)
    q0 = np.array([[float(mx - x), 0.0, 0.0, float(my - y), 0.0, 0.0]])
    batch = solver.solve(np.array([float(x)]), np.array([float(y)]), q0, guide=True)
    q = np.asarray(batch.q[0], dtype=np.float64)
    angle = ss.warp_angle_deg(q, solver.geometry.scale)
    accepted = bool(batch.accepted[0])
    return Seed(int(node), q, float(batch.zncc[0]), math.nan, 0.0 if math.isnan(angle) else angle, METHOD,
                int(nodes.component[node]), False, not accepted), accepted


def find_seeds(solver: PairSolver, nodes: GuideNodes, seeding: Seeding, *, job_key: str,
               cancel=None) -> tuple[Seed, ...]:
    """One TM_SQDIFF_NORMED seed per ROI component of `nodes` (component order); the signature of
    `core.seed.find_seeds` (job_key: unused, the match draws no random number)."""
    del job_key
    if solver.guide_basis.family != "affine6":
        raise ValueError(f"seeds are affine6 warps; the guide family is {solver.guide_basis.family}")
    raise_if_cancelled(cancel)
    valid = np.flatnonzero(nodes.valid & (nodes.component >= 0))
    n_comp = int(nodes.component.max()) + 1 if nodes.n and nodes.component.max() >= 0 else 0
    snapped = kseed._snap(nodes, valid, seeding.positions)
    scores = ss.texture_scores(solver.pair.tables.fx, solver.pair.tables.fy, solver.geometry,
                               nodes.xs[valid], nodes.ys[valid]) if valid.size else np.zeros(0)
    out = []
    for comp in range(n_comp):
        mine = nodes.component[valid] == comp
        given = [k for k in snapped if nodes.component[k] == comp]
        candidates = given or ss.candidate_order(scores[mine], valid[mine], kseed.MAX_CANDIDATES).tolist()
        out.append(_component(solver, nodes, comp, candidates, cancel))
    return tuple(out)


def _component(solver, nodes, comp: int, candidates: list[int], cancel) -> Seed:
    if not candidates:
        nan = math.nan
        return Seed(-1, np.full(6, nan), nan, nan, nan, METHOD, comp, False, True)
    first = None
    for node in candidates:
        raise_if_cancelled(cancel)
        seed, accepted = tm_sqdiff_seed(solver, nodes, node, cancel=cancel)
        if accepted:
            return seed
        first = seed if first is None else first
    return first
