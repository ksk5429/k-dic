"""The per-position seed documents of a run (lane KDIC-WRITERS item (3); lead rulings 132 (c) Q1, 137 (d)(3),
148 (b)(5); KR-042 (a), (d)).

Provenance: written by the KDIC-WRITERS builder from the rulings above and core/seed.py (specification level and
K-DIC's own code); no third-party code.

`core.seed.find_seeds` takes the given positions (`Seeding.positions`) as one candidate tier and returns at the first
accepted unique seed, so the later positions are never tried. Here, after the frame's seed is chosen and its guide
built, every given position is tried: its nearest valid guide node (`seed_lattice._snap`, Chebyshev, ties by index),
searched by FFT-ZNCC at the trial angles and refined by the guide solve, with the acceptance, uniqueness and
second-match rules of `core.seed._attempt`. There is no feature or guide-neighbour fallback here. The tries call the
pair solver directly (not the run's `seed.Attempts`), and guide solves write nothing the run reads
(`PairSolver._gated` is written by run-basis solves only), so the run's seeds, guide and result do not move. Positions
that snap to one node share one try. The documents go into the result's blocks["seeding"] and the result file's
`meta.seeding` (kdic-seeding/1, amendment rsv2-a2 of RESULTS_SCHEMA_v2); a run without given positions has none.
Cost: one FFT-ZNCC search per distinct node, at the trial angles, plus its guide solves, per frame. So the tries are
opt-in (lead ruling 155 (d)(1)): the frame loop calls `position_docs` and `with_block` only when the run's context asks
(`FrameContext.seed_records`, set by `k-dic analyse --seed-records`); otherwise no position is tried and the result
has no seeding record.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from kdic.core import seed
from kdic.core.seed_lattice import _snap

SCHEMA = "kdic-seeding/1"
METHOD = "fft_zncc"
RULE = ("each given position (Seeding.positions, in the order given) is tried after the frame's seed was chosen: its "
        "nearest valid guide node (Chebyshev, ties by index), FFT-ZNCC over the current image at the trial angles, "
        "refined by the guide solve, with the acceptance, uniqueness and second-match rules of core/seed.py; no "
        "feature or guide-neighbour fallback; the tries change no seed, guide or result. used: the frame's seed of "
        "the component is this node")


def _num(value) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _doc(position, nodes, k: int, tried, used: dict) -> dict:
    s, accepted, _ = tried
    q = np.asarray(s.q, dtype=np.float64)
    shift = [_num(q[0]), _num(q[3])] if accepted else None
    return {"position": [float(position[0]), float(position[1])], "node": int(k),
            "node_xy": [int(nodes.xs[k]), int(nodes.ys[k])], "component": int(s.component), "method": s.method,
            "accepted": bool(accepted), "ambiguous": bool(s.ambiguous), "refused": bool(s.refused),
            "zncc": _num(s.zncc), "uniqueness": _num(s.uniqueness), "angle_deg": _num(s.angle_deg),
            "translation_px": shift, "used": used.get(int(s.component)) == int(k)}


def _no_node(position) -> dict:
    return {"position": [float(position[0]), float(position[1])], "node": -1, "node_xy": None, "component": None,
            "method": METHOD, "accepted": False, "ambiguous": False, "refused": True, "zncc": None,
            "uniqueness": None, "angle_deg": None, "translation_px": None, "used": False}


def position_docs(solver, nodes, seeding, seeds, *, job_key: str, cancel=None, window: int | None = None) -> list[dict]:
    """One document per given position of `seeding` (in the order given) for the frame whose pair `solver` holds,
    guide nodes `nodes` and chosen `seeds`; [] when no position is given. window: the run's seed search window
    (`AnalysisSettings.seed_window`: S under compat's OpteCAL seed, as before route A; lead ruling 196 (b) Q4); None:
    route A's max(S, 21)."""
    if not seeding.positions:
        return []
    valid = np.flatnonzero(nodes.valid & (nodes.component >= 0))
    if valid.size == 0:
        return [_no_node(p) for p in seeding.positions]
    ctx = seed._Pair(solver, seeding, job_key, window)
    used = {int(s.component): int(s.node) for s in seeds if not s.refused}
    tried: dict[int, tuple] = {}
    out = []
    for p in seeding.positions:
        k = _snap(nodes, valid, [p])[0]
        if k not in tried:
            tried[k] = seed._attempt(ctx, nodes, k, int(nodes.component[k]), ctx.angles, METHOD, cancel)
        out.append(_doc(p, nodes, k, tried[k], used))
    return out


def with_block(result, seeding, frames: list[list[dict]], *, window: int | None = None, subset: int | None = None):
    """`result` with blocks["seeding"] (kdic-seeding/1) when positions were given, else unchanged. window, subset: the
    run's seed search window and measurement subset in px (route A, D-150a), as seed_window_px and
    measurement_subset_px when given."""
    if not seeding.positions:
        return result
    block = {"schema": SCHEMA, "rule": RULE, "positions": [[float(x), float(y)] for x, y in seeding.positions],
             "frames": [list(docs) for docs in frames]}
    if window is not None:
        block = {**block, "seed_window_px": int(window), "measurement_subset_px": int(subset)}
    return dataclasses.replace(result, blocks={**result.blocks, "seeding": block})
