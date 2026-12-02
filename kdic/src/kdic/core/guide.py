"""The level-1 guide: its key and the batched top-K reliability-guided propagation (plan S7; KR-041, KR-044, KR-131;
ARCH 6.2; W13, N12).

Provenance: written by the S7 interface builder (step I0) and completed by the S7 track B builder from
plans/S7_LAB_TRACKS.md sections 1-3 and KDIC_ARCHITECTURE.md 6.2 (specification level; classical reliability-guided
DIC after Pan 2009 through ARCH 6.2 and KR-041); no third-party code. A signature change is the lead's, announced by
notes file (kdic/tests/test_s7_interfaces.py pins them).

Rules (S7_LAB_TRACKS 2): a heap of (-ZNCC, node index); a round pops at most K = `Propagation.batch` accepted nodes; an
unassigned valid neighbour takes the first popped node that reaches it as its parent (neighbours in the column order
of `GuideNodes.neighbours`); all assigned neighbours are solved in one `PairSolver.solve(..., guide=True)` batch from
the parent's warp transported to them; each node is solved once; non-accepted nodes are not pushed. K = 1 is
classical RG (test B4 proves the equivalence). Accepted seeds are taken as solved (round 0, parent -1); refused seeds
are recorded and start nothing. The guide is a pure function of its key, independent of the thread count, the
requested step and the point set.

The key (`guide_key`) hashes, as canonical JSON: the pair's image sha256s and full scale, the ROI mask (its shape and
packed bits, or none), the chain (the previous pair's key in incremental mode, else ""), GPG rows A2 (image
filtering) and A4 (interpolant), A5 (criterion), the applied acceptance rule, the noise document, the subset (A6),
the guide family, g (its value, so "auto" equals ceil(S / 2)), K, the neighbourhood, the breadth-first switch, the
seeding and solver settings, the solver method (IC-GN or FA-GN), the compat switches the solver reads, the execution
profile and an active KDIC_MUTANT, and, for a pair that has them (the robust profile only), D-166e's clip maps
(unit FIX-GATE2). Not hashed: the requested step and point set, the thread count, the chunk size, the
retry ladder and the run's shape-function family (the guide family is affine-6 for every run family of 1.0), so a
sweep over those shares one guide (KR-131).
"""
from __future__ import annotations

import hashlib
import heapq
import math
from typing import TYPE_CHECKING

import numpy as np

import kdic._testing as _testing
from kdic.core import compat_wave, seed_doubt
from kdic.core.fieldtypes import Guide, raise_if_cancelled
from kdic.settings import canonical_json
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.core.fieldtypes import GuideNodes, Seed
    from kdic.core.pairsolve import PairSolver
    from kdic.settings import AnalysisSettings

KEY_SCHEMA = "kdic-guide-key/1"
_REACHED, _UNREACHED = int(Status.CONVERGED), int(Status.NOT_REACHED)


def _plain(obj):
    """A JSON-safe copy: numpy scalars and arrays as Python values, non-finite floats as their repr text."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else repr(float(obj))
    return obj


def _roi_token(mask) -> dict | None:
    if mask is None:
        return None
    m = np.asarray(mask, dtype=bool)
    return {"shape": list(m.shape), "sha256": hashlib.sha256(np.packbits(m, axis=None).tobytes()).hexdigest()}


def _clip_token(clip) -> dict | None:
    if clip is None:
        return None
    a = np.ascontiguousarray(clip)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def guide_key(solver: PairSolver, settings: AnalysisSettings, chain: str = "") -> str:
    """The 64-hex guide key of one pair: sha256 of the pair's image sha256s, the frame-0 ROI (or, with `chain`, the
    previous pair's key: incremental mode), GPG rows A2 and A4, the applied acceptance rule, the noise document, the
    subset, the guide family, g, K, the neighbourhood, the seeding and solver settings and the execution profile.
    A pair with D-166e's clip maps (`ImagePair.ref_clip`, `cur_clip`: the robust profile only) also hashes them
    ("clipping"), because the guide is solved on the pair they filled; a pair without one (every strict pair) hashes
    no "clipping" entry (unit FIX-GATE2, ruling 240). A strict key is no longer lane/aud2-engine 998e21cb's: unit
    FRZ-KACC-V moved it, because the applied rule's label is hashed with the rule (FR1 G3b).
    Not hashed: the requested step and point set, the thread count (W13, KR-044)."""
    d = settings.to_dict()
    propagation = {k: v for k, v in d["propagation"].items() if k != "retry_ladder"}
    propagation["guide_step"] = settings.guide_step
    payload = {
        "schema": KEY_SCHEMA, "images": list(solver.image_sha256), "full_scale": solver.pair.full_scale,
        "roi": _roi_token(solver.roi_mask), "chain": str(chain), "image_filtering": d["image_filtering"],
        "interpolant": d["interpolant"], "criterion": d["criterion"], "acceptance": solver.rule.to_dict(),
        "noise": solver.noise_doc, "subset": d["subset"], "propagation": propagation, "seeding": d["seeding"],
        "solver": d["solver"], "method": d["shape_function"]["solver"], "compat": d["compat"],
        "profile": solver.execution.profile, "mutant": _testing.active_mutant(),
    }
    clips = (getattr(solver.pair, "ref_clip", None), getattr(solver.pair, "cur_clip", None))
    if any(c is not None for c in clips):
        payload["clipping"] = [_clip_token(c) for c in clips]
    token = getattr(solver, "first_warp_token", None)
    if token is not None:                    # a motion-predicted first warp (`Motion`): the seeds may depend on it
        payload["first_warp"] = token
    return hashlib.sha256(canonical_json(_plain(payload)).encode("ascii")).hexdigest()


def _check(nodes: GuideNodes, seeds, settings: AnalysisSettings) -> list[Seed]:
    p = settings.propagation
    if nodes.neighbours.shape[1] != p.neighbourhood:
        raise ValueError(f"the nodes carry {nodes.neighbours.shape[1]} neighbour columns, the settings ask for "
                         f"neighbourhood {p.neighbourhood}")
    grow, seen = [], set()
    for s in seeds:
        if s.refused:                                    # recorded in the guide, starts nothing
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


def build_guide(solver: PairSolver, nodes: GuideNodes, seeds: tuple[Seed, ...], settings: AnalysisSettings, *,
                key: str, progress=None, cancel=None) -> Guide:
    """Grow the guide over the valid `nodes` from the accepted (not refused) `seeds`.

    progress: None or progress(done, total) after each round (done = nodes solved so far, seeds included; total =
    valid nodes); cancel: checked before each round (raises `Cancelled`).
    """
    seeds = tuple(seeds)
    solver = seed_doubt.lenient(solver, seeds, settings, nodes.xs, nodes.ys, nodes.component)   # T8-SEED (c)
    if settings.propagation.breadth_first or _testing.mutant_is("T5"):     # track X (KR-140; teeth T5)
        return compat_wave.breadth_first_guide(solver, nodes, seeds, settings, key=key, progress=progress,
                                               cancel=cancel)
    grow = _check(nodes, seeds, settings)
    n, k = nodes.n, settings.propagation.batch
    q, zncc = np.full((n, 6), np.nan), np.full(n, np.nan)
    status, parent, rnd = np.full(n, _UNREACHED, np.int8), np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    taken = ~np.asarray(nodes.valid, dtype=bool)          # solved, assigned or not solvable
    heap: list[tuple[float, int]] = []
    for s in grow:
        q[s.node], zncc[s.node], status[s.node], rnd[s.node], taken[s.node] = s.q, s.zncc, _REACHED, 0, True
        heapq.heappush(heap, (-s.zncc, s.node))
    total, done, r = int(np.count_nonzero(nodes.valid)), len(grow), 0
    neighbours, xs, ys = nodes.neighbours, nodes.xs, nodes.ys
    while heap:
        raise_if_cancelled(cancel)
        r += 1
        popped = [heapq.heappop(heap)[1] for _ in range(min(k, len(heap)))]
        children, parents = [], []
        for p in popped:
            for c in neighbours[p]:
                if c >= 0 and not taken[c]:
                    taken[c] = True
                    children.append(int(c))
                    parents.append(p)
        if children:
            ch, pa = np.array(children), np.array(parents)
            q0 = solver.transport(q[pa], (xs[ch] - xs[pa]).astype(np.float64), (ys[ch] - ys[pa]).astype(np.float64),
                                  into="guide")
            b = solver.solve(xs[ch].astype(np.float64), ys[ch].astype(np.float64), q0, guide=True)
            q[ch], zncc[ch], status[ch], parent[ch], rnd[ch] = b.q, b.zncc, b.status, pa, r
            ok = b.accepted
            for c, z in zip(ch[ok].tolist(), b.zncc[ok].tolist()):
                heapq.heappush(heap, (-z, c))
            done += len(children)
        if progress is not None:
            progress(done, total)
    return Guide(nodes, q, status, zncc, parent, rnd, seeds, key)


# ------------------------------------------------------------------ the motion-predicted first warp (T8-SEED (b))
class Predicted:
    """A pair solver that carries the motion-predicted first warp of its guide nodes: every attribute is the solver's
    own; first_warp = (q (n, 6) scaled affine6, ok (n,) bool); first_warp_token: their sha256, hashed by `guide_key`."""

    def __init__(self, solver, first_warp: tuple[np.ndarray, np.ndarray]) -> None:
        self._solver, self.first_warp = solver, first_warp
        q, ok = first_warp
        self.first_warp_token = hashlib.sha256(np.ascontiguousarray(np.where(ok[:, None], q, 0.0)).tobytes()
                                               + np.packbits(ok).tobytes()).hexdigest()

    def __getattr__(self, name):
        return getattr(self._solver, name)


class Motion:
    """The guides of the last two frames of a run, for the first warp of the next one (unit T8-SEED item (b);
    R8-BENCH item 6). pairs, guides: the run's own lists of (k, r) and Guide per solved frame (`core.frame_loop`
    appends to both; read here, never changed), or new empty lists; `record(r, k, guide)` appends one frame (image k
    against reference image r); `first_warp(r, k)` extrapolates to the pair (r, k), None when the run knows no
    increment for it:
    - the same reference as the last frame: its warp, plus its change since the frame before when that one had the
      same reference (the warp goes on at its last rate);
    - the last frame as the reference: the last increment, which is the last warp when the last frame was solved
      against the frame before it (or was the run's first), else the last change against a common reference.
    ok marks the nodes accepted in every guide used. The prediction is a trial shape of `core.seed_stretch`, never a
    result: with `Seeding.rescue.predict` it is tried only after the ordinary seed search has failed."""

    def __init__(self, pairs: list | None = None, guides: list | None = None) -> None:
        self._pairs = [] if pairs is None else pairs
        self._guides = [] if guides is None else guides

    def record(self, r: int, k: int, g: Guide) -> None:
        self._pairs.append((int(k), int(r)))
        self._guides.append(g)

    @property
    def _last(self) -> list[tuple[int, int, Guide]]:
        n = min(len(self._pairs), len(self._guides))
        return [(int(r), int(k), g) for (k, r), g in zip(self._pairs[max(n - 2, 0):n], self._guides[max(n - 2, 0):n],
                                                         strict=True)]

    def first_warp(self, r: int, k: int) -> tuple[np.ndarray, np.ndarray] | None:
        if not self._last:
            return None
        r1, k1, g1 = self._last[-1]
        q1, ok1 = np.asarray(g1.q, dtype=np.float64), np.asarray(g1.status) == _REACHED
        change = None
        if len(self._last) == 2 and self._last[0][0] == r1:
            g2 = self._last[0][2]
            if np.shape(g2.q) != q1.shape:
                return None
            change = (q1 - np.asarray(g2.q, dtype=np.float64), ok1 & (np.asarray(g2.status) == _REACHED))
        if r == r1:
            return (q1, ok1) if change is None else (q1 + change[0], change[1])
        if r != k1:
            return None
        if len(self._last) == 1 or self._last[0][1] == r1:
            return q1, ok1
        return change

    def predicting(self, solver, r: int, k: int, settings: AnalysisSettings):
        """`solver` itself, or with `Seeding.rescue.predict` and a known prediction for the pair (r, k) its
        `Predicted` view."""
        rescue = settings.seeding.rescue
        first = self.first_warp(r, k) if rescue is not None and rescue.predict else None
        return solver if first is None else Predicted(solver, first)
