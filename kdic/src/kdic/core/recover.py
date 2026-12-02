"""Recovery of lost points in the chained references (TRAIN8 unit RQ3; D-166 to D-166e), after GeoPIV-RG (Stanier,
Blaber, Take and White 2016, CGJ 53: a seed by NCC over the whole image for every target image, a queue guided by
ZNCC, an automatic reference update when the correlation weakens; after Pan, Wu and Xia 2012).

Provenance: written by the RQ3 builder from the author's D-166e ("yes loosen the rules because its too strict and
sensitive. i want robust and reliable results generation instead of accuracy with poor result") and the R8-BENCH and
R8-CODE notes of 11 Nov 2026; no third-party code. It replaces KR-051 (b)'s "a point not accepted at frame j is not
solved from frame j + 1 on" in every chained mode (incremental, partitioned, leapfrog, automatic); the single
reference is unchanged.

Rules, applied by `core.frame_loop` at every chained frame f:
(1) the pair (f, r) attempts every point alive at its reference r, so a point lost at frame j comes back in a later
    pair whose reference still holds it;
(2) `share` = the points alive after the pair / the points alive at r. Below MIN_ALIVE_SHARE [prop] the frame is
    solved again against the last good frame, then frame 0 (`Book.retries`), each through the whole-image FFT-ZNCC
    seed search of `core.seed` (KR-043), the coarse whole-field estimate that keeps a large step; the attempt with the
    most alive points is kept, the first on a tie. A frame below the share is not good: no later frame references it,
    the next frames reference the last good frame instead (`Book.reference`). The automatic update keeps its own
    trigger (KR-050), so rule (2) does not apply to it;
(3) the points still lost are re-acquired against frame 0 (`reacquire`): each starts from the composed track of its
    nearest alive point (Euclidean distance in frame 0, then the next, up to 1 + Propagation.retry_ladder), whose
    displacement and gradient are transported to it (`PairSolver.transport`), and is solved and accepted by that
    pair's own solver and rule; a point whose subset the saturation rule masks (`_masked`, the D-166e rule of
    `frame_hooks._masks`: fewer than `pixel_mask.MIN_USABLE_SHARE` of its pixels usable) stays lost, a re-acquired
    point whose subset holds a saturated or left-out pixel carries Flag.SATURATED and its "saturated_share", and a point the discontinuity tests withheld, at this frame or earlier, is never
    re-acquired (a crack does not heal: it comes back only through rule (1), in a pair whose tests judge it, D-81a).
    Lost guide nodes are re-acquired the same way with the guide family, so the guide
    does not dwindle. A re-acquired point carries the pair's own warp and WG block (its chain restarts at frame 0)
    and states, per component, hypot(the pair's own sigma, its closure step): the direct (0, f) value minus the
    chained value it was started from (TRAIN9 unit T9-SIGMA, gap G22a; THEORY_CHECK items 3 and 4: a bias the pair
    shares is seen only against another reference, and one of the two values is off by at least half their
    difference). Where that start itself stands on a frame-0 re-acquisition (it was re-acquired at an earlier photo
    and chained on since; `Book.direct`), it is not a chained value in that sense: a bias the two frame-0 pairs
    share cancels in the step, so the value also states its start's stated variance, which holds the start's own
    step (fix unit T9-SIGMA-G: sigma = hypot(the pair's sigma, the step, the start's stated sigma); the value is off
    by at most its step plus its start's error; with a chained start nothing is added). The frame's discontinuity
    tests do not judge a re-acquired value, the next pair's do. Under `Discontinuity.keep`
    (T8-DISC, D-167c) a flagged point keeps its value and stays alive, so nothing is withheld: when a later frame loses it,
    it is re-acquired like any other point and comes back with Flag.JUMP, which keeps it out of strain and which
    its new chain carries (`reference.chain_marks`, which `core.frame_loop` calls after this module); its sigma is
    then the pair (0, f)'s own;
(4) a point alive at frame f that was not alive at frame f - 1, or whose value at frame f is a re-acquisition
    (rule (3)), carries Flag.RECOVERED; a re-acquired point keeps the SATURATED bit of the pair that masked it;
    `lost_at` is the frame of its latest loss, -1 while alive. Nothing is interpolated: every value of a recovered point is measured.
The run states every frame below the share and every moved reference in labels["warnings"], and the reference block's
"recovery" item (`Book.block`) records per frame the planned and used reference, the share and the counts.

The four rules are the robust profile's (unit FIX-GATE, ruling 240 D1). Under the strict profile (`Book.recovers`
False; `core.frame_loop` then calls neither `retry` nor `frame` nor `Book.close`, nor `Book.block`) the loop is
lane/aud2-engine 998e21cb's: validity is cumulative (`base`: a point lost at any earlier frame is
not alive, KR-051 (b)), no frame is solved again, nothing is re-acquired, no reference moves and the run has no
"recovery" record and no sentence of this module.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from kdic.core import adaptive_recover, rebuilt_marks, seed
from kdic.core.frame_context import loosened
from kdic.core.reference import Track
from kdic.status import Flag, Status

MIN_ALIVE_SHARE = 0.5      # [prop] D-166e: a frame keeping a smaller share of its reference's points is solved again
RULE = ("D-166e (TRAIN8 RQ3, after GeoPIV-RG): a point alive at the reference is attempted again; a frame keeping "
        f"fewer than {MIN_ALIVE_SHARE:.0%} of its reference's points is solved again against the last good frame, "
        "then frame 0, and is never a reference; the points still lost are re-acquired against frame 0 from their "
        "nearest alive points; a point alive again carries Flag.RECOVERED")


def base(track: Track, alive, lost_at, context) -> Track:
    """The track a chained pair starts from: track_r itself under the robust profile (rule (1)); under the strict
    profile track_r with the run's cumulative validity, a point lost at any earlier frame not alive (KR-051 (b),
    998e21cb's `frame_loop._base`; FIX-GATE)."""
    return track if loosened(context) else dataclasses.replace(track, alive=track.alive & alive, lost_at=lost_at)


def share(track: Track, ref_alive) -> float:
    """The points alive in `track` over the points alive at the reference (0 when the reference holds none)."""
    n = int(np.count_nonzero(ref_alive))
    return int(np.count_nonzero(track.alive)) / n if n else 0.0


@dataclass
class Book:
    """The run's recovery record: the good frames (frame 0 is), the last good frame and the per-frame items."""

    moves: bool = True              # False with the automatic update: rule (2) moves no reference
    recovers: bool = True           # False under the strict profile: `core.frame_loop` applies no rule here
    cracked: np.ndarray | None = None   # (P,) flagged by the level-1 tests at some frame (rule (3)): withheld as
    #                                     DISCONTINUITY and never re-acquired, or kept with Flag.JUMP (T8-DISC)
    good: dict = field(default_factory=lambda: {0: True})
    last_good: int = 0
    frames: list = field(default_factory=list)
    recovered: int = 0
    used: int | None = None         # the reference the frame's kept attempt was solved against (`retry`); None: the
    #                                 Book was not told (the automatic update, which `retry` does not see)
    direct: dict = field(default_factory=dict)      # T9-SIGMA-G: image -> (P,) bool, the value of that image's track
    #                                 stands on a frame-0 re-acquisition (rule (3)); only images with such a value

    def standing(self, alive) -> np.ndarray:
        """T9-SIGMA-G: (P,) bool, the value of the frame's solved track stands on a frame-0 re-acquisition: the
        record of the reference it was composed from (`used`), or, when the Book was not told the reference, of every
        image still held (a superset, so a stated sigma can then only be larger)."""
        images = list(self.direct) if self.used is None else [self.used] if self.used in self.direct else []
        out = np.zeros(np.shape(alive), dtype=bool)
        for image in images:
            out = out | self.direct[image]
        return out & alive

    def keep(self, image: int, record: np.ndarray, held) -> None:
        """T9-SIGMA-G: record `image`'s values that stand on a frame-0 re-acquisition; an image that is no longer
        `held` (the loop's tracks) is never a reference again and its record is dropped."""
        self.direct = {j: r for j, r in self.direct.items() if j in held}
        if record.any():
            self.direct[image] = record
        self.used = None

    def reference(self, planned: int) -> int:
        """Rule (2): the planned reference, or the last good frame when the planned one is not good."""
        return planned if self.good.get(planned, True) else self.last_good

    def retries(self, used: int) -> list[int]:
        """Rule (2): the references a frame below the share is solved against again, in order."""
        return [r for r in dict.fromkeys((self.last_good, 0)) if r != used]

    def close(self, f: int, planned: int, used: int, track: Track, ref_alive, tried, recovered: int,
              reacquired: int) -> list[str]:
        """Record frame f; returns the run's sentences for it (labels["warnings"])."""
        value, n_ref = share(track, ref_alive), int(np.count_nonzero(ref_alive))
        good = value >= MIN_ALIVE_SHARE
        self.good[f] = good
        self.last_good = f if good else self.last_good
        self.recovered += recovered
        self.frames.append({"frame": f, "planned": planned, "reference": used, "alive": int(track.alive.sum()),
                            "reference_alive": n_ref, "share": value, "good": good, "tried": list(tried),
                            "recovered": recovered, "reacquired": reacquired})
        out = []
        if used != planned and not tried:
            out.append(f"frame {f}: solved against the last good frame {used} instead of frame {planned}, which kept "
                       f"fewer than {MIN_ALIVE_SHARE:.0%} of its reference's points (D-166e)")
        if tried:
            again = ", ".join(f"frame {r}" for r in tried)
            kept = f"kept frame {used}" if used != planned else "no better"
            out.append(f"frame {f}: {int(track.alive.sum())} of {n_ref} points ({value:.0%}) stayed alive against "
                       f"frame {used}, below {MIN_ALIVE_SHARE:.0%} (D-166e); solved again against {again}: {kept}")
        if not good and self.moves:
            out.append(f"frame {f} is not used as a reference: later frames use the last good frame "
                       f"{self.last_good} (D-166e)")
        return out

    def block(self) -> dict:
        return {"rule": RULE, "min_alive_share": MIN_ALIVE_SHARE, "frames": self.frames, "recovered": self.recovered}


def retry(book: Book, att, out, ref_alive, again):
    """Rule (2) for one frame: (att, out, tried). out[2] is the attempt's composed track; again(r) solves the frame
    against reference r and returns (att, out); a retry whose seed is refused as ambiguous is skipped."""
    tried = []
    for r in [] if share(out[2], ref_alive(att.r)) >= MIN_ALIVE_SHARE else book.retries(att.r):
        try:
            a2, o2 = again(r)
        except seed.AmbiguousSeed:
            continue
        tried.append(r)
        if np.count_nonzero(o2[2].alive) > np.count_nonzero(out[2].alive):
            att, out = a2, o2
    book.used = att.r                       # T9-SIGMA-G: the kept attempt's track was composed from this reference
    return att, out, tried


# ------------------------------------------------------------------ rule (3): re-acquisition against frame 0
def _guide_q(track: Track, j, basis, scale: float) -> np.ndarray:
    """Scaled guide-family warps (n, 6) of the composed track at points j (u_x dX = q_ux dX / s, ARCH 6.2)."""
    f = track.F[j]
    terms = {"u": track.u[j], "u_x": (f[:, 0, 0] - 1.0) * scale, "u_y": f[:, 0, 1] * scale, "v": track.v[j],
             "v_x": f[:, 1, 0] * scale, "v_y": (f[:, 1, 1] - 1.0) * scale}
    q = np.zeros((j.size, basis.n_params))
    for name, value in terms.items():
        q[:, basis.param_names.index(name)] = value
    return q


def _judged(solver, b) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(masked, flagged, share) of the rule of `frame_hooks._masks` (D-166e, `pixel_mask.judge`) at the re-acquired
    subsets, with the pair (0, f)'s saturation maps and clip maps (RQ-MERGE: RQ2's rule, not the old margin)."""
    maps = tuple(getattr(solver, "saturation", (None, None)))
    pair = getattr(solver, "pair", None)
    clips = (getattr(pair, "ref_clip", None), getattr(pair, "cur_clip", None))
    return adaptive_recover.judge(solver, b, maps, clips)                # each point on the subset that solved it


def _masked(settings, solver, b) -> np.ndarray:
    """The MASKED part of `_judged` (settings: kept for the callers; the margin no longer applies, D-166e)."""
    del settings
    return np.asarray(_judged(solver, b)[0], dtype=bool)


def _saturation(solver, sol, items: dict, parts):
    """(sol, items) with RQ2's D-166e report at the re-acquired points: Flag.SATURATED where the subset holds a
    saturated or left-out pixel, and their "saturated_share" from the pair (0, f) (nothing doubtful is hidden)."""
    if not parts:
        return sol, items
    flags = np.array(sol.flags, copy=True)
    share = np.array(items["saturated_share"], dtype=np.float64, copy=True)
    for idx, b, _ in parts:
        _, flagged, sh = _judged(solver, b)
        flags[idx[np.asarray(flagged, dtype=bool)]] |= np.uint16(Flag.SATURATED)
        share[idx] = sh
        flags[idx] |= rebuilt_marks.bits(solver, b)            # unit X1-CHAN: 0 when nothing was rebuilt
    return dataclasses.replace(sol, flags=flags), {**items, "saturated_share": share}


def _take(b, keep: np.ndarray):
    return type(b)(**{f.name: getattr(b, f.name)[keep] for f in dataclasses.fields(b)})


def _with(track: Track, idx: np.ndarray, b, basis) -> Track:
    """`track` with the re-acquired points idx set from their frame-0 solution b (true-derivative params)."""
    col = lambda name: b.params[:, basis.param_names.index(name)]  # noqa: E731
    u, v, big_f, var_u, var_v, cov_uv, alive, lost_at = (np.array(a, copy=True) for a in (
        track.u, track.v, track.F, track.var_u, track.var_v, track.cov_uv, track.alive, track.lost_at))
    u[idx], v[idx] = col("u"), col("v")
    big_f[idx] = np.stack([np.stack([1.0 + col("u_x"), col("u_y")], -1), np.stack([col("v_x"), 1.0 + col("v_y")], -1)],
                          1)
    var_u[idx], var_v[idx], cov_uv[idx] = b.sigma_u ** 2, b.sigma_v ** 2, b.cov_uv
    alive[idx], lost_at[idx] = True, -1
    gc = track.gradient_cov
    if gc is not None:
        gc = np.array(gc, copy=True)
        gc[idx] = b.gradient_cov if b.gradient_cov.shape[1:] == (6, 6) else np.nan
    marks = track.marks
    if marks is not None:                       # a re-acquired point's chain restarts at frame 0: no mark carried
        marks = np.array(marks, copy=True)
        marks[idx] = 0
    return Track(u=u, v=v, F=big_f, var_u=var_u, var_v=var_v, cov_uv=cov_uv, alive=alive, lost_at=lost_at,
                 gradient_cov=gc, marks=marks)


def _closure(b, q0: np.ndarray, basis, start=None):
    """Rule (3)'s closure (TRAIN9 unit T9-SIGMA, gap G22a; THEORY_CHECK items 3 and 4): b with sigma_u, sigma_v ->
    hypot(the pair's sigma, the step), per component, the step being the direct (0, f) value minus the chained value
    it started from (q0, transported from the parent's composed track). start (fix unit T9-SIGMA-G): (on, var_u,
    var_v) of the parents; where `on` (the parent stands on a frame-0 re-acquisition, so the step cannot see a bias
    the two frame-0 pairs share) the parent's stated variance is added; a NaN variance adds nothing (as a NaN step);
    an infinite one gives a very large sigma; elsewhere the values are those of the rule above, bit for bit."""
    iu, iv = basis.param_names.index("u"), basis.param_names.index("v")
    du = np.nan_to_num(np.asarray(b.params[:, iu], dtype=np.float64) - q0[:, iu])
    dv = np.nan_to_num(np.asarray(b.params[:, iv], dtype=np.float64) - q0[:, iv])
    su, sv = np.hypot(b.sigma_u, du), np.hypot(b.sigma_v, dv)
    if start is not None:
        on, var_u, var_v = start
        su = np.where(on, np.hypot(su, np.sqrt(np.nan_to_num(var_u))), su)
        sv = np.where(on, np.hypot(sv, np.sqrt(np.nan_to_num(var_v))), sv)
    return dataclasses.replace(b, sigma_u=su, sigma_v=sv)


def reacquire(solver, track: Track, xs, ys, settings, *, guide: bool = False, among=None, direct=None):
    """Rule (3) on one track: (track, parts), parts a list of (idx, SolvedBatch, rung) of the points re-acquired against
    the solver's pair (frame 0, f). among: bool (n,) of the candidates (None: every point not alive). direct: bool
    (n,), the track's values that stand on a frame-0 re-acquisition (`Book.standing`; None: none)."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    usable = track.alive & np.isfinite(track.u) & np.isfinite(track.v) & np.isfinite(track.F).all(axis=(1, 2))
    lost = ~track.alive if among is None else ~track.alive & np.asarray(among, dtype=bool)
    todo, alive = np.flatnonzero(lost), np.flatnonzero(usable)
    if todo.size == 0 or alive.size == 0:
        return track, []
    k = min(1 + settings.propagation.retry_ladder, alive.size)
    near = cKDTree(np.c_[xs[alive], ys[alive]]).query(np.c_[xs[todo], ys[todo]], k=k)[1].reshape(todo.size, k)
    basis = solver.guide_basis if guide else solver.basis
    parts, done = [], np.zeros(todo.size, bool)
    for rung in range(k):
        sel = np.flatnonzero(~done)
        if sel.size == 0:
            break
        parent, child = alive[near[sel, rung]], todo[sel]
        q0 = solver.transport(_guide_q(track, parent, solver.guide_basis, solver.geometry.scale),
                              xs[child] - xs[parent], ys[child] - ys[parent], into="guide" if guide else "run")
        b = solver.solve(xs[child], ys[child], q0, guide=guide, uncertainty=not guide)
        ok = np.asarray(b.accepted, dtype=bool) & (True if guide else ~_masked(settings, solver, b))
        if not guide:                                       # T9-SIGMA (G22a): the step against the chained value
            b = _closure(b, q0, basis, None if direct is None else (
                direct[parent], track.var_u[parent], track.var_v[parent]))
        if ok.any():
            parts.append((child[ok], _take(b, ok), rung))
        done[sel[ok]] = True
    for idx, b, _ in parts:
        track = _with(track, idx, b, basis)
    return track, parts


def merge(sol, idx: np.ndarray, b, rung: int):
    """The frame's dense solution with the re-acquired points idx reported from their frame-0 solve b: no guide
    parent (-1), the ladder rung as rank, RECOVERED, RETRY_USED beyond rung 0 and the SATURATED bit kept; a block b
    does not carry is NaN."""
    batch = sol.batch
    changes = {}
    for f in dataclasses.fields(batch):
        a, c = getattr(batch, f.name), getattr(b, f.name)
        new = np.array(a, copy=True)
        new[idx] = c if c.shape[1:] == a.shape[1:] else np.nan
        changes[f.name] = new
    flags, parent, rank = (np.array(a, copy=True) for a in (sol.flags, sol.parent, sol.rank))
    kept = flags[idx] & np.uint16(Flag.SATURATED)
    flags[idx] = kept | np.uint16(Flag.RECOVERED | (Flag.RETRY_USED if rung else 0))
    parent[idx], rank[idx] = -1, rung
    return dataclasses.replace(sol, batch=dataclasses.replace(batch, **changes), flags=flags, parent=parent, rank=rank)


def frame(solver0, pre, settings, st, solved, items: dict, f: int, book: Book):
    """Rules (3) and (4) for frame f: (track, track_g, sol, items, gated, (recovered, reacquired)). solved: the
    frame's (track, track_g, sol); st: the loop's state (alive, lost_at after frame f - 1); solver0(): the pair
    (0, f)'s solver, built only when a lost point or node has an alive neighbour. items: "saturated" turns False at a
    point alive again; the track's lost_at is the frame of the latest loss, -1 while alive."""
    track, track_g, sol = solved
    kept = (np.asarray(sol.flags) & np.uint16(Flag.JUMP)) != 0              # T8-DISC: flagged, its value kept
    cracked = (np.asarray(sol.batch.status) == Status.DISCONTINUITY) | kept
    book.cracked = cracked if book.cracked is None else book.cracked | cracked
    held = book.cracked & (not settings.discontinuity.keep)                 # withheld points are never re-acquired
    nodes = pre.nodes0
    valid = np.asarray(nodes.valid, dtype=bool)
    points = (~track.alive & ~held).any() and track.alive.any()
    guides = (valid & ~track_g.alive).any() and (valid & track_g.alive).any()
    gated, n, again = 0, 0, np.zeros(track.alive.size, bool)
    direct = book.standing(track.alive)                                     # T9-SIGMA-G: before the re-acquisition
    if points or guides:
        solver = solver0()
        track, parts = reacquire(solver, track, pre.points[0], pre.points[1], settings, among=~held, direct=direct)
        for idx, b, rung in parts:
            sol, gated, n = merge(sol, idx, b, rung), gated + solver.gated_count(b), n + idx.size
            again[idx] = True
        sol, items = _saturation(solver, sol, items, parts)
        track_g, _ = reacquire(solver, track_g, nodes.xs, nodes.ys, settings, guide=True, among=valid)
    book.keep(pre.plan[f - 1][0], direct | again, st.tracks)                # T9-SIGMA-G: this image's record
    back = track.alive & ~np.asarray(st.alive, dtype=bool)
    flags = np.where(back, sol.flags | np.uint16(Flag.RECOVERED), sol.flags).astype(np.uint16)
    back = (flags & np.uint16(Flag.RECOVERED)) != 0                         # with the same-frame re-acquisitions
    flags = np.where(again & book.cracked, flags | np.uint16(Flag.JUMP), flags).astype(np.uint16)   # keep only
    lost_at = np.where(track.alive, -1, np.where(st.alive, f, st.lost_at)).astype(np.int64)
    items = {**items, "saturated": np.asarray(items["saturated"], dtype=bool) & ~track.alive}
    return (dataclasses.replace(track, lost_at=lost_at), track_g, dataclasses.replace(sol, flags=flags), items, gated,
            (int(np.count_nonzero(back)), n))
