"""Ambiguous seeds in a robust run: the pattern's period, the motion of the photos before, the photo's verdict and
the honest marks (TRAIN8 fix unit FIX-SEED; lead ruling 240, decision D2; red team RQ-RED, BLOCK B1 and B2).

Provenance: written by the FIX-SEED builder from ruling 240's D2 ("When every seed of a photo is ambiguous the
robust run keeps refusing that photo with its sentence, unless a seed agrees with the previous photo's motion within
half the pattern's period; a point solved from such a seed states a sigma of at least the period and carries the
doubt mark; every point the ladder adds after an ambiguous seed carries the doubt mark too") and the red team's
reproducer (a dot lattice, period 12 px, moved by just over one period per photo: 58 kept values 17 to 185 px off
without a mark, and every marked value stating 0.003 to 0.006 px); no third-party code.

Why. On a repeating pattern every period-shifted match fits as well as the right one, so the solver's sigma (the
noise of the fit) says nothing about which period was taken, and the whole-image seed search takes the first of
many equal peaks: the field can be off by any number of periods. The only evidence left is the motion of the photos
before. So, per photo of a robust run (`Tracker`, called from `robust.run._frames`):

1. The photo's state. "all": every seed the run used on it is ambiguous; "some": some are; "tainted": its own seeds
   are unique, but its values stand on an earlier ambiguous photo (an incremental chain, a reference other than
   frame 0); None: nothing ambiguous. `depth` counts the ambiguous photos the values stand on: +1 at each "all" or
   "some" photo, unchanged on a "tainted" one, back to 0 on a photo with unique seeds solved against frame 0 (the
   single reference, or frame 1 of a chain).
2. The period P (`period_at`): on frame 0, the reference subset at the seed's node (the seed window W) correlated
   with its surroundings (ZNCC, `core.seed_search`, out to REACH x W): the distance to the most similar other place,
   the nearest of the correlation peaks within PEAK_TIE of the strongest one (on a lattice its equal peaks lie one,
   1.4 and two periods away: the nearest is the period); REACH x W when there is no peak at all. No ZNCC floor:
   on random speckle the strongest chance peak reaches 0.5 to 0.75 (measured by a fix unit),
   as high as a worn repeat, and when a seed is ambiguous that most similar place is what it may have taken. The
   run keeps the P of its first ambiguous photo.
3. The prediction (`History`): per point, the constant step of its last two kept values (frame 0 counts as a kept
   value 0), the last value alone when it has one; frame 1 is predicted at rest.
4. The verdict of an "all" or "tainted" photo: its values agree when the median distance of its kept points from
   the prediction is at most P / 2. When they do not, every value is given back (NOT_REACHED) and the ladder may
   solve the photo again from the prediction (`guess`: a frame whose values are the prediction, the ladder's "from
   the frame before" start); the whole-image rungs (coarse search) are off on such a photo, because they search the
   same repeating pattern again (`NO_COARSE`). A "some" photo is judged on its ambiguous part only (`Tracker.part`:
   the points of the ROI components whose seed was ambiguous; unit FIX-SEED2, where a lattice part 107 px off stated
   a floor of 12 px): its far values are given back and solved again from the prediction; its whole-image rungs stay
   on (they serve the part with a unique seed, and step 5 gives back what they put far from the prediction).
4a. The author's D-181d (RELAYED by 69, H-232, 18 Nov 2026; unit T9-REPEAT): "when every match on a perfectly
   regular dot pattern is ambiguous, K-DIC gives no result and says why in one plain sentence. Patterns with some
   irregularity keep their results." An "all" photo (every seed it used is ambiguous) whose own values do not agree
   is refused (`Verdict.refused`): every value is given back and the photo is NOT solved again from the prediction,
   since a field found there would only repeat the prediction. On a perfect lattice the photo's own match is the
   first of many equal peaks and lies off the motion of the photos before, whatever the step (T9-SIGMA's design
   note, section 1); on a lattice with some irregularity the photo's own match agrees and the photo keeps its field
   as before. Read from the photo's own seeds and values and the run's own motion only (no truth, no step). Its
   sentence is `REPEATS`; when every photo of a run is refused so, `run_refusal` gives the run's sentence
   (`k-dic analyse` ends with exit 4, no field).
5. After the ladder (`settle`): on an "all" or "tainted" photo, and on the ambiguous part of a "some" photo, every
   value farther than P / 2 from its prediction is given back (REJECTED_NOISE); then every kept value of a photo
   with a state carries Flag.KEPT_LOW_QUALITY and states sigma_u, sigma_v >= depth x P (each period the values stand on may be off by one period), whether the run
   solved it or a rung added it. A photo left without a value ends with its sentence (the refusal); the run goes on.
6. The doubt travels with the value, point by point (unit FIX-SEED2; FIX-SEEDR's BLOCK B1: on a later photo with a
   unique seed the ladder started the points it had to regain from their value in the doubtful photo before, and
   three values 51 px off kept RETRY_USED only). Every value carries a floor (`ladder.Frame.floor`, px): the
   photo's floor (`settle`) on a photo with a state; on any photo, a value the ladder started from a kept neighbour
   takes that neighbour's floor, and a value it started from its own value in the photo before takes that value's
   floor plus one period (the photo may have moved by more than half a period since: each such hop may add one;
   `carry`, `Tracker.hopped`). After the ladder of a photo without a state, every value with a floor carries
   Flag.KEPT_LOW_QUALITY and states sigma_u, sigma_v >= its floor (`carried`), with a sentence. A value the run
   solves on a photo without doubt (its own solve, or the ladder from a value without doubt) has floor 0: the point
   is re-acquired and its chain starts clean. A photo with a state adds its floor to the floor its points' values
   stood on when the run of ambiguous photos began (`Tracker.since`: the prediction stands on those values).
7. A photo with a state states a floor of at least one period per photo since the point's last value without doubt
   (floor 0; `Tracker.clean`, frame 0 at the start; unit FIX-SEED3, FIX-SEED2R's W1, the lead's item 2): on a photo
   that turns ambiguous again after a clean one the depth restarts at 1, while a point with no value without doubt
   since frame 0 is solved from a prediction several photos old (68.9 and 86.6 px off stated 17 px before).
The strict profile never comes here (it refuses an ambiguous seed, KR-216).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from kdic.core import seed_search as ss
from kdic.robust.neighbours import WARNING
from kdic.status import Flag, Status

PEAK_TIE = 0.05     # [prop] peaks within this ZNCC of the strongest are as strong: the nearest gives the period
REACH = 3           # [prop] the period is looked for out to REACH seed windows from the node
CORE_PX = 3.0       # [prop] the central lobe of the correlation (px): a peak nearer than this is the match itself
NO_COARSE = ("off: every seed of this photo is ambiguous, and the whole-image search would search the same "
             "repeating pattern again")
DOUBT = np.uint16(Flag.KEPT_LOW_QUALITY)
REPEATS = ("the dot pattern repeats (period about {period}), so every match on this photo is ambiguous: the same fit "
           "is found a whole period away, and the photo's own match does not follow the motion of the photos before; "
           "the photo is refused and gives no result")         # step 4a, D-181d (T9-REPEAT)


def seed_state(seeds) -> str | None:
    """"all", "some" or None for a frame's seed documents (blocks["guide"][f]["seeds"]): the seeds the run used
    (not refused) that are ambiguous."""
    used = [s for s in seeds if not s["refused"]]
    amb = [s for s in used if s["ambiguous"]]
    if not amb:
        return None
    return "all" if len(amb) == len(used) else "some"


def period_at(image, x: int, y: int, window: int) -> float:
    """The period (px) of the pattern at (x, y) of `image` (module docstring, step 2); REACH x window when the
    correlation has no peak but the match itself."""
    f = np.asarray(image, dtype=np.float64)
    h, w = f.shape
    half, reach = window // 2, REACH * window
    cx, cy = min(max(int(x), half), w - 1 - half), min(max(int(y), half), h - 1 - half)
    x0, x1 = max(cx - reach - half, 0), min(cx + reach + half + 1, w)
    y0, y1 = max(cy - reach - half, 0), min(cy + reach + half + 1, h)
    z = ss.SearchImage.build(f[y0:y1, x0:x1], window).zncc_map(ss.template(f, cx, cy, window, 0.0))
    iy, ix = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    dist = np.hypot(ix + x0 + half - cx, iy + y0 + half - cy)
    peaks = (z == ndimage.maximum_filter(z, size=3, mode="nearest")) & (dist > CORE_PX) & (dist <= reach)
    if not peaks.any():
        return float(reach)
    best = float(z[peaks].max())
    return float(dist[peaks & (z >= best - PEAK_TIE)].min())


class History:
    """The last two kept values of every point, for the prediction (module docstring, step 3). Frames are numbered
    as the result's (1-based); frame 0 is the reference, at rest."""

    def __init__(self, n_points: int):
        zero = np.zeros(n_points)
        self.u1, self.v1, self.f1 = zero.copy(), zero.copy(), np.zeros(n_points)
        self.u2, self.v2, self.f2 = zero.copy(), zero.copy(), np.full(n_points, -1.0)

    def predict(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        two = self.f2 >= 0
        scale = np.where(two, (frame - self.f1) / np.where(two, self.f1 - self.f2, 1.0), 0.0)
        return self.u1 + scale * (self.u1 - self.u2), self.v1 + scale * (self.v1 - self.v2)

    def update(self, frame: int, fr) -> None:
        at = fr.alive & np.isfinite(fr.u) & np.isfinite(fr.v)
        self.u2[at], self.v2[at], self.f2[at] = self.u1[at], self.v1[at], self.f1[at]
        self.u1[at], self.v1[at], self.f1[at] = fr.u[at], fr.v[at], float(frame)


def offset(fr, pu, pv, part=None) -> float:
    """The median distance (px) of the frame's kept values (of `part`, when given) from the prediction; NaN when none
    can be compared."""
    at = fr.alive & np.isfinite(fr.u) & np.isfinite(pu) & (True if part is None else part)
    return float(np.median(np.hypot(fr.u[at] - pu[at], fr.v[at] - pv[at]))) if at.any() else math.nan


def give_back(fr, at: np.ndarray, status: Status) -> None:
    """The kept points `at` lost with `status` (the ladder's own way of losing a point)."""
    from kdic.robust import ladder  # noqa: PLC0415  (ladder imports the engine)
    if at.size:
        ladder._lose(fr, at, status)


def guess(fr, prev, pu, pv):
    """A frame whose values are the prediction (pu, pv), with the gradients of `prev` where it kept the point (the
    identity elsewhere): the ladder's "own value in the frame before" then starts every lost point there."""
    big_f = np.broadcast_to(np.eye(2), fr.F.shape).copy()
    if prev is not None:
        keep = prev.alive & np.isfinite(prev.F).all(axis=(1, 2))
        big_f[keep] = prev.F[keep]
    ok = np.isfinite(pu) & np.isfinite(pv)
    return dataclasses.replace(fr, status=np.where(ok, Status.CONVERGED, Status.NOT_REACHED).astype(fr.status.dtype),
                               u=np.where(ok, pu, np.nan), v=np.where(ok, pv, np.nan), F=big_f,
                               sigma_u=np.zeros_like(fr.sigma_u), sigma_v=np.zeros_like(fr.sigma_v),
                               cov_uv=np.zeros_like(fr.cov_uv), floor=None)   # `settle` gives the floor


@dataclasses.dataclass
class Verdict:
    """One frame's ambiguity record: its state, the run's period P (px), the depth, the median distance from the
    prediction before the ladder, whether that agreed, and how many points `settle` gave back."""

    state: str | None
    period: float = math.nan
    depth: int = 0
    offset: float = math.nan
    agreed: bool = True
    given_back: int = 0
    part: np.ndarray | None = None      # a "some" photo's ambiguous part (bool per point; `Tracker.part`)
    stale: np.ndarray | None = None     # per point, the photos since its last value without doubt (`Tracker.before`)
    refused: bool = False               # step 4a (D-181d): every match ambiguous, the photo gives no result

    @property
    def floor(self) -> float:
        return self.depth * self.period

    def to_dict(self) -> dict:
        return {"state": self.state, "period_px": self.period, "depth": self.depth, "sigma_floor_px": self.floor,
                "offset_px": self.offset, "agreed": self.agreed, "given_back": self.given_back,
                **({} if self.part is None else {"ambiguous_points": int(np.count_nonzero(self.part))}),
                **({"every_match_ambiguous": True} if self.refused else {})}

    def sentence(self, kept: int) -> str:
        p, half = f"{self.period:.3g} px", f"{self.period / 2:.3g} px"
        if self.refused:
            return REPEATS.format(period=p)
        if self.state == "tainted":
            why = "its values stand on an earlier photo whose seed was ambiguous (a repeating pattern)"
        else:
            why = f"{'every' if self.state == 'all' else 'a'} seed of this photo was ambiguous (a repeating pattern)"
        if kept == 0:
            return (f"{why}, period about {p}, and no value agreed with the motion of the photos before within half a "
                    f"period ({half}): the photo is refused, with no value")
        redone = ("" if self.agreed else f"; the run's own values lay {self.offset:.3g} px from the motion of the "
                  "photos before and were given back, and the photo was solved again from that motion")
        whose = "its values" if self.state != "some" else "the values on that seed"
        agreed = ("" if self.state == "some" and self.part is None else f"{redone}; {whose} agree with the motion of "
                  f"the photos before within half a period ({half})")
        back = f", {self.given_back} value(s) farther than that were given back" if self.given_back else ""
        return (f"{why}, period about {p}{agreed}{back}; every value is marked doubtful with a stated sigma of at "
                f"least {self.floor:.3g} px, because the field may be off by a whole period")


def carry(fr, src, frm: np.ndarray, to: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Step 6, called by the ladder (`ladder.grow`): the points to[ok] of `fr` were kept from a first guess taken at
    the points frm[ok] of `src` (a kept neighbour in `fr` itself, or the point in the photo before): each takes that
    start's floor (0 when `src` has none). When the start carries a warning mark of the register (SEED_DOUBTFUL alone
    among them; `neighbours.doubtful`, unit SIGMA, review MERGE3R W1), the value also states at least the start's
    stated sigma (its larger component; a value started from a doubtful one may be off as far as it) and inherits
    its place doubt, SEED_DOUBTFUL (grown from a start whose place is in doubt); it is not made KEPT_LOW_QUALITY, the
    mark of a relaxed value whose distance from its neighbours is in its sigma. `from_mark` records it (`robust.marks`
    rule 1 then tests the value whatever its marks). Returns to[ok]."""
    ok = np.asarray(ok, dtype=bool)
    if fr.floor is not None and ok.any():
        start, at = getattr(src, "floor", None), frm[ok]
        fr.floor[to[ok]] = 0.0 if start is None else np.nan_to_num(start[at])
        if getattr(src, "flags", None) is not None:
            marked = (src.flags[at] & WARNING) != 0
            own = np.where(marked, np.nan_to_num(np.fmax(src.sigma_u[at], src.sigma_v[at])), 0.0)
            fr.sigma_u[to[ok]] = np.fmax(fr.sigma_u[to[ok]], own)
            fr.sigma_v[to[ok]] = np.fmax(fr.sigma_v[to[ok]], own)
            fr.flags[to[ok]] |= src.flags[at] & np.uint16(Flag.SEED_DOUBTFUL)
            if getattr(fr, "from_mark", None) is None:
                fr.from_mark = np.zeros(fr.status.size, dtype=bool)
            fr.from_mark[to[ok]] = marked
    return to[ok]


def carried_sentence(info: dict) -> str:
    """The mark of a photo without a state whose values carry a floor (step 6; `Tracker.carried`)."""
    low, high = f"{info['floor_px_min']:.3g} px", f"{info['floor_px_max']:.3g} px"
    return (f"{info['points']} value(s) were started from a photo whose seed was ambiguous (a repeating pattern) and "
            f"carry its doubt: marked doubtful with a stated sigma of at least {low}"
            + ("" if low == high else f" (up to {high})") + ", because they may be off by whole periods")


def run_refusal(record: dict | None) -> str | None:
    """Step 4a: the run's one sentence when every photo of the robust record `record` was refused because every
    match on it is ambiguous (each photo's own sentence, `REPEATS`); None otherwise, or for a run without the block."""
    frames = (record or {}).get("frames") or []
    amb = [fr.get("ambiguity") or {} for fr in frames]
    if not frames or not all(a.get("every_match_ambiguous") for a in amb):
        return None
    return REPEATS.format(period=f"{amb[0]['period_px']:.3g} px")


class Tracker:
    """The ambiguity of a robust run, photo by photo (module docstring). chained: the run's reference is not the
    single one, so a later photo can stand on an earlier ambiguous one."""

    def __init__(self, n_points: int, chained: bool, first_image, nodes, window: int):
        self.history, self.chained = History(n_points), chained
        self.first, self.nodes, self.window = first_image, nodes, int(window)
        self.depth, self.period = 0, math.nan
        self.last = np.zeros(n_points)          # step 6: the floor of each point's last kept value
        self.since = np.zeros(n_points)         # step 6: `last` when the current run of ambiguous photos began
        self.clean = np.zeros(n_points)         # step 7: the photo of each point's last value without doubt (0: frame 0)

    def hopped(self, start):
        """Step 6: the frame the ladder starts lost points from, its floors one period higher where it has one (the
        photo may have moved by more than half a period since); `start` itself when it carries none."""
        floor = getattr(start, "floor", None)
        if floor is None or not math.isfinite(self.period) or not (np.nan_to_num(floor) > 0).any():
            return start
        return dataclasses.replace(start, floor=np.where(np.nan_to_num(floor) > 0, floor + self.period, 0.0))

    def verdict(self, seeds, reference: int) -> Verdict:
        """The state of the frame whose seed documents are `seeds`, solved against frame `reference` (0: frame 0)."""
        state = seed_state(seeds)
        if state is not None:
            if self.depth == 0:
                self.since = self.last.copy()
            self.depth += 1
            if not math.isfinite(self.period):
                self.period = self._period(seeds)
        elif self.depth and self.chained and reference != 0:
            state = "tainted"
        else:
            self.depth = 0
        return Verdict(state, self.period if state else math.nan, self.depth if state else 0)

    def _period(self, seeds) -> float:
        image = getattr(self.first, "data", self.first)          # a loaded image (LoadedImage, ArwImage) or an array
        found = [period_at(image, self.nodes.xs[s["node"]], self.nodes.ys[s["node"]], self.window)
                 for s in seeds if not s["refused"] and s["ambiguous"] and s["node"] >= 0]
        return float(np.median(found)) if found else float(REACH * self.window)

    def before(self, fr, prev, frame: int, v: Verdict):
        """Step 4 on an "all" or "tainted" frame: the prediction (pu, pv) and the frame the ladder starts lost
        points from (`guess` when the values were given back, else `prev`)."""
        pu, pv = self.history.predict(frame)
        v.stale = frame - self.clean                              # step 7: the photos since a value without doubt
        if v.state not in ("all", "tainted") and v.part is None:
            return pu, pv, prev
        part = np.ones(fr.status.size, dtype=bool) if v.part is None else v.part
        v.offset = offset(fr, pu, pv, part)
        v.agreed = bool(v.offset <= v.period / 2)
        if v.agreed:
            return pu, pv, prev
        give_back(fr, np.flatnonzero(fr.alive & part), Status.NOT_REACHED)
        if v.state == "all" and v.part is None:                  # step 4a (D-181d): no result, no re-solve
            v.refused = True
            return pu, pv, None
        return pu, pv, guess(fr, prev, pu, pv)

    def part(self, v: Verdict, seeds, xs, ys) -> None:
        """Step 4 on a "some" photo: `v.part`, the points (xs, ys) of the ROI components whose used seed was
        ambiguous, each point with its nearest valid guide node; the whole photo when a seed has no node."""
        comp = getattr(self.nodes, "component", None)
        if v.state != "some" or comp is None:
            return
        used = [s for s in seeds if not s["refused"] and s["ambiguous"]]
        if any(s["node"] < 0 for s in used):
            v.part = np.ones(np.size(xs), dtype=bool)
            return
        ok = np.flatnonzero(np.asarray(self.nodes.valid, dtype=bool) & (np.asarray(comp) >= 0))
        near = cKDTree(np.c_[self.nodes.xs[ok], self.nodes.ys[ok]]).query(np.c_[xs, ys])[1]
        v.part = np.isin(np.asarray(comp)[ok][near], [comp[s["node"]] for s in used])

    def settle(self, fr, pu, pv, v: Verdict) -> None:
        """Step 5 after the ladder: the far values given back, every kept value marked with its sigma floor."""
        if v.state in ("all", "tainted") or v.part is not None:
            far = fr.alive & np.isfinite(pu) & (np.hypot(fr.u - pu, fr.v - pv) > v.period / 2)
            far &= True if v.part is None else v.part
            far |= fr.alive & v.refused                           # step 4a: a refused photo keeps nothing
            v.given_back = int(np.count_nonzero(far))
            give_back(fr, np.flatnonzero(far), Status.REJECTED_NOISE)
        at = np.flatnonzero(fr.alive)
        floor = v.floor + self.since[at]                          # step 6: what the prediction's values stood on
        if v.stale is not None:                                   # step 7: one period per photo since no doubt
            floor = np.maximum(floor, v.stale[at] * v.period)
        if fr.floor is not None:
            floor = np.maximum(floor, np.nan_to_num(fr.floor[at]))   # and what a value started from carries
            fr.floor[at] = floor
        fr.flags[at] |= DOUBT
        fr.sigma_u[at] = np.fmax(fr.sigma_u[at], floor)
        fr.sigma_v[at] = np.fmax(fr.sigma_v[at], floor)

    def carried(self, fr) -> dict | None:
        """Step 6 after the ladder of a photo without a state: every kept value with a floor marked doubtful with
        sigma >= its floor; {"points", "floor_px_min", "floor_px_max"}, or None when no value carries one."""
        if fr.floor is None:
            return None
        at = np.flatnonzero(fr.alive & (np.nan_to_num(fr.floor) > 0))
        if at.size == 0:
            return None
        fr.flags[at] |= DOUBT
        fr.sigma_u[at] = np.fmax(fr.sigma_u[at], fr.floor[at])
        fr.sigma_v[at] = np.fmax(fr.sigma_v[at], fr.floor[at])
        return {"points": int(at.size), "floor_px_min": float(fr.floor[at].min()),
                "floor_px_max": float(fr.floor[at].max())}

    def update(self, frame: int, fr) -> None:
        self.history.update(frame, fr)
        if fr.floor is not None:
            at = fr.alive & np.isfinite(fr.u) & np.isfinite(fr.v)
            self.last[at] = np.nan_to_num(fr.floor[at])          # a value the ladder took from a whole-image solve: 0
            self.clean[at & (np.nan_to_num(fr.floor) == 0)] = frame          # step 7: a value without doubt
