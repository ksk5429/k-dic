"""A stated noise (static images, a sigma) in a robust run: tried first, set aside when the photos differ by far more
than it explains (TRAIN8 fix round, unit FIX-STATIC; ruling 240 D4, RQ8R's BLOCK B1, RQ-REAL2's weak point 2).

Provenance: written by the FIX-STATIC builder from ruling 240 D4 ("A robust run with a measured noise (static
images) finishes in about the time of the run without it, or stops its fallbacks with a plain sentence") and the
unit's probes of 12 Nov 2026; no third-party code.

What the probes showed. Static images measure the sensor noise. Loaded photos differ by much more (glare, glitter,
light that changes, large deformation), so under that noise the noise-referenced acceptance and the noise-referenced
discontinuity test reject most points: on the open-hole record (five photos 9 apart, a band of the plate) the run kept
32.7 % of its point results in 1557 s, against 97.6 % in 279 s without the static images; on RQ8's synthetic series
the robust run was refused outright after five solves of the whole series (RQ8R B1). No run-level fallback and no
rung of the ladder leaves the stated noise, so every one of them failed again under it.

The rule. The stated noise is tried first. As soon as the noise-referenced acceptance rejects (REJECTED_NOISE) more
than 1 - `RobustOptions.min_kept_share` of a photo's points under it (the share below which the ladder would climb),
or the engine refuses the series under it, that solve is stopped at the next photo (`Watch`, through the engine's
own cancel check) and the series is solved with the engine's own noise estimate, exactly as a run without static
images would be; from then on every fallback and every rung solves without the stated noise. The run's record (blocks["robust"]["noise"],
robust.json) and one plain sentence of its summary say which noise the values stand on and why, and the result's
noise source is then the engine's own estimate, so no file names a noise that was not applied. The cost is at most one
stopped solve on top of the run without static images. No point is marked for it: the values are the run's without
static images, marked as that run marks them (FIX-STATIC question 1 to the lead). Points lost for another reason do
not count (unit FIX-SEED2; FIX-STATICR's W1): a crack under a stated noise that fits loses the points beside it to
the discontinuity test, and those refusals stand; when the noise is set aside, its sentence says that crack detection
is reduced for the run (the crack tests (a) and (b) need the stated noise).

A photo that keeps under half of its points (`RobustOptions.stated_noise_min_kept`) sets the stated noise aside too,
whatever lost them (unit FIX-SEED3; FIX-SEED2R's BLOCK B1, the lead's item 1 of 13 Nov 2026): static images that
understate the photos' noise lose the points to the crack test (DISCONTINUITY), which reads the stated noise, not to the
noise rule, and the ladder does not climb for a refused point (static images with 0.33 of the photos' 0.5 grey levels
kept 6 of 190 points). A crack refuses a line of points, never half the photo. When the stated noise stands and the
crack test refused points under it, its sentence names the photo with the most (`refusals`): a crack, or a change the
static images do not show; those points hold no value.

The stopped solve, point by point (TRAIN9 unit T9-REAL, gap G9; lead ruling 264 (c), REAL3's answer 4): the watch
also gets each photo's status and flags arrays and keeps, per photo it saw under the stated noise, the indices of the
points lost by each status and of the points kept with Flag.JUMP (`photo_points`). When the stated noise is set aside
the record holds them ("stopped_attempt": the attempt, its settings_id, the photos), and after the ladder the run counts
what the final result holds at those point results (`stopped_counts`: a value with a warning mark, a value without one,
no value), which the set-aside sentence then says, so T8-DISC's completion check can be counted. Nothing of it
changes a value: it is a record of a solve that was discarded.

The subset under the first pair's noise (unit T9-NOISE-F; lead ruling 284 (b), T9-REAL-F's Q5): the preflight chose
the subset (G5) from the single-image noise estimate, which reads a smoothed noise many times too low, so a run whose
first pair's check (G14, below) takes the correlated model kept the speckle's subset and left unmarked values past
D-167e's 0.1 px. With a `size_rule` (the run gives `preflight.pair_subset`), `Noise.adopt` reads G5's rule again
under the model, records it in the pair's record ("subset") and its sentence, and `Noise.resized` gives every later
solve that subset; a subset the user set is never changed.
The first pair's check (G14: `PairWatch`, `pair_estimate`, `pair_record`) lives in `robust.noise_pair` (moved
there unchanged by unit T9-INT3, KR-155) and is imported back here.
"""
from __future__ import annotations

import numpy as np

from kdic.core.fieldtypes import Cancelled
from kdic.robust.noise_pair import (  # noqa: F401  (moved there by T9-INT3, KR-155; read here as before)
    PAIR_METHOD, PAIR_MIN_POINTS, PAIR_NAME, PAIR_NOISE_RATIO, PAIR_POINTS, PAIR_REASON, PAIR_TYPICAL_SHARE, PairWatch,
    _lag_rho, pair_estimate, pair_record)
from kdic.robust.profile import OPTIONS
from kdic.status import Flag, Status

STATED, OWN = "stated", "own"
FIRST = "the chosen settings"
OWN_NAME = "the engine's own noise estimate from the images (the stated noise set aside)"


class Watch:
    """The `cancel` of one solve under the stated noise: set when the caller's own `cancel` is set, or when the noise
    rule rejected more than 1 - `need` of a photo's points, or the photo kept less than `least` of them for any reason
    (`seen`). `tripped`: (photo, kept share) of that photo, else None; `rejected` and `refused`: the shares the noise
    rule rejected and the crack test refused there; `under_half`: True when only the kept share tripped it."""

    def __init__(self, cancel, need: float, least: float = OPTIONS.stated_noise_min_kept):
        self.cancel, self.need, self.least, self.tripped, self.photos = cancel, float(need), float(least), None, 0
        self.rejected = self.refused = None
        self.under_half = False
        self.points: list[dict] = []        # T9-REAL (G9, ruling 264 (c)): per photo seen, its lost and jump points

    def is_set(self) -> bool:
        return self.tripped is not None or (self.cancel is not None and self.cancel.is_set())

    def seen(self, kept: int, points: int, rejected: int | None = None, refused: int | None = None, *,
             status=None, flags=None) -> None:
        """One photo the engine finished under the stated noise: its kept points, its points, the points the
        noise-referenced acceptance rejected (REJECTED_NOISE; None: every lost point, the rule before unit FIX-SEED2)
        and the points the crack test refused (DISCONTINUITY; None: not told). status, flags: the photo's arrays
        (`core.frame_report`), from which `points` keeps the photo's lost points by status and its points kept with
        Flag.JUMP (T9-REAL, `photo_points`); None: counts only."""
        self.photos += 1
        if status is not None:
            self.points.append(photo_points(self.photos, status, flags))
        rejected = points - kept if rejected is None else rejected
        share, lost = (kept / points, rejected / points) if points else (0.0, 1.0)
        noise_rule, few = lost > 1.0 - self.need, share < self.least
        if self.tripped is None and (noise_rule or few):
            self.tripped, self.rejected, self.under_half = (self.photos, share), lost, not noise_rule
            self.refused = None if refused is None or not points else refused / points

    def stopped_us(self, exc: BaseException) -> bool:
        """True when `exc` is the engine's Cancelled raised because this watch tripped (not the caller's cancel)."""
        return (isinstance(exc, Cancelled) and self.tripped is not None
                and not (self.cancel is not None and self.cancel.is_set()))


class Noise:
    """The noise of a robust run's solves (module docstring): `start(name)` before each solve, `kwargs()` its noise,
    noise_source and cancel, `finished()` after it returns, `set_aside(exc, kind)` when it ends with `exc`; `used()`
    the noise the ladder solves with; `record` the run's record of it."""

    def __init__(self, noise, source, cancel, need: float, least: float = OPTIONS.stated_noise_min_kept):
        self.noise, self.source, self.cancel, self.need, self.least = noise, source, cancel, need, least
        self.record = record(noise is not None, STATED if noise is not None else OWN, None, kind(noise))
        self.watch, self.attempt, self.name = None, "", FIRST
        self.pair_watch, self.pair, self.checked = None, None, False      # T9-REAL-F (G14)
        self.size_rule, self.subset = None, None    # T9-NOISE-F: model -> `preflight.pair_subset`'s record; that record

    @property
    def stated(self) -> bool:
        """True while the solves are made under the stated noise."""
        return self.record["used"] == STATED

    def start(self, name: str) -> None:
        self.attempt, self.name = ("" if name == FIRST else name), name
        self.watch = Watch(self.cancel, self.need, self.least) if self.stated else None
        own = not self.record["stated"] and self.noise is None and self.pair is None and not self.checked
        self.pair_watch = PairWatch(self.need) if own else None

    def kwargs(self) -> dict:
        if self.watch is not None:
            return {"noise": self.noise, "noise_source": self.source, "cancel": self.watch}
        if self.pair is not None:                    # T9-REAL-F (G14): the first pair's correlated model
            return {"noise": self.pair, "noise_source": None, "cancel": self.cancel}
        if self.record["stated"]:                    # set aside: the engine's own estimate and its own record
            return {"noise": None, "noise_source": None, "cancel": self.cancel}
        return {"noise": self.noise, "noise_source": self.source, "cancel": self.cancel}

    def pair_wanted(self, refusal: str | None) -> bool:
        """Whether the first pair's noise is to be checked now (T9-REAL-F, G14), at most once a run: the solve ran
        under the engine's own single-image estimate (no stated noise) and was refused for its seeds or points
        (`refusal` "seed" or "points"), or it solved (`refusal` None) and its photo 1 lost more than 1 - need of its
        points to the noise rule (`PairWatch`)."""
        if self.pair_watch is None or self.checked or not (refusal in ("seed", "points") or (
                refusal is None and self.pair_watch.tripped)):
            return False
        self.checked = True
        return True

    def adopt(self, model, found: dict | None) -> str | None:
        """Record the first pair's check (`pair_estimate`'s record, in record["pair_estimate"]) and, when it found a
        correlated noise (`model`), make that model the noise of every later solve and rung; returns why, or None
        when the model is None (the engine's own estimate stands). With a `size_rule` (unit T9-NOISE-F) the subset is
        chosen again under the model, and its record (`preflight.pair_subset`) goes into record["pair_estimate"]
        ["subset"]; `resized` then gives the later solves that subset."""
        if found is not None:
            self.record["pair_estimate"] = found
        if model is None:
            return None
        self.pair = model
        if self.size_rule is not None:
            self.subset = self.size_rule(model)
            if self.subset is not None:
                self.record.setdefault("pair_estimate", {})["subset"] = self.subset
        return found["why"]

    def resized(self, settings, largest: int, options):
        """`settings` at the subset the first pair's noise chose (`adopt`, unit T9-NOISE-F; `preflight.pair_resized`:
        the adaptive rule and, when the step was left at its default, the lattice made for that size), never smaller
        than its own; `settings` itself when none was chosen."""
        if self.subset is None:
            return settings
        from kdic.robust import preflight  # noqa: PLC0415  (loaded by the run already; it imports the matching chain)
        return preflight.pair_resized(settings, self.subset, largest, options)

    def used(self):
        return self.kwargs()["noise"]

    def finished(self) -> None:
        """After a solve that returned: a photo that tripped the watch as the last one stops it all the same."""
        if self.watch is not None and self.watch.tripped is not None:
            raise Cancelled("the stated noise was set aside")

    def set_aside(self, exc: BaseException, refusal: str | None, reason: str | None, *,
                  settings_id: str | None = None) -> str | None:
        """Why the stated noise is set aside after the solve ended with `exc` (refusal: `run.refusal_kind`, reason:
        its words), and the record updated; None when it is not (no stated noise, or another end). The record gains
        "stopped_attempt" (T9-REAL, ruling 264 (c)): the stopped solve's name, its `settings_id` and the watch's
        points of every photo it saw, when the watch was given the photos' arrays."""
        if self.watch is None or not (self.watch.stopped_us(exc) or refusal in ("seed", "points")):
            return None
        why = why_refused(reason) if refusal in ("seed", "points") else why_tripped(self.watch)
        self.record.update(used=OWN, set_aside_because=why)
        if self.watch.points:
            self.record["stopped_attempt"] = {"attempt": self.name, "settings_id": settings_id,
                                              "photos": list(self.watch.points)}
        from kdic.robust.progress import noise_aside  # noqa: PLC0415  (progress imports the engine's frame report)
        noise_aside(self.watch, why)                  # T8-FLAGS item 8: one progress line at this moment
        return why


def record(stated: bool, used: str, why: str | None, stated_kind: str | None) -> dict:
    """blocks["robust"]["noise"]: whether a noise was stated, which noise the values stand on (`STATED` or `OWN`),
    and why the stated one was set aside (None when it was not)."""
    return {"stated": bool(stated), "stated_kind": stated_kind, "used": used, "set_aside_because": why}


def why_tripped(watch: Watch) -> str:
    (photo, share), lost = watch.tripped, watch.rejected
    if watch.under_half:                                    # unit FIX-SEED3: kept under half, whatever lost them
        crack = "" if watch.refused is None else f" and the crack test refused {watch.refused:.1%} (DISCONTINUITY)"
        return (f"under it photo {photo} kept {share:.1%} of its points, under half (the noise rule rejected "
                f"{lost:.1%} (REJECTED_NOISE){crack}): the photos differ by more than the static images' noise "
                "explains (glare, light, glitter, large deformation), or most of the photo was lost for another reason")
    return (f"under it photo {photo} kept {share:.1%} of its points and the noise rule rejected {lost:.1%} "
            f"(REJECTED_NOISE), more than {1.0 - watch.need:.0%}: the photos differ by more than the static images' "
            "noise explains (glare, light, glitter, large deformation)")


def why_refused(reason: str) -> str:
    return f"under it the engine refused the series ({reason})"


def refusals(rec: dict, status) -> None:
    """When the values stand on a stated noise: rec["crack_test_refused"], the photo whose points the crack test
    refused most (DISCONTINUITY; `status` (frames, points) of the final result) with its count, its points and the
    run's count; nothing when none was refused, no noise was stated or it was set aside (unit FIX-SEED3)."""
    if not (rec["stated"] and rec["used"] == STATED):
        return
    refused = (np.asarray(status) == int(Status.DISCONTINUITY)).sum(axis=-1)
    if refused.size and refused.max() > 0:
        worst = int(np.argmax(refused))
        rec["crack_test_refused"] = {"photo": worst + 1, "points": int(refused[worst]),
                                     "of": int(np.shape(status)[-1]), "point_results": int(refused.sum())}


def photo_points(photo: int, status, flags) -> dict:
    """One photo of the stopped solve, point by point (T9-REAL): {"photo", "points", "lost": {status name: sorted
    indices of the points lost with that status}, "jump": the indices of the points kept with Flag.JUMP}."""
    st = np.asarray(status)
    kept = st == int(Status.CONVERGED)
    lost = {Status(int(code)).name: np.flatnonzero(st == code).tolist() for code in np.unique(st[~kept])}
    jump = [] if flags is None else np.flatnonzero(
        kept & ((np.asarray(flags).astype(np.int64) & int(Flag.JUMP)) != 0)).tolist()
    return {"photo": int(photo), "points": int(st.size), "lost": lost, "jump": jump}


def stopped_counts(rec: dict, status, flags, settings_id: str | None) -> None:
    """rec["stopped_attempt"]["final"] (T9-REAL, ruling 264 (c); T8-DISC's completion check): at the point results the
    stopped solve lost, what the final result holds (`status`, `flags`: (frames, points)): a value with a warning mark
    of the register, a value without one, no value. Only when the stopped solve's settings_id is `settings_id` (the
    same lattice of points); nothing otherwise, and nothing without a stopped attempt."""
    stopped = rec.get("stopped_attempt")
    if not stopped or stopped.get("settings_id") is None or stopped["settings_id"] != settings_id:
        return
    import kdic.flag_words as flag_words  # noqa: PLC0415  (by full name: `from kdic import` would load kdic.api)
    st, fl = np.asarray(status), np.asarray(flags)
    n = marked = plain = none = 0
    for photo in stopped["photos"]:
        f = photo["photo"] - 1
        idx = np.array(sorted(i for at in photo["lost"].values() for i in at), dtype=np.int64)
        if f >= st.shape[0] or photo["points"] != st.shape[-1]:
            return                                          # not the result's lattice: not counted
        kept = st[f, idx] == int(Status.CONVERGED)
        mark = flag_words.marked(fl[f, idx], kept)
        n, marked = n + idx.size, marked + int(np.count_nonzero(mark))
        plain, none = plain + int(np.count_nonzero(kept & ~mark)), none + int(np.count_nonzero(~kept))
    stopped["final"] = {"point_results": n, "with_a_mark": marked, "without_a_mark": plain, "no_value": none}


def _stopped_clause(rec: dict) -> str:
    """The set-aside sentence's last clause on the stopped solve's points ("" when they were not counted)."""
    stopped = rec.get("stopped_attempt") or {}
    final = stopped.get("final")
    if final is None:
        return ""
    photos = [p["photo"] for p in stopped["photos"]]
    where = f"photo {photos[0]}" if len(photos) == 1 else f"photos {photos[0]} to {photos[-1]}"
    return (f"; under it the stopped solve lost {final['point_results']} point results on {where} (listed point by "
            f"point in robust.json, noise.stopped_attempt): {final['with_a_mark']} of them now hold a value with a "
            f"warning mark, {final['without_a_mark']} a value without one, {final['no_value']} no value")


def sentence(rec: dict) -> str | None:
    """The summary's plain sentence on the noise; None when no noise was stated and the first pair's correlated noise
    was not used (T9-REAL-F, G14)."""
    if not rec["stated"]:
        found = rec.get("pair_estimate") or {}
        if not found.get("used"):
            return None
        subset = found.get("subset")                 # T9-NOISE-F: the subset chosen again from that noise
        return f"noise: {found['why']}" + ("" if subset is None else f"; {subset['why']}")
    if rec["used"] == STATED:
        said = "noise: the values stand on the stated noise (static images or a sigma), as given"
        crack = rec.get("crack_test_refused")
        if crack is None:
            return said
        return (f"{said}; under it the crack test refused {crack['points']} of the {crack['of']} points of photo "
                f"{crack['photo']} (DISCONTINUITY, no value; {crack['point_results']} point results in the run): a "
                "crack there, or a change the static images do not show (glare, light, noise above theirs); if there "
                "is no crack, a run without the static images may keep more of these points, with crack detection "
                "reduced")
    return (f"noise: the stated noise was set aside, because {rec['set_aside_because']}; the values stand on the "
            "engine's own noise estimate from the images, as in a run without static images, so crack detection is "
            "reduced for the whole run (the crack tests (a) and (b) need the stated noise: points beside a crack may "
            f"be kept){_stopped_clause(rec)}")


def kind(noise) -> str | None:
    """A word for the stated noise: "sigma" for a number, "model" for a noise model (static images), None."""
    if noise is None:
        return None
    return "sigma" if isinstance(noise, (int, float)) or getattr(noise, "ndim", None) == 0 else "model"
