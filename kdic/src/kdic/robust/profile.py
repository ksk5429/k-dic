"""The analysis profiles: their names, the one default and the stated numbers of the robust profile (TRAIN8 unit
RQ8; D-166e, D-167).

Provenance: written by the RQ8 builder from D-166e and D-167 and the lead's amendment of 11 Nov 2026 20:09 ("your new
behaviour belongs to the robust profile, the strict profile is exactly 998e21cb, and nothing in your unit assumes
which of the two is the default. The switch of the default itself is made once"); no third-party code.

"strict" is K-DIC as it was before the robust mode: a run solves the settings it is given and nothing more.
"robust" (`kdic.robust.run`), the default where a user works (below), measures the images first and chooses the settings the user left at their defaults,
retries a frame that keeps too few points on a fallback ladder, keeps every doubtful point with a flag and a stated
uncertainty, and ends every frame with a field or a plain sentence. The profile is a run argument, not a settings
field: a new field of `AnalysisSettings` would add a row to every Table 6.2 and to every settings document, so the
strict profile's reports would move. The settings a robust run chooses are ordinary settings with the origin
"advisor" (`AnalysisSettings.provenance_of_choice`), and the run records its profile in the result
(blocks["robust"], labels["warnings"]) and in the run folder (robust.json).

Two defaults, one place each (D-167a; lead ruling 247 (e)7, unit T8-DEFAULT). The LIBRARY default is strict:
DEFAULT_PROFILE, which `resolve(None)` gives to every library call that names no profile (`kdic.analyse`,
`kdic.api.run_analysis`, `kdic.solve_points`, the engine's pair build), so a script and every known-answer check
run the strict profile unless they name robust. The USER ENTRY POINTS default to robust: USER_DEFAULT_PROFILE,
which `for_user(None)` gives to `k-dic analyse` and `k-dic run` without `--profile` (or `--robust`) and to the
window's runs; each of them then names its profile to the library. `k-dic sweep` and `k-dic solve-points` are study
tools and run the strict profile (a reversible lead decision). Nothing else assumes a default.

The same switch gates D-166e's two loosened engine rules (unit FIX-GATE, ruling 240 D1): RQ2's saturation rule
(clipped pixels out of the correlation with weight 0, MASKED only below `pixel_mask.MIN_USABLE_SHARE`, kept points
flagged SATURATED) and RQ3's recovery of lost points (`core.recover`) apply under "robust" only; under "strict" the
engine is lane/aud2-engine 998e21cb's (D-75c's mask with its margin; KR-051 (b): a lost point is never solved again).
The profile reaches the engine in `FrameContext.profile`, which `commands._analyse_run.run` sets from its own
`profile` (the robust driver calls it back with "robust"), and in the `profile` keyword of the pair build
(`pairsolve.build_pair`, `PairSolver.build`, `pair_prep.prepare_pair`) and of `kdic.solve_points`; each of them
resolves None with `resolve`, so there is one default and no second way to choose.
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass

STRICT, ROBUST = "strict", "robust"
PROFILES = (STRICT, ROBUST)
DEFAULT_PROFILE = STRICT          # the library's default (kdic.analyse, api.run_analysis; D-167a)
USER_DEFAULT_PROFILE = ROBUST     # the user entry points' default (k-dic analyse, k-dic run, the window; D-167a)
SCHEMA = "kdic-robust-run/1"      # robust.json and the result's blocks["robust"]


def resolve(name: str | None) -> str:
    """The profile `name` stands for: itself, or DEFAULT_PROFILE for None. Raises ValueError for an unknown name."""
    if name is None:
        return DEFAULT_PROFILE
    if name not in PROFILES:
        raise ValueError(f"profile: {name!r} is not a profile of this build; fix: choose one of {', '.join(PROFILES)}")
    return name


def for_user(name: str | None) -> str:
    """The profile a user entry point runs: `name`, or USER_DEFAULT_PROFILE when the user named none (module
    docstring). Raises ValueError for an unknown name."""
    return USER_DEFAULT_PROFILE if name is None else resolve(name)


def is_robust(name: str | None) -> bool:
    return resolve(name) == ROBUST


@dataclass(frozen=True)
class RobustOptions:
    """The stated numbers of the robust profile. Every one is a proposal [prop] until the author or the lead rules
    (TRAIN8_PLAN.md section 1, question 5); each names where it acts.

    min_kept_share: a frame keeping a smaller share of the run's points climbs the ladder (`ladder`); the plan's
    coverage finish line at levels 1 and 2 is 0.95, at level 3 0.80, and 0.90 lies between them.
    min_lost_patch: a frame that keeps min_kept_share climbs the ladder all the same when its lost points (those a
    rung may retry) hold a connected patch of at least this many lattice points (`patches`, unit FIX-STATIC, ruling
    240 D4): four, a hole wider than one stray point or a pair, which the plates of 11 Nov showed growing from 15 to
    about 150 points under glare. A smaller number of lost points gets the light climb at the run's own subset.
    coarse_below: a frame holding a smaller share after the neighbour rungs is located again by the whole-image
    seed search (the "coarse search" rung), as RQ3's rule (2) does at its MIN_ALIVE_SHARE.
    subset_factors, subset_max: the "larger subset" rungs solve at round-up-to-odd(factor x S), at most subset_max.
    relaxed_zncc_min: the "relaxed acceptance" rung keeps a point the solver converged and the noise-referenced rule
    rejected only at this ZNCC or above: 0.9, the engine's own fixed-ZNCC rule when no noise estimate exists (ARCH
    6.1, `core.accept.FALLBACK_TAU`), so the relaxed rule is one K-DIC already applies, not a new threshold.
    agree_px, neighbour_steps: a relaxed point is kept only when its displacement lies within agree_px of the median
    prediction of its kept neighbours within neighbour_steps lattice steps (each neighbour predicts with its own
    measured gradient); agree_px is the plan's bound for a marked point (0.5 px [prop]). RQ5R's BLOCK B1 is why.
    reach_steps: a lost point is tried from a kept point at most this many lattice steps away, so a rung grows wave
    by wave and never jumps a gap on a far guess. max_waves bounds the waves of one rung.
    features_across: the subset holds at least this many speckle features across (GPG2 5.2.7: at least 3).
    subset_floor: the robust profile never chooses a subset below the default 31 px.
    large_stretch: a coarse stretch estimate at or above it between the reference and a sampled frame chooses the
    incremental reference (with RQ3's automatic update, D-166e); below it the single reference.
    sample_pairs: the consecutive image pairs the preflight measures the motion on (all when the series is short).
    gradient_advice, clipped_advice, contrast_advice: where the plain advice speaks up.
    stated_noise_min_kept: a photo that keeps a smaller share of its points under a stated noise (static images, a
    sigma), for any reason, sets the stated noise aside (`noise_choice`; unit FIX-SEED3, the lead's item 1 of 13 Nov
    2026): static images that understate the photos' noise lose their points to the crack test (DISCONTINUITY), not
    to the noise rule, while a crack refuses a line of points (16 % on the reviewer's crack series), never half.
    """

    min_kept_share: float = 0.90
    min_lost_patch: int = 4
    coarse_below: float = 0.50
    subset_factors: tuple[float, ...] = (1.5, 2.0)
    subset_max: int = 121
    relaxed_zncc_min: float = 0.90
    agree_px: float = 0.5
    neighbour_steps: float = 2.5
    reach_steps: float = 3.0
    max_waves: int = 64
    features_across: float = 3.0
    subset_floor: int = 31
    large_stretch: float = 0.05
    sample_pairs: int = 8
    gradient_advice: float = 2.0
    clipped_advice: float = 0.005
    contrast_advice: float = 0.10
    stated_noise_min_kept: float = 0.50

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


OPTIONS = RobustOptions()


def engine_settings(settings):
    """`settings` with the engine options of TRAIN8's wave 3 that belong to the robust profile (unit MERGE3A; the
    lead's note of 13 Nov 2026 04:59), each only where the settings leave it unset, so a user's own choice stays:
    `Seeding.rescue` (T8-SEED: the trial stretches and the predicted first warp; its item (c), a seed only the noise
    rule refused kept as doubtful, is left out: the robust run's own relaxed acceptance owns that case, with
    KEPT_LOW_QUALITY and a sigma its known-answer series covers, where item (c)'s stated sigma left marked values
    beyond 3 sigma on RQ8's series, unit MERGE3A) and `Discontinuity` budget "neighbours" and keep True (T8-DISC,
    `discontinuity_budget.robust`: the jump test against the neighbours' residuals, a flagged point kept with
    Flag.JUMP). `kdic.robust.run` solves with them; the strict profile never calls this. `fill` also says what it
    filled."""
    return fill(settings)[0]


def fill(settings):
    """(`engine_settings(settings)`, the sentences that say what the robust profile filled; [] when the settings
    already set every option): unit T8-DEFAULT, MERGE3R's W5. The jump options are T8-DISC's one place,
    `core.discontinuity_budget.robust` (the budget "neighbours" and keep True, the only values besides None), asked
    when either is unset; a user who gave only the budget is told that the jump points were kept."""
    from kdic.core import discontinuity_budget  # noqa: PLC0415  (only a robust run imports the engine's rules)
    from kdic.settings_solve import SeedRescue  # noqa: PLC0415  (the settings import nothing of this package)
    changes, filled = {}, []
    disc = settings.discontinuity
    if disc.budget is None or disc.keep is None:
        changes["discontinuity"] = discontinuity_budget.robust(settings).discontinuity
        set_ = [w for w, unset in (("set the jump budget to 'neighbours'", disc.budget is None),
                                   ("kept the jump points", disc.keep is None)) if unset]
        filled.append(f"the robust profile {' and '.join(set_)} (T8-DISC: the jump test against the neighbours' "
                      "residuals; a jump point keeps its value with the mark JUMP), which the settings left unset")
    if settings.seeding.rescue is None:
        changes["seeding"] = dataclasses.replace(settings.seeding, rescue=SeedRescue(doubtful_zncc_min=None))
        filled.append("the robust profile turned the seed rescue on (T8-SEED: trial stretches and a predicted first "
                      "warp, tried only after the ordinary seed search fails), which the settings left unset")
    return (dataclasses.replace(settings, **changes) if changes else settings), filled


def engine_context(context, profile: str | None = None):
    """`context` (a `core.frame_context.FrameContext`) with `never_stop` (T8-NS: `k-dic analyse` ends a run in a
    plain sentence with exit codes 4 and 5, never a traceback) when the profile is robust: `profile`, else the
    context's own (None: DEFAULT_PROFILE); `context` itself otherwise (unit MERGE3A). The robust driver's own solves
    take it off again (`solve_context`)."""
    name = resolve(profile if profile is not None else context.profile)
    return dataclasses.replace(context, never_stop=True) if name == ROBUST and not context.never_stop else context


def solve_context(context):
    """The context of the robust driver's own solves: `never_stop` off, so an ambiguous seed search or a series that
    no point is accepted in reaches the driver as the engine's refusal, and the driver's own rules own them (its
    run-level fallbacks; ruling 240 D2's rule for an ambiguous photo, `ambiguity`): T8-NS's own route for those
    cases (a frame refused or solved from the tracked points, then refilled by the ladder with no mark) is left out
    under the robust profile, where that path already covers them (the lead's note of 13 Nov 2026 04:59; unit
    MERGE3A). None stays None."""
    return context if context is None or not context.never_stop else dataclasses.replace(context, never_stop=False)


def sidecars(store, result) -> list[str]:
    """The robust run's files in its run folder (`robust.summary.write`: robust.json, robust.npz); [] for a result
    without the robust block, and then nothing of the robust package beyond this module is imported."""
    if "robust" not in result.blocks:
        return []
    from kdic.robust import summary  # noqa: PLC0415
    return summary.write(store, result)
