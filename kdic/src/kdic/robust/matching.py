"""Unit RQ5's matching options inside the robust profile: adaptive subsets and the high-pass match prefilter, chosen
by the preflight and kept consistent through the run-level fallbacks and the ladder (TRAIN8 integration, unit
RQ-MERGE2; D-166e, D-167 question 4: "dynamic settings chosen from the images").

Provenance: written by the RQ-MERGE2 integrator from the two units' notes (RQ8: "turn RQ5 prefilters and adaptive
subsets on from `preflight.choose`, once merged"; RQ5: "one switch (AdaptiveSubset.keep_low_quality) turns it off if
another lane does it") and the review RQ5R (BLOCK B1); it calls `kdic.robust_matching` for RQ5's own numbers and
changes neither unit's rule; no third-party code.

What the robust profile turns on, each only for a setting the user left at its default (origin "default"; the
chosen field gets the origin "advisor", as the preflight's other choices do):
- adaptive subsets (`Subset.adaptive`), always: a point whose pattern is too coarse for the run's subset S takes a
  larger one, up to RQ5's min(3 S, S + 40) px, never above `RobustOptions.subset_max` or the largest subset the ROI
  supports. `keep_low_quality` is OFF: in the robust profile the ladder's "relaxed acceptance" rung is the one owner
  of a kept doubtful point (ZNCC >= 0.9, agreement with its neighbours, sigma enlarged, out of strict strain), the
  rule that answers RQ5R's B1. RQ5's own keep (ZNCC >= 0.5, no agreement test) would also feed a doubtful increment
  into the chained references, whose later frames carry no mark of it;
- the high-pass match prefilter (RQ5's sigma S / 3), when the preflight finds the light uneven: the brightest part
  of the region at least `RobustOptions.gradient_advice` times the darkest. On evenly lit images it stays off: RQ5
  measured a small bias under strain and a less conservative single-image noise estimate with it.
X1-CHAN's channel rebuild (an ImageOp of kind "channel_rebuild", the user's option, off in every profile) is the
reader's grey of a partly clipped superpixel, not a filter: with it alone in the user's filtering the high-pass is
still chosen as above, after the rebuild (unit MERGE3B; a filtering the user stated, empty or with any other op,
stays the user's).
The ladder and the run-level fallbacks solve at explicit subset sizes. `plain` gives the ladder its settings without
the adaptive rule (a rung is one size; the "larger subset" rung is the explicit larger size and sets
ADAPTED_SUBSET itself), `sized` moves a run-level fallback to a larger base size with the adaptive rule made again
for that size (the old rule's max_size could lie below it, which `Subset` refuses). The prefilter stays on in every
rung, so every value of a run is matched on images prepared alike. `sizes_into` gives the ladder's frame the subset
size the engine's solve recorded per point, and `noted` says in the engine's block that it predates the ladder.
`for_ladder` (TRAIN9 unit T9-SHADOW) gives the ladder of ONE photo the high-pass prefilter of sigma S / 6 when that
photo's light changed inside subsets against the reference (`robust.light_change`: a shadow or a lamp that moved after
the reference was taken, which the preflight's look at the reference cannot see); only the ladder's re-solves of that
photo's lost points use it, so the run's own values stay matched on the images as read, and the exception to "prepared
alike" is the photo's lost points, each of which carries RETRY_USED and its rung's marks.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np

import kdic.robust_matching as robust_matching     # by its full name (lead ruling 60 (e))
from kdic.image import match_prefilter
from kdic.robust import light_change
from kdic.robust.preflight_measure import NOISE_TARGET_PX     # D-167e's mark as a sigma (T9-NOISE-F2, ruling 294)
from kdic.settings import AdaptiveSubset, AnalysisSettings, ImageOp

NOTE = ("this block records the engine's own solve; a point the robust profile's ladder solved afterwards has its "
        "rung and subset size in blocks['robust']['arrays'] (robust.npz)")


def _replace(settings: AnalysisSettings, **changes) -> AnalysisSettings:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dataclasses.replace(settings, **changes)


def adaptive_rule(size: int, largest: int, options) -> AdaptiveSubset | None:
    """The robust profile's adaptive rule for the subset `size`: up to RQ5's largest size, `options.subset_max` and
    the largest odd subset the ROI supports; None when that leaves no size above `size` on the ladder."""
    rule = AdaptiveSubset(robust_matching.max_size(size))
    top = min(rule.max_size, int(options.subset_max), largest if largest % 2 else largest - 1)
    if top < size + rule.step:
        return None
    return dataclasses.replace(rule, max_size=top, keep_low_quality=False, sigma_target_px=NOISE_TARGET_PX)


def choose(found: dict, requested: AnalysisSettings, out: AnalysisSettings, chosen: dict, changes: list,
           largest: int, options) -> AnalysisSettings:
    """`out` (the settings after the preflight's own choices) with RQ5's options on (module docstring). requested:
    the user's settings, whose origins say what may be chosen; chosen and changes: the preflight's records, which
    gain "adaptive_subset" (the largest size in px, or None) and "prefilter" (the match prefilters in words, or
    "none"): what the run applies, the user's own included; and one entry per option turned on here."""
    size, origins, new = out.subset.size, dict(out.provenance_of_choice), {}
    chosen["adaptive_subset"] = None if out.subset.adaptive is None else out.subset.adaptive.max_size
    chosen["prefilter"] = "; ".join(op.describe() for op in match_prefilter.ops(out)) or "none"   # the user's own
    rule = adaptive_rule(size, largest, options)
    if requested.origin("subset") == "default" and out.subset.adaptive is None and rule is not None:
        new["subset"], origins["subset"] = dataclasses.replace(out.subset, adaptive=rule), "advisor"
        chosen["adaptive_subset"] = rule.max_size
        changes.append({"field": "adaptive subset", "from": "off", "to": f"up to {rule.max_size} px",
                        "why": f"a point whose pattern is too coarse for {size} px takes a larger subset and carries "
                               "the information bit ADAPTED_SUBSET (not a warning)"})
    grad = found["light_gradient"]
    if (_filtering_open(requested) and not match_prefilter.ops(out) and grad is not None
            and grad >= options.gradient_advice):
        op = ImageOp.match_prefilter(match_prefilter.HIGHPASS, robust_matching.highpass_sigma(size))
        new["image_filtering"], origins["image_filtering"] = tuple(out.image_filtering) + (op,), "advisor"
        chosen["prefilter"] = op.describe()
        changes.append({"field": "match prefilter", "from": "none", "to": op.describe(),
                        "why": f"the light is uneven (the brightest part of the region is {grad:.1f} times the "
                               f"darkest, at or above {options.gradient_advice:g})"})
    return _replace(out, provenance_of_choice=tuple(origins.items()), **new) if new else out


def _filtering_open(requested: AnalysisSettings) -> bool:
    """Whether the advisor may add its match prefilter to the user's filtering: left at its default, or holding
    X1-CHAN's channel rebuild only (module docstring; MERGE3B)."""
    if requested.origin("image_filtering") == "default":
        return True
    ops = tuple(requested.image_filtering)
    stated = dict(requested.provenance_of_choice).get("image_filtering") is not None
    return bool(ops) and not stated and all(op.kind == "channel_rebuild" for op in ops)


def for_ladder(settings: AnalysisSettings, change) -> AnalysisSettings:
    """The ladder's settings for one photo (TRAIN9 unit T9-SHADOW): `settings` (the ladder's own, `plain`'s) with the
    high-pass match prefilter of sigma S / 6 (`light_change.highpass_sigma`) added when the light of this photo
    changed inside subsets against the reference (`change`, a `light_change.LightChange` whose `changed` is True),
    the filtering is open to the advisor (`_filtering_open`) and the run has no match prefilter of its own; else
    `settings` itself. Only the ladder's re-solves of the photo's lost points use it, so every point the run kept
    stands as solved, and a point a rung keeps carries RETRY_USED and the rung's own marks."""
    if change is None or not getattr(change, "changed", False) or match_prefilter.ops(settings) \
            or not _filtering_open(settings):
        return settings
    op = ImageOp.match_prefilter(match_prefilter.HIGHPASS, light_change.highpass_sigma(settings.subset.size))
    origins = {**dict(settings.provenance_of_choice), "image_filtering": "advisor"}
    return _replace(settings, image_filtering=tuple(settings.image_filtering) + (op,),
                    provenance_of_choice=tuple(origins.items()))


def light_step(fr, c, change, tried: list, marks: list) -> int:
    """The relaxed rung once more for the points of one photo whose own subset straddles a measured light step, each
    at its own floor (TRAIN9 unit T9-SHADOW-F, lead ruling 294 (b) 2; the rule is `robust.light_floor.climb`'s): fr,
    c, tried: the photo's frame, `ladder.Climb` and rung records after `ladder.climb`; change: the photo's
    `light_change.LightChange`; marks: the photo's sentences. Returns how many values came back; nothing happens on
    a photo whose light did not change."""
    from kdic.robust import light_floor  # noqa: PLC0415  (it imports the ladder, which the preflight does not need)
    return light_floor.climb(fr, c, change, tried, marks)


def plain(settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` without the adaptive rule (one subset size per solve); itself when it has none."""
    if settings.subset.adaptive is None:
        return settings
    return _replace(settings, subset=dataclasses.replace(settings.subset, adaptive=None))


def sized(settings: AnalysisSettings, size: int, largest: int, options) -> AnalysisSettings:
    """`settings` at the subset `size`; a run with an adaptive rule gets the rule of that size (`adaptive_rule`;
    none when no larger size is left), since the old rule's largest size may lie below `size`."""
    rule = None if settings.subset.adaptive is None else adaptive_rule(size, largest, options)
    return _replace(settings, subset=dataclasses.replace(settings.subset, size=size, adaptive=rule))


def sizes_into(frame, result, f: int) -> None:
    """Write into the ladder's `frame` (frame f of `result`, 0-based) the subset size the engine's solve recorded
    for its kept points (blocks["adaptive_subset"]); nothing without that block."""
    block = result.blocks.get("adaptive_subset")
    if block is None:
        return
    size = np.asarray(block["subset_size"][f])
    at = frame.alive & (size > 0)
    frame.subset[at] = size[at]


def noted(blocks: dict) -> dict:
    """`blocks` with the note in the engine's adaptive block that it predates the ladder; itself without one."""
    if "adaptive_subset" not in blocks:
        return blocks
    return {**blocks, "adaptive_subset": {**blocks["adaptive_subset"], "after_ladder": NOTE}}
