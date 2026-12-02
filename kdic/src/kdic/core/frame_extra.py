"""The S7b items a run's result carries beside its reported arrays (plan S7b section 1; KR-050, KR-051).

Provenance: `_trigger_block`, `_extra` and their helpers were moved here unchanged from `core/frame_loop.py` by unit
RQ-MERGE2 (KR-155: frame_loop.py had grown to 402 lines with the recovery of lost points); written by the S7b
track R2 builder from plans/S7B_TRACKS.md sections 1-3 and KR-050 to KR-052 (specification level); no third-party
code. `core/frame_loop.py` imports `FULL_DENSITY`, `_extra` and `_trigger_block` back.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kdic.core import compat, discontinuity, reference_schedule
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings

FULL_DENSITY = "full-density guide (guide step 1; the ARCH §10 risk 6 fallback)"   # labels.guide (plan S7b D13)


def _trigger_block(trig, records: list[dict], settings: AnalysisSettings) -> tuple[dict | None, dict]:
    """(reference.trigger, reference.k_upd): the automatic update's per-frame record (its statistics, which test
    fired, the move and the second solve), the frames that fired and fired again, and the applied k_upd with status
    and basis (lead ruling 46 (a); ruling 13); for every other reference no trigger and k_upd the object with null
    numbers (lead ruling 51 1.1 (c))."""
    if trig is None:
        return None, reference_schedule.k_upd_block(settings)
    fallback = any(not r["noise_available"] or (r["second"] or {}).get("noise_available") is False for r in records)
    block = {"rule": "median znssd_ratio of the accepted guide nodes > k_upd, or their accepted fraction < "
                     "min_fraction x the previous frame's (KR-050; plan S7b rule 4); with no noise estimate, the "
                     f"median ZNCC of the converged guide nodes before acceptance < {trig.zncc_fallback}, or the "
                     "fraction test (lead ruling 51 1.2 (c))",
             "zncc_fallback": trig.zncc_fallback, "m_min": trig.m_min,
             "fallback": reference_schedule.FALLBACK_NOTE if fallback else None,
             "frames": records, "firings": [r["frame"] for r in records if r["fired"] is not None],
             "second_firings": [r["frame"] for r in records if (r["second"] or {}).get("fired") is not None]}
    return block, trig.to_dict()


_RULE_ITEMS = ("level", "state", "basis", "source", "alpha_field", "alpha_test", "z", "n_tests", "roi_pixels",
               "n_requested", "field_bound", "tests_run")     # the rule of the first frame (functions of settings, ROI)


def _counts(values) -> dict[str, int]:
    codes, n = np.unique(np.asarray(values, dtype=np.int64), return_counts=True)
    return {Status(int(c)).name: int(k) for c, k in zip(codes, n)}


def _extra(settings: AnalysisSettings, plan, items: list[dict], status: np.ndarray, trigger=(None, None),
           averaged=None, recovery=None) -> dict:
    """The S7b items of the result (plan S7b section 1), outside `field.REPORTED` and the result digest: the
    residual_norm array (F, P); in `diagnostics`, the discontinuity and masks blocks (the first frame's block items,
    counts over all frames, per-frame items and the per-point arrays) and compat's switches; the S7b items of the
    `reference` block (KR-051: the frame of each reference update; the automatic update's trigger record and applied
    k_upd; the averaged reference's noise note; RQ3's "recovery" record, None for a single reference, the item absent
    when `recovery` is False: the strict profile, as 998e21cb); and `labels.guide`. The masks
    block carries D-166e's items (min_usable_share, flagged_points, saturated_share) when the frames' items hold them
    (the robust profile), and D-75c's block of 998e21cb otherwise (FIX-GATE, ruling 240 D1)."""
    def stack(name, dtype):
        a = np.stack([np.asarray(it[name], dtype=dtype) for it in items])
        a.setflags(write=False)
        return a
    tests, prior, saturated = stack("tests", np.uint8), stack("prior_status", np.int8), stack("saturated", np.bool_)
    flagged = status == Status.DISCONTINUITY
    counts = {"flagged": int(np.count_nonzero(flagged)), "status": _counts(status),
              "prior_status": _counts(prior[flagged]),
              "by_test": {name: int(np.count_nonzero(tests & bit)) for name, bit in discontinuity.TEST_BITS}}
    first_d, first_m = items[0]["discontinuity"], items[0]["masks"]
    disc = {**{k: first_d[k] for k in _RULE_ITEMS}, "counts": counts,
            "per_frame": [it["discontinuity"] for it in items], "tests": tests, "prior_status": prior}
    masks = {**{k: first_m[k] for k in ("state", "basis", "w_max", "exclusion_margin_px")},
             "masked_points": int(np.count_nonzero(saturated)),
             "masked_guide_nodes": sum(it["masks"]["masked_guide_nodes"] for it in items),
             "per_frame": [it["masks"] for it in items], "saturated": saturated}
    if "min_usable_share" in first_m:      # D-166e's rule ran: the robust profile (FIX-GATE; strict: D-75c's block)
        masks.update(min_usable_share=first_m["min_usable_share"],
                     flagged_points=sum(it["masks"]["flagged_points"] for it in items),
                     saturated_share=stack("saturated_share", np.float64))
    pairs = [[int(k), int(r)] for k, r in plan]
    return {"arrays": {"residual_norm": stack("residual_norm", np.float64)},
            "diagnostics": {"discontinuity": disc, "masks": masks, "compat": compat.block(settings)},   # track X
            "reference": {"average_n": settings.reference.average_n,
                          "reference_images": sorted({r for _, r in pairs}),
                          "update_frames": [f for f in range(2, len(pairs) + 1) if pairs[f - 1][1] != pairs[f - 2][1]],
                          "schedule": pairs, "trigger": trigger[0], "k_upd": trigger[1],
                          "noise_note": None if averaged is None else averaged.noise_note,
                          **({} if recovery is False else {"recovery": recovery})},   # False: strict, no item
            "labels": {"guide": FULL_DENSITY if settings.guide_step == 1 else None}}
