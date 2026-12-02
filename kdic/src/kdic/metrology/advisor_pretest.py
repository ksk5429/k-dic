"""The advisor's pre-test mode (KR-083 (i), KR:841; plan S8 track P, P2; contract kdic-pretest/1).

Provenance: written by the S8 track P builder from KR-083 (i) and (d), KR-202 (KR:1659), D-64c and the kdic-pretest/1
contract (validation/contracts/kdic_s8_outputs.schema.json); no oracle, harness or third-party code.

From a static pair or series (the first image is the floor's reference) and the user's floor target with its
justification, the pre-test predicts the floor of each candidate subset size from P1's n (k times the larger of n_u
and n_v, on the points a run of the candidate settings requests), proposes the user's settings with the smallest
candidate whose predicted floor is at most the target (KR-083 (d)'s rule form; otherwise "no candidate meets the
target" with the smallest predicted floor), measures the floor at the proposed settings through `floors.static_floor`
(D-64c: `kdic.analyse` with exactly those settings; the noise model is the static images' own, as `k-dic analyse
--static` uses it) and reports the predicted and the measured spatial and temporal floors per component at k with
pass or fail against the target. A pair has no temporal floor (KR-202: two floor frames besides the reference are
needed). Everything is labelled with KR:841's words. The GPG flags of KR-083 (ii) are S5's.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

from kdic.metrology import advisor as s5
from kdic.metrology import advisor_image as ai
from kdic.metrology import floors

LABEL = "provisional (GPG2 Rec. 3.16, Tip 3.15); the final floor uses the final settings"
DEFAULT_SIZES = "9:10:59"                    # S5's `k-dic advise --sizes` default
COMPONENTS = ("u", "v")


@dataclass(frozen=True)
class PreTest:
    """The kdic-pretest/1 document, the proposed settings and the measured FloorReport."""

    document: dict
    settings: Any
    floor: floors.FloorReport

    def lines(self) -> list[str]:
        return pretest_lines(self.document)


def _refuse(cause: str, fix: str, step: str):
    return ValueError(f"KR-083 (i): {cause}; fix: {fix}; next: {step}")


def _inputs(static, target, k, why) -> tuple[list, float, float]:
    static = list(static or [])
    if len(static) < 2:
        raise _refuse(f"the pre-test needs static images, a pair or a series, and got {len(static)}",
                      "give at least two static images (--static A B ...)",
                      "take two or more images of the specimen at rest with the test's lighting and exposure")
    if not isinstance(why, str) or not why.strip():
        raise _refuse("a floor target needs its justification (KR-202, KR:1659)", "give the reason (--why TEXT)",
                      "state what the floor must resolve, for example the smallest displacement the test needs")
    try:
        value, kk = float(target), float(k)
    except (TypeError, ValueError):
        value, kk = math.nan, math.nan
    if not (math.isfinite(value) and value > 0):
        raise _refuse(f"the floor target must be a positive number of px, got {target!r}", "give --floor-target V",
                      "derive V from the smallest displacement the test must resolve")
    if not 1 <= kk <= 3:
        raise _refuse(f"k must lie in 1 to 3 (GPG2:3356-3359), got {k!r}", "give --k 1, 2 or 3",
                      "use k = 3 unless the test plan states another coverage factor")
    return static, value, k


def _candidates(static, settings, noise, grid, k, target) -> list[dict]:
    from kdic.settings import GPGRuleWarning  # noqa: PLC0415

    shape = ai._image(static[0], "reference")[0].shape
    out = []
    for size in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GPGRuleWarning)    # the flags are printed for the proposal (KR-083 (ii))
            cand = ai.candidate_settings(settings, size)
        p = ai.kr080_prediction(cand, static[0], noise, points=ai.run_points(cand, shape))
        floor = None if p["n_u"] is None or p["n_v"] is None else k * max(p["n_u"], p["n_v"])
        out.append({"subset": size, "predicted_n": {"u": p["n_u"], "v": p["n_v"]}, "predicted_floor": floor,
                    "meets_target": floor is not None and floor <= target})
    return out


def _proposal(candidates, settings, k, target) -> tuple[int, bool, str]:
    meets = [c["subset"] for c in candidates if c["meets_target"]]
    if meets:
        return min(meets), True, (f"provisional subset: {min(meets)} px, the smallest candidate whose predicted floor "
                                  f"k n is <= {target:g} px at k = {k:g} (KR-083 (d) rule)")
    finite = [c for c in candidates if c["predicted_floor"] is not None]
    if not finite:
        return settings.subset.size, False, "no candidate meets the target: no candidate has a predicted n"
    best = min(finite, key=lambda c: c["predicted_floor"])
    return best["subset"], False, (f"no candidate meets the target (k n <= {target:g} px at k = {k:g}): the smallest "
                                   f"predicted floor is {best['predicted_floor']:.4g} px at S = {best['subset']} px")


def _measured(report: floors.FloorReport) -> list[dict]:
    rows = []
    for fc in report.floor.components:
        if fc.component not in COMPONENTS:
            continue
        reason = None
        if fc.temporal_sigma is None:
            reason = floors.SPATIAL_ONLY if report.n_floor_frames < 2 else floors.NO_COMMON_POINT
        rows.append({"component": fc.component, "spatial_sigma": fc.spatial_sigma,
                     "temporal_sigma": fc.temporal_sigma, "temporal_reason": reason})
    return rows


def _verdicts(measured, chosen, k, target) -> list[dict]:
    out = []
    for m in measured:
        n = chosen["predicted_n"][m["component"]]
        for stat in ("spatial", "temporal"):
            sigma = m[f"{stat}_sigma"]
            value = None if sigma is None else k * sigma
            verdict = "not measured" if value is None else ("pass" if value <= target else "fail")
            out.append({"component": m["component"], "statistic": stat, "k": k,
                        "predicted": None if n is None else k * n, "measured": value, "verdict": verdict})
    return out


def pretest(static, settings, *, target, k=3, why, sizes=None) -> PreTest:
    """KR-083 (i): the provisional settings and the predicted and measured floors (module docstring)."""
    from kdic.release import release_identity  # noqa: PLC0415

    static, value, k = _inputs(static, target, k, why)
    noise = ai.noise_source(static=static)
    grid = s5.parse_sizes(DEFAULT_SIZES if sizes is None else sizes)
    candidates = _candidates(static, settings, noise, grid, k, value)
    size, met, text = _proposal(candidates, settings, k, value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proposed = ai.candidate_settings(settings, size)
    report = floors.static_floor(static, proposed, noise=noise.model)   # one stamp everywhere (ruling 118 (b))
    measured = _measured(report)
    chosen = next((c for c in candidates if c["subset"] == size), {"predicted_n": {"u": None, "v": None}})
    step = None if settings.points.kind == "points" else settings.points.spacing
    doc = {"schema": "kdic-pretest/1", "release": release_identity(),
           "inputs": {"static_sha256": list(noise.static_sha256), "settings_id": settings.settings_id,
                      "sizes": list(grid)},
           "noise_source": noise.to_dict(), "target": {"value": value, "k": k, "group": "displacement", "why": why},
           "candidates": candidates,
           "proposed": {"met": met, "subset": size, "settings_id": proposed.settings_id, "text": text},
           "measured": {"floor_id": report.floor.floor_id, "n_floor_frames": report.n_floor_frames,
                        "components": measured},
           "verdicts": _verdicts(measured, chosen, k, value),
           "warnings": list(s5.rule_of_thumb_warnings(size, step)), "label": LABEL}
    return PreTest(doc, proposed, report)


def pretest_lines(doc: dict) -> list[str]:
    """The printed form of a kdic-pretest/1 document."""
    def f(v):
        return "-" if v is None else f"{v:.4g}"
    t = doc["target"]
    lines = ["K-DIC pre-test (KR-083 (i))", "", f"static images: {len(doc['inputs']['static_sha256'])} "
             f"(noise source: {doc['noise_source']['kind']}, model {doc['noise_source']['model']})",
             f"floor target: {t['value']:g} px at k = {t['k']:g} ({t['group']}): {t['why']}", "",
             "| S [px] | n_u [px] | n_v [px] | predicted floor k n [px] | meets target |", "|---|---|---|---|---|"]
    lines += [f"| {c['subset']} | {f(c['predicted_n']['u'])} | {f(c['predicted_n']['v'])} | "
              f"{f(c['predicted_floor'])} | {'yes' if c['meets_target'] else 'no'} |" for c in doc["candidates"]]
    m = doc["measured"]
    lines += ["", doc["proposed"]["text"], "",
              f"measured floor at S = {doc['proposed']['subset']} px ({m['n_floor_frames']} floor frame(s)):",
              "| component | statistic | predicted k n [px] | measured k sigma [px] | verdict |", "|---|---|---|---|---|"]
    lines += [f"| {v['component']} | {v['statistic']} | {f(v['predicted'])} | {f(v['measured'])} | {v['verdict']} |"
              for v in doc["verdicts"]]
    reasons = sorted({c["temporal_reason"] for c in m["components"] if c["temporal_reason"]})
    lines += reasons + [f"GPG flag: {w}" for w in doc["warnings"]] + ["", f"Label: {doc['label']}"]
    return lines
