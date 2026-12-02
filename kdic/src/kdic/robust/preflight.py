"""The preflight of a robust run: measure the reference and a sample of frames, say in plain words what was found, and
choose the settings the user left at their defaults (TRAIN8 unit RQ8 (a); D-166, D-167 question 4: "dynamic settings
chosen from the images").

Provenance: written by the RQ8 builder from the R8-DATA notes of 11 Nov 2026, GPG2 5.2.7 (at least three features
across a subset) and TRAIN8_PLAN.md; no third-party code.

`measure` gives the numbers (`preflight_measure`), `advise` the sentences, `choose` the settings:
- subset (GPG row A6), when the user left it at its default: the smallest odd size that holds
  `RobustOptions.features_across` speckle spacings and (unit T9-NOISE, TRAIN9 G5; D-167d "dynamic window sizing")
  whose median predicted random error at the photos' measured noise is at most NOISE_TARGET_PX
  (`preflight_measure.random_error`), never below `subset_floor` (the default 31 px), never above `subset_max`, a
  third of the largest subset the ROI supports, or that largest subset itself; when the first pair's check later
  chooses a correlated noise (G14), `pair_subset` reads that rule again under it (unit T9-NOISE-F);
- step (row A7), when the user left it at its default: the default lattice of the chosen subset, ceil(S / 3);
- reference (row A3), when the user left it at its default: incremental (with RQ3's automatic fall-back to the last
  good frame, D-166e) when the coarse stretch between the reference and a sampled frame reaches `large_stretch`, or
  when from some image on no sampled image correlates with the reference at the coarse scale (one unmatched image
  between matched ones, a blank or a flash, changes nothing); else the single reference;
- the whole-image seed search (KR-043) already is the coarse search of a large step, so a large step changes no
  setting; the advice says so, and the ladder's "coarse search" rung is the same search with the rung's settings;
- RQ5's matching options (`robust.matching.choose`, TRAIN8 integration): adaptive subsets on the chosen subset (each
  point grows until its own predicted sigma meets NOISE_TARGET_PX too, the subset rule's median target, where RQ5's
  default is 0.05 px: unit T9-NOISE-F2, lead ruling 294 (b) 1), and
  the high-pass match prefilter when the light is uneven (`gradient_advice`); `chosen["adaptive_subset"]` and
  `chosen["prefilter"]` record them ("none" without a prefilter; GPG row A2's own Gaussian stays refused, rulings
  176 (g), 190 (c)).
A field the user set (its origin is "user" or "advisor") is never changed; the advice then says what the images
suggest. Every changed field gets the origin "advisor" in `provenance_of_choice` (outside the settings_id).
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from pathlib import Path

import numpy as np

from kdic.core import grid
from kdic.io import images as io_images
from kdic.robust import matching
from kdic.robust import preflight_measure as pm
from kdic.robust.profile import OPTIONS, RobustOptions
from kdic.settings import AnalysisSettings, GPGRuleWarning, Reference, Subset

# D-167e's mark and its per-component sigma, 0.0408 px: the names stay here, the values live in `preflight_measure`
# since unit T9-NOISE-F2 (`matching`, which this module imports, reads the same target for its adaptive rule).
MARK_P95_PX, NOISE_TARGET_PX = pm.MARK_P95_PX, pm.NOISE_TARGET_PX


def _pairs(n_images: int, most: int) -> list[tuple[int, int]]:
    """The consecutive image pairs the motion is measured on: all, or `most` spread evenly over the series."""
    last = n_images - 2
    if last + 1 <= most:
        return [(k, k + 1) for k in range(last + 1)]
    return [(int(k), int(k) + 1) for k in sorted(set(np.rint(np.linspace(0, last, most)).astype(int).tolist()))]


def measure(images, roi: np.ndarray | None, full_scale: float | None = None,
            options: RobustOptions = OPTIONS) -> dict:
    """The preflight numbers of a series (module docstring of `preflight_measure`): images[0] is the reference;
    roi: bool (H, W) or None; full_scale: the grey full scale of float images."""
    items = list(images)
    pairs = _pairs(len(items), options.sample_pairs)
    wanted = sorted({0, len(items) - 1} | {k for pair in pairs for k in pair})
    first = _opened(items[0])
    infos = [first.info] if hasattr(first, "info") else []
    grey0, fs0, near0, clipped0 = pm.load(first)
    fs = full_scale if full_scale is not None else fs0
    region = np.ones(grey0.shape, dtype=bool) if roi is None else np.asarray(roi, dtype=bool)
    n_roi = int(np.count_nonzero(region))
    clip0 = pm.clip_mask(grey0, fs, clipped0)
    spk = pm.speckle(grey0, region, clip0)
    block = int(min(max(4.0 * (spk["spacing_px"] or 16.0), 32.0), 256.0))
    factor = pm.coarse_factor(grey0.shape)
    guard = max(2, int(math.ceil(1.5 * (spk["feature_px"] or 2.0) / factor)))
    roi_c = pm._block_mean(region.astype(np.float64), factor) > 0.5
    coarse, clipped, near = {}, {}, {}
    for k in wanted:
        if k == 0:
            grey, fs_k, near_k, clipped_k = grey0, fs0, near0, clipped0
        else:
            obj = _opened(items[k])
            infos += [obj.info] if hasattr(obj, "info") else []
            grey, fs_k, near_k, clipped_k = pm.load(obj)
        clip = pm.clip_mask(grey, full_scale if full_scale is not None else fs_k, clipped_k)
        coarse[k] = pm.coarse(grey, clip, factor)
        clipped[k] = float(np.count_nonzero(clip & region) / n_roi) if n_roi else 0.0
        near[k] = None if near_k is None else float(np.count_nonzero(np.asarray(near_k, bool) & region) / n_roi)
    steps = [{"pair": [a, b], **pm.shift(coarse[a], coarse[b], roi_c, factor, guard)} for a, b in pairs]
    totals = [{"frame": k, **pm.shift(coarse[0], coarse[k], roi_c, factor, guard)} for k in wanted if k != 0]
    clear = [s for s in steps if s["quality"] >= pm.PEAK_QUALITY]
    reached = [t for t in totals if t["quality"] >= pm.PEAK_QUALITY]
    step = max(clear, key=lambda s: math.hypot(s["dx"], s["dy"]), default=None)
    total = max(reached, key=lambda t: math.hypot(t["dx"], t["dy"]), default=None)
    stretched = max((t for t in reached if t["stretch"] is not None), key=lambda t: t["stretch"], default=None)
    worst = max(clipped, key=clipped.get)
    lost = [t["frame"] for t in totals if t["quality"] < pm.PEAK_QUALITY]
    last_matched = max((t["frame"] for t in reached), default=0)
    return {
        "images": len(items), "shape": [int(s) for s in grey0.shape], "roi_pixels": n_roi, "full_scale": fs,
        "full_scale_rule": _full_scale_rule(fs0, full_scale, infos if len(infos) == len(wanted) else []),
        "sampled_images": wanted, "coarse_factor": factor,
        "clipped_share": {"reference": clipped[0], "largest": clipped[worst], "image_of_largest": worst},
        "near_white_share": None if near[0] is None else {"reference": near[0],
                                                          "largest": max(v for v in near.values() if v is not None)},
        "light_gradient": pm.light_gradient(grey0, region, clip0, block),
        "noise": pm.random_error(grey0, region, clip0, NOISE_TARGET_PX, options.subset_floor, options.subset_max),
        "speckle": spk, "contrast": pm.contrast(grey0, region, clip0, spk["window_px"]),
        "motion": {"largest_step_px": None if step is None else math.hypot(step["dx"], step["dy"]),
                   "largest_step_pair": None if step is None else step["pair"],
                   "total_px": None if total is None else math.hypot(total["dx"], total["dy"]),
                   "total_image": None if total is None else total["frame"],
                   "stretch": None if stretched is None else stretched["stretch"],
                   "stretch_image": None if stretched is None else stretched["frame"],
                   "lost_images": lost, "lost_from": min((k for k in lost if k > last_matched), default=None),
                   "unclear_steps": [s["pair"] for s in steps if s["quality"] < pm.PEAK_QUALITY],
                   "resolution_px": factor, "steps": steps, "totals": totals},
    }


def _opened(item):
    """A path read once by the engine's reader (its refusals pass); any other item as given."""
    if isinstance(item, (str, Path)):
        from kdic.core.fieldtypes import read_input  # noqa: PLC0415  (as preflight_measure.load)
        return read_input(item)
    return item


def _full_scale_rule(container: float | None, given: float | None, infos: list) -> dict:
    """The container's, the data's (`io.images.data_full_scale` over the sampled frames; unit T9-NOISE, TRAIN9 G13)
    and the caller's full scale, and the one the images suggest: the caller's, else the data's, else the
    container's. A record and an advice line only: the preflight's own measures keep the run's full scale."""
    data = io_images.data_full_scale(infos)
    chosen = given if given is not None else (data if data is not None else container)
    return {"container": container, "data": data, "chosen": chosen, "given": given}


def subset_for(spacing_px: float | None, largest: int, options: RobustOptions = OPTIONS,
               noise_size: int | None = None) -> int:
    """The odd subset size that holds `features_across` speckle spacings, and at least `noise_size` (the size whose
    predicted random error meets NOISE_TARGET_PX, T9-NOISE) when given: at least `subset_floor`, at most
    `subset_max` and a third of the largest subset the ROI supports (so the region holds about three subsets across
    its narrow side), and never above that largest subset; the floor when the spacing is unknown."""
    size = options.subset_floor if spacing_px is None else int(math.ceil(options.features_across * spacing_px)) | 1
    if noise_size is not None:
        size = max(size, int(noise_size) | 1)
    odd = lambda n: n if n % 2 else n - 1  # noqa: E731  (the odd size at or below n)
    top = max(options.subset_floor, min(options.subset_max, odd(largest // 3) if largest >= 9 else 3))
    size = min(max(size, options.subset_floor), top)
    return int(min(size, odd(largest))) if largest >= 3 else int(size)


def _with(settings: AnalysisSettings, names, **changes) -> AnalysisSettings:
    origins = {**dict(settings.provenance_of_choice), **{n: "advisor" for n in names}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return dataclasses.replace(settings, provenance_of_choice=tuple(origins.items()), **changes)


def choose(found: dict, settings: AnalysisSettings, largest_subset: int,
           options: RobustOptions = OPTIONS) -> tuple[AnalysisSettings, list[dict], dict]:
    """(settings, changes, chosen): the settings with the fields the user left at their defaults chosen from the
    preflight numbers `found` (module docstring); changes: one {"field", "from", "to", "why"} per changed field;
    chosen: what the images suggest for every field, changed or not."""
    spacing, motion = found["speckle"]["spacing_px"], found["motion"]
    noise = found.get("noise") or {}                              # T9-NOISE (G5); absent in a record made before it
    size = subset_for(spacing, largest_subset, options, noise.get("size"))
    by_noise = size > subset_for(spacing, largest_subset, options)
    stretch, lost = motion["stretch"], motion["lost_from"]
    chained = lost is not None or (stretch is not None and stretch >= options.large_stretch)
    mode = "incremental" if chained else "single"
    chosen = {"subset": size, "step": math.ceil(size / 3), "reference": mode, "prefilter": "none",
              "coarse_search": "the whole-image seed search of every frame (KR-043)"}
    changes, out = [], settings
    free = {name: settings.origin(name) == "default" for name in ("subset", "points", "reference")}
    if free["subset"] and size != settings.subset.size:
        across = "the speckle spacing is unknown" if spacing is None else (
            f"{options.features_across:g} speckle spacings of {spacing:.1f} px")
        why = f"it holds {across}"
        if by_noise:
            why += ", and " + _noise_why(noise, size)
        changes.append({"field": "subset", "from": settings.subset.size, "to": size, "why": why})
        new = dict(subset=dataclasses.replace(settings.subset, size=size))
        names = ["subset"]
        if free["points"]:                       # the default lattice follows the subset: ceil(S / 3)
            changes.append({"field": "step", "from": settings.points.spacing, "to": math.ceil(size / 3),
                            "why": "the default lattice of the chosen subset, ceil(S / 3)"})
            new["points"], names = None, names + ["points"]
        out = _with(out, names, **new)
    if free["reference"] and mode != settings.reference.mode and settings.reference.average_n == 1:
        why = (f"from image {lost} on, no sampled image matches the reference at the coarse scale" if lost is not None
               else f"the coarse stretch reaches {stretch:.1%}, at or above {options.large_stretch:.0%}")
        changes.append({"field": "reference", "from": settings.reference.mode, "to": mode, "why": why})
        out = _with(out, ["reference"], reference=Reference.incremental())
    out = matching.choose(found, settings, out, chosen, changes, largest_subset, options)      # RQ5's options
    return out, changes, chosen


def pair_subset(item, requested: AnalysisSettings, roi_mask_image, full_scale, pre_record: dict, largest: int, model,
                options: RobustOptions = OPTIONS) -> dict | None:
    """The subset of the solves after the first pair's check chose its correlated noise `model` (unit T9-NOISE-F; lead
    ruling 284 (b), T9-REAL-F's Q5): G5's rule read again under that noise (`subset_for` on
    `preflight_measure.random_error(noise=model)`, the reference `item`) instead of the single-image estimate the
    preflight read. {"from": the preflight's subset, "to", "step": the default lattice of "to", ceil(S / 3), when the
    user left the step at its default (else None), "why", "noise": the measure} when it is larger than the
    preflight's; None when the subset was the user's (`requested`), the preflight did not measure, there is no model,
    or the preflight's subset already meets it. A reference that cannot be measured again keeps the subset and says
    why ("to" equal to "from", "error"). `pair_resized` applies it to a solve's settings."""
    found, chosen = pre_record.get("found"), pre_record.get("chosen")
    if model is None or found is None or chosen is None or requested.origin("subset") != "default":
        return None
    size0 = int(chosen["subset"])
    try:
        grey, fs, _, clipped = pm.load(item)
        roi = grid.roi_mask_for(requested, grey.shape, roi_mask_image)
        clip = pm.clip_mask(grey, full_scale if full_scale is not None else fs, clipped)
        noise = pm.random_error(grey, roi, clip, NOISE_TARGET_PX, options.subset_floor, options.subset_max,
                                noise=model)
    except (ValueError, OSError) as exc:            # read once by the preflight already; stated, never raised
        why = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        return {"from": size0, "to": size0, "step": None, "error": why, "noise": None,
                "why": f"the subset could not be chosen again from that noise ({why}); it stays {size0} px"}
    size = subset_for(found["speckle"]["spacing_px"], largest, options, noise.get("size"))
    if size <= size0:
        return None
    pred0 = dict(noise["by_size"]).get(size0)
    at0 = "" if pred0 is None else f" (at {size0} px it predicts {pred0:.3f} px)"
    step = math.ceil(size / 3) if requested.origin("points") == "default" else None
    lattice = "" if step is None else f", step {step} px (the default lattice, ceil(S / 3))"
    return {"from": size0, "to": size, "step": step, "noise": noise,
            "why": f"the subset was chosen again from that noise, {size0} -> {size} px{lattice}{at0}: "
                   + _noise_why(noise, size, "the first pair's correlated noise of about")}


def pair_resized(settings: AnalysisSettings, rec: dict | None, largest: int,
                 options: RobustOptions = OPTIONS) -> AnalysisSettings:
    """A solve's `settings` at the subset of `pair_subset`'s record `rec` (unit T9-NOISE-F): `matching.sized` (the
    adaptive rule made for that size), and the default lattice of that size when the record names a step; the origin
    "advisor" for what changed. `settings` itself without a record or when its subset is already as large."""
    if rec is None or int(rec["to"]) <= settings.subset.size:
        return settings
    out, names, new = matching.sized(settings, int(rec["to"]), largest, options), ["subset"], {}
    if rec.get("step") is not None:              # the default lattice follows the subset: ceil(S / 3)
        new["points"], names = None, names + ["points"]
    return _with(out, names, **new)


def _noise_why(noise: dict, size: int, said: str = "the photos' noise of about") -> str:
    """Why the noise raised the subset (T9-NOISE): its predicted random error against D-167e's mark."""
    pred = dict(noise["by_size"]).get(size)
    text = f"at {said} {noise['sigma_i_gl']:.1f} GL its predicted random error is "
    text += "unknown" if pred is None else f"{pred:.3f} px"
    met = pred is not None and pred <= noise["target_px"]
    return text + (f", at most {noise['target_px']:.3f} px" if met else
                   f", above {noise['target_px']:.3f} px, at the largest size the region allows") + (
        f" (D-167e: 95 % of unmarked values within {MARK_P95_PX:g} px)")


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f} %"


def advise(found: dict, settings: AnalysisSettings, chosen: dict, changes: list[dict],
           options: RobustOptions = OPTIONS) -> list[str]:
    """The preflight in plain sentences: what the images show, what it means for the run, and what was chosen."""
    out = []
    clip, near = found["clipped_share"], found["near_white_share"]
    text = (f"glare: {_pct(clip['reference'])} of the region is clipped in the reference image (at most "
            f"{_pct(clip['largest'])}, in image {clip['image_of_largest']})")
    if near is not None:
        text += f"; {_pct(near['largest'])} at most holds a photosite near the camera's white level"
    if clip["largest"] >= options.clipped_advice:
        text += (". Clipped pixels leave each subset; a point is lost only where more than half of its subset is "
                 "clipped. Next time, diffuse the light or shorten the exposure")
    out.append(text)
    grad = found["light_gradient"]
    if grad is not None:
        text = f"light: the brightest part of the region is {grad:.1f} times the darkest"
        text += (" (even)" if grad < options.gradient_advice else
                 "; the match allows for brightness and contrast per subset, and " + (
                     "no light prefilter is applied" if chosen.get("prefilter", "none") == "none" else
                     "a match prefilter takes out the light that changes inside a subset (" + chosen["prefilter"]
                     + ")"))
        out.append(text)
    rule = found.get("full_scale_rule") or {}
    if rule.get("given") is None and rule.get("data") is not None and rule.get("container"):
        bits = int(rule["data"]).bit_length()
        out.append(f"full scale: the images are stored in 16 bits, but their largest value fits {bits} bits "
                   f"({rule['data']:.0f} GL); if the camera wrote {bits}-bit data, give full_scale={rule['data']:.0f}: "
                   f"at the container's {rule['container']:.0f} GL the flat-texture test is "
                   f"{rule['container'] / rule['data']:.0f} times stricter and pixels clipped at "
                   f"{rule['data']:.0f} GL go unseen")
    noise = found.get("noise") or {}
    if noise.get("sigma_i_gl") is not None and noise.get("by_size"):
        size = settings.subset.size
        pred = dict(noise["by_size"]).get(size)
        text = f"noise: the photos' noise reads about {noise['sigma_i_gl']:.1f} GL (one image's estimate)"
        if pred is not None:
            text += f"; a subset of {size} px predicts a random error of about {pred:.3f} px"
        if noise.get("reached") and noise.get("size") is not None and pred is not None and pred > noise["target_px"]:
            text += f"; {noise['size']} px brings it to {noise['target_px']:.3f} px or less"
        out.append(text)
    spk, con = found["speckle"], found["contrast"]
    if spk["spacing_px"] is None:
        out.append("speckle: no speckle feature was found in the region; check the focus, the pattern and the ROI")
    else:
        size = settings.subset.size
        text = (f"speckle: {spk['phase']} features about {spk['feature_px']:.1f} px wide, about "
                f"{spk['spacing_px']:.1f} px apart ({spk['features_per_100px2']:.1f} per 100 x 100 px); a subset of "
                f"{size} px holds about {size / spk['spacing_px']:.1f} across")
        if size / spk["spacing_px"] < options.features_across:
            text += (f", fewer than {options.features_across:g}: the pattern is coarse for this subset; "
                     f"{chosen['subset']} px holds enough")
        out.append(text)
    if con["local"] is not None:
        text = f"contrast: the local spread is {_pct(con['local'])} of the local mean"
        if con["local"] < options.contrast_advice:
            text += "; the pattern is faint: expect more doubtful points; a denser, stronger pattern helps"
        out.append(text)
    mot = found["motion"]
    if mot["largest_step_px"] is None:
        out.append("motion: the coarse whole-image estimate found no clear shift between the sampled images")
    else:
        a, b = mot["largest_step_pair"]
        text = (f"motion: the largest step between sampled neighbours is about {mot['largest_step_px']:.0f} px "
                f"(images {a} to {b}); the largest shift from the reference about {mot['total_px'] or 0.0:.0f} px "
                f"(resolution {mot['resolution_px']} px)")
        if mot["stretch"] is not None:
            text += f"; coarse stretch up to about {_pct(mot['stretch'])}"
        if mot["largest_step_px"] > settings.subset.size / 2:
            text += ". A step this large is found by the whole-image seed search of every frame (no setting needed)"
        out.append(text)
    if mot["lost_images"]:
        out.append(f"motion: image(s) {mot['lost_images']} no longer match the reference at the coarse scale (large "
                   "deformation, a change of light, or a blank image)")
    for c in changes:
        out.append(f"chosen: {c['field']} {c['from']} -> {c['to']}, because {c['why']}")
    kept = [n for n in ("subset", "reference") if settings.origin("points" if n == "step" else n) != "default"
            and chosen[n] != (settings.subset.size if n == "subset" else settings.reference.mode)]
    for n in kept:
        out.append(f"kept: you set the {n}; the images suggest {chosen[n]}")
    if not changes:
        out.append("chosen: no setting changed")
    return out


def at_start(items, settings, roi_mask_image, full_scale, options) -> tuple[AnalysisSettings, dict, int]:
    """The preflight of a robust run (`robust.run`; moved here from there by unit FIX-STATIC, unchanged): (chosen
    settings, the preflight record, the largest subset the ROI supports); never raises: the run's own checks state
    every refusal."""
    try:
        shape = pm.load(items[0])[0].shape
        roi = grid.roi_mask_for(settings, shape, roi_mask_image)
        largest = grid.largest_subset(shape, roi)
        found = measure(items, roi, full_scale, options)
        chosen_settings, changes, chosen = choose(found, settings, largest, options)
        advice = advise(found, settings, chosen, changes, options)
    except Exception as exc:  # noqa: BLE001  (advice only; a real refusal comes from the run's own checks)
        why = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        return settings, {"found": None, "chosen": None, "changes": [], "error": why, "advice": [
            f"preflight: the images could not be measured ({why}); no setting was changed"]}, options.subset_max
    return chosen_settings, {"found": found, "chosen": chosen, "changes": changes, "error": None,
                             "advice": advice}, largest
