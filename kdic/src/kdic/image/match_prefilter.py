"""Filters the engine applies to both images of a pair before matching: a high-pass against light that varies inside
a subset, and a small Gaussian against noise (unit RQ5; D-166; GPG row A2, `ImageOp` kind "match_prefilter").

Provenance: written by the RQ5 builder from the author's direction D-166 (results on imperfect images: uneven light,
noise), GPG2 5.2.2 as KR-006 quotes it (a Gaussian pre-filter can help; it is always reported) and K-DIC's own
Gaussian kernel (`kdic.image.prefilter.gaussian_prefilter`); no third-party code.

Off by default: a run's `AnalysisSettings.image_filtering` holds no op of this kind, and `filtered` then returns the
arrays it was given (the same objects), so nothing changes. An op is part of GPG row A2: it is echoed in every
settings table and it changes the settings_id and the guide key.

- "highpass" (sigma, size): I - G_sigma * I + mean(G_sigma * I), G the sampled, normalised Gaussian of `size` taps
  with the whole-sample mirror boundary (the B-spline's). The zero-normalised criterion already removes one gain and
  one offset per subset (tests/test_rq5_match_prefilter.py proves it on the solver); what it cannot remove is light
  that changes across a subset differently in the two images, which leaves a ramp in the residual and moves the match
  on a low-contrast pattern. The high-pass takes the local mean out of each image, so that ramp goes with it; the
  constant added back keeps the image's mean level. The filter is linear and the same in both images, so a pure
  translation is matched as before; under strain the two blurs differ by the strain times the removed background, a
  small bias that the unit's tests measure. The noise model is estimated on, and read at, the filtered grey levels: a
  level-dependent (shot) noise is then taken at the image's mean level plus the local contrast, not at the local
  brightness, so the predicted sigma and the noise-referenced acceptance are approximate where the light is far from
  its mean (stated in labels.warnings by `notes`).
- "local_contrast" (sigma, size): I m / max(G_sigma * I, LOCAL_MEAN_FLOOR m), m = mean(G_sigma * I). Light as a
  factor is divided out, where the high-pass takes its local mean out as an offset; on the unit's pairs the two do
  alike. The pixel noise is scaled by the same factor, so the note on the noise model is the high-pass's; the floor
  keeps a region without light from being divided by zero (it stays dark).
- "gaussian" (sigma, size): G_sigma * I. It lowers the pixel noise and the interpolation error of fine detail and
  costs spatial resolution. It is a smoothing pre-filter in the sense of `kdic.image.prefilter.smoothing_ops`: the
  single-image noise estimate does not hold, so a run without a given noise model takes KR-011's fallback (fixed
  ZNCC >= 0.9, flagged) and reports no predicted sigma (lead rulings 176 (g) R-2, 190 (c)(1)). GPG row A2's own
  `gaussian` op stays refused by the engine as before; this op is the engine-applied one.
A non-finite pixel stays non-finite and gives nothing to its neighbours (normalised convolution: the blur of the
finite pixels divided by the blur of their mask), so `screen.ImagePair.build` marks it as before. Saturation maps and
clip maps are made from the unfiltered images (`core.pair_prep`). Clipped pixels (D-166e, `pair_prep.clip_maps`: a
plateau at the full scale, an a7 II superpixel with all four photosites near white) give nothing to a blur either
(TRAIN8 integration, unit RQ-MERGE2): `filtered` fills them from their unclipped neighbours first
(`core.clip_fill.fill_clipped`, the fill the B-spline prefilter gets), because a plateau fixed to the sensor would
raise the blur for 2 to 3 sigma around it and leave a ring in the filtered image that does not move with the specimen
(measured: RMS error 0.157 px within 19 px of a 17 x 17 px plateau with the high-pass of sigma 7 px, 0.033 px without
a prefilter; tests/test_rq_merge2_clip_with_options.py). The solvers still give the clipped pixels weight 0.
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from kdic.image.prefilter import gaussian_prefilter

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings, ImageOp

KIND = "match_prefilter"
HIGHPASS, LOCAL_CONTRAST, GAUSSIAN = "highpass", "local_contrast", "gaussian"
LOCAL_MEAN_FLOOR = 0.01            # local_contrast divides by at least this share of the image's mean level [prop]
LEVEL_NOTE = ("match prefilter {op}: the noise model is estimated on, and read at, the filtered grey levels, so a "
              "level-dependent noise is taken at the image's mean level, not at the local brightness; the predicted "
              "sigma and the noise-referenced acceptance are approximate where the light is far from its mean")
GAUSSIAN_NOTE = ("match prefilter {op}: the images are smoothed before matching; the spatial resolution is lower than "
                 "the subset alone gives, and without a noise model of images prepared alike the run has no predicted "
                 "sigma (KR-011's fallback acceptance)")


def ops(settings: AnalysisSettings) -> tuple[ImageOp, ...]:
    """The run's match prefilters, in the order of `image_filtering` (the order they are applied in)."""
    return tuple(op for op in settings.image_filtering if op.kind == KIND)


def is_smoothing(op: ImageOp) -> bool:
    """True for the "gaussian" match prefilter (`kdic.image.prefilter.smoothing_ops` counts it)."""
    return op.kind == KIND and dict(op.params).get("name") == GAUSSIAN


def _blur(image: np.ndarray, sigma: float, size: int) -> np.ndarray:
    """The Gaussian blur of the finite pixels (normalised convolution where a pixel is not finite)."""
    bad = ~np.isfinite(image)
    if not bad.any():
        return gaussian_prefilter(image, sigma, size)
    weight = gaussian_prefilter((~bad).astype(np.float64), sigma, size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return gaussian_prefilter(np.where(bad, 0.0, image), sigma, size) / weight


def apply(image, op: ImageOp) -> np.ndarray:
    """`image` (2-D) after one match prefilter, float64; a non-finite pixel stays as it is."""
    p = dict(op.params)
    if op.kind != KIND:
        raise ValueError(f"not a match prefilter: {op.describe()}")
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"a match prefilter takes a 2-D grey image, got shape {img.shape}")
    bad = ~np.isfinite(img)
    blurred = _blur(img, p["sigma"], p["size"])
    level = float(np.mean(blurred[~bad])) if not bad.all() else 0.0
    if p["name"] == HIGHPASS:
        out = img - blurred + level
    elif p["name"] == LOCAL_CONTRAST:
        floor = LOCAL_MEAN_FLOOR * abs(level)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = img * (level / np.maximum(blurred, floor)) if floor > 0.0 else img.copy()
    else:
        out = blurred
    if bad.any():
        out[bad] = img[bad]
    return out


def _without_clipped(image: np.ndarray, clip) -> np.ndarray:
    """`image` with its clipped pixels filled from their unclipped neighbours (`core.clip_fill.fill_clipped`); a
    non-finite pixel stays as it is (the fill reads the image's mean level there). The same array without a clip."""
    if clip is None:
        return image
    from kdic.core.clip_fill import fill_clipped  # noqa: PLC0415
    bad = ~np.isfinite(image)
    if not bad.any():
        return fill_clipped(image, clip)
    level = float(np.mean(image[~bad])) if not bad.all() else 0.0
    out = np.array(fill_clipped(np.where(bad, level, image), clip), dtype=np.float64)
    out[bad] = image[bad]
    return out


def filtered(reference, current, settings: AnalysisSettings, full_scale, objects=None):
    """(reference, current, full_scale) as `screen.ImagePair.build` takes them. No match prefilter in the settings:
    the three arguments themselves. Else both images after every op, float64, and the full scale the unfiltered
    images carry (the given one, else an integer image's own), since a filtered image is float and names none.
    objects: the (reference, current) images as read (LoadedImage, ArwImage or arrays), whose clipped pixels
    (`core.pair_prep.clip_maps`) are filled before the first op so that no blur reads them; None: no fill."""
    todo = ops(settings)
    if not todo:
        return reference, current, full_scale
    from kdic.core.screen import _full_scale  # noqa: PLC0415  (core.screen imports the image package)
    fs = _full_scale((np.asarray(reference), np.asarray(current)), full_scale)
    ref, cur = np.asarray(reference, dtype=np.float64), np.asarray(current, dtype=np.float64)
    if objects is not None:
        from types import SimpleNamespace  # noqa: PLC0415
        from kdic.core import pair_prep  # noqa: PLC0415
        clips = pair_prep.clip_maps(*objects, SimpleNamespace(full_scale=fs))
        ref, cur = _without_clipped(ref, clips[0]), _without_clipped(cur, clips[1])
    for op in todo:
        ref, cur = apply(ref, op), apply(cur, op)
    return ref, cur, fs


def notes(settings: AnalysisSettings) -> list[str]:
    """The run-level sentences of the settings' match prefilters (labels.warnings); [] without one."""
    return [(GAUSSIAN_NOTE if is_smoothing(op) else LEVEL_NOTE).format(op=op.describe()) for op in ops(settings)]


def with_notes(result, settings: AnalysisSettings):
    """`result` with `notes(settings)` appended to labels.warnings; unchanged without a match prefilter."""
    found = notes(settings)
    if not found:
        return result
    labels = dict(result.blocks.get("labels") or {})
    labels["warnings"] = list(labels.get("warnings") or []) + found
    return dataclasses.replace(result, blocks={**result.blocks, "labels": labels})


def one_size(settings: AnalysisSettings, who: str) -> AnalysisSettings:
    """`settings` itself when `who`, a command that solves every point at the settings' one subset size on the images
    as read, can run them. Refused, never ignored (ValueError): a match prefilter and adaptive subsets
    (`Subset.adaptive`)."""
    named = "; ".join(op.describe() for op in ops(settings))
    out = []
    if named:
        out.append(f"image filtering (GPG row A2): {who} does not apply a match prefilter ({named}) and refuses it "
                   "rather than ignore it; fix: remove it, or run the field analysis, which applies it")
    if settings.subset.adaptive is not None:
        out.append(f"subset (GPG row A6): {who} solves every point at the one subset size {settings.subset.size} px "
                   "and refuses adaptive subsets rather than ignore them; fix: remove Subset.adaptive, or run the "
                   "field analysis, which applies it")
    if out:
        raise ValueError("; ".join(out))
    return settings
